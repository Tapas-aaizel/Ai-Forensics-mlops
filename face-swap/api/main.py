import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile
import boto3
import uuid
import gc
import torch
import logging
import av
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Config ---
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")

# Performance settings
DETECT_EVERY_N_FRAMES = 5 
DETECTION_SIZE = (320, 320) 

# --- S3 Client ---
s3_client = None
if AWS_ACCESS_KEY and S3_BUCKET_NAME:
    s3_client = boto3.client(
        's3',
        aws_access_key_id=AWS_ACCESS_KEY,
        aws_secret_access_key=AWS_SECRET_KEY,
        region_name=AWS_REGION
    )
    logger.info(f"S3 client initialized for bucket '{S3_BUCKET_NAME}'")
else:
    logger.warning("S3 credentials missing. Upload will be disabled.")

# --- Models ---
FACE_ANALYSIS = None
FACE_SWAPPER = None

def init_models():
    global FACE_ANALYSIS, FACE_SWAPPER
    logger.info("Initializing models... (Expect GPU usage)")
    
    import onnxruntime
    logger.info(f"Available Providers: {onnxruntime.get_available_providers()}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.cuda.empty_cache()

    try:
        FACE_ANALYSIS = FaceAnalysis(
            name='buffalo_l',
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
            provider_options=[
                {'device_id': 0, 'arena_extend_strategy': 'kSameAsRequested', 'gpu_mem_limit': 4 * 1024 * 1024 * 1024, 'cudnn_conv_algo_search': 'DEFAULT'},
                {}
            ]
        )
        FACE_ANALYSIS.prepare(ctx_id=0, det_size=DETECTION_SIZE)
        
        model_path = '/app/models/inswapper_128.onnx'
        FACE_SWAPPER = insightface.model_zoo.get_model(
            model_path, download=False, download_zip=False,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        logger.info("✓ Models initialized successfully on GPU")
            
    except Exception as e:
        logger.error(f"⚠ GPU initialization failed: {e}")
        logger.info("Falling back to CPU...")
        
        FACE_ANALYSIS = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        FACE_ANALYSIS.prepare(ctx_id=-1, det_size=DETECTION_SIZE)
        
        model_path = '/app/models/inswapper_128.onnx'
        FACE_SWAPPER = insightface.model_zoo.get_model(
            model_path, download=False, download_zip=False, providers=['CPUExecutionProvider']
        )
        logger.info("✓ Models initialized on CPU")

@app.on_event("startup")
async def startup_event():
    init_models()

# --- Helpers ---

def _public_s3_url(bucket: str, region: str, key: str) -> str:
    if region and region != "us-east-1":
        return f"https://{bucket}.s3.{region}.amazonaws.com/{key}"
    return f"https://{bucket}.s3.amazonaws.com/{key}"

def upload_to_s3(file_path: str, content_type: str) -> str:
    """Upload file to S3 with Content-Disposition to force download"""
    if not s3_client or not S3_BUCKET_NAME:
        logger.warning("S3 not configured. Returning placeholder.")
        return "s3_credentials_missing_check_logs"

    ext = ".mp4" if "video" in content_type else ".jpg"
    # Create the filename variable separately so we can use it in headers
    filename = f"{uuid.uuid4().hex}{ext}"
    key = f"swaps/{filename}"
    
    try:
        with open(file_path, "rb") as f:
            s3_client.put_object(
                Bucket=S3_BUCKET_NAME,
                Key=key,
                Body=f.read(),
                ContentType=content_type,
                CacheControl="public, max-age=604800",
                # -------------------------------------------------------
                # FIX: Add ContentDisposition to force browser download
                # -------------------------------------------------------
                ContentDisposition=f'attachment; filename="{filename}"'
            )
        
        url = _public_s3_url(S3_BUCKET_NAME, AWS_REGION, key)
        logger.info(f"Uploaded to S3: {url}")
        return url
    except Exception as e:
        logger.error(f"S3 upload failed: {e}", exc_info=True)
        raise

def interpolate_bbox(bbox1, bbox2, alpha):
    return [bbox1[i] * (1 - alpha) + bbox2[i] * alpha for i in range(len(bbox1))]

def smooth_face_track(current_face, previous_faces, max_history=3):
    if not previous_faces:
        return current_face
    avg_bbox = current_face.bbox.copy()
    avg_kps = current_face.kps.copy()
    weight_sum = 1.0
    for i, prev_face in enumerate(previous_faces):
        weight = 0.5 ** (i + 1)
        avg_bbox += prev_face.bbox * weight
        avg_kps += prev_face.kps * weight
        weight_sum += weight
    current_face.bbox = avg_bbox / weight_sum
    current_face.kps = avg_kps / weight_sum
    return current_face

# --- Unified Endpoint ---

@app.post("/swap")
async def swap_unified(source: UploadFile = File(...), target: UploadFile = File(...)):
    temp_files = []
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        is_video = "video" in target.content_type or target.filename.endswith(('.mp4', '.mov', '.avi'))
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            f.write(await source.read())
            src_path = f.name
            temp_files.append(src_path)
            
        tgt_ext = ".mp4" if is_video else ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=tgt_ext) as f:
            f.write(await target.read())
            tgt_path = f.name
            temp_files.append(tgt_path)

        source_img = cv2.imread(src_path)
        source_faces = FACE_ANALYSIS.get(source_img)
        if not source_faces:
            raise ValueError("No face detected in source image")
        source_face = sorted(source_faces, key=lambda x: x.bbox[0])[0]
        
        output_path = tempfile.mktemp(suffix=tgt_ext)
        temp_files.append(output_path)
        
        if not is_video:
            target_img = cv2.imread(tgt_path)
            target_faces = FACE_ANALYSIS.get(target_img)
            if target_faces:
                res = target_img.copy()
                for t_face in target_faces:
                    res = FACE_SWAPPER.get(res, t_face, source_face, paste_back=True)
                cv2.imwrite(output_path, res)
            else:
                cv2.imwrite(output_path, target_img)
            content_type = "image/jpeg"
        else:
            logger.info(f"Processing video: {target.filename}")
            with av.open(tgt_path) as input_container:
                input_stream = input_container.streams.video[0]
                fps = input_stream.average_rate
                width = input_stream.width
                height = input_stream.height
                
                with av.open(output_path, mode='w') as output_container:
                    output_stream = output_container.add_stream('libx264', rate=fps)
                    output_stream.width = width
                    output_stream.height = height
                    output_stream.pix_fmt = 'yuv420p'
                    output_stream.options = {'crf': '23', 'preset': 'ultrafast'}
                    
                    frame_count = 0
                    last_detected_faces = None
                    face_history = deque(maxlen=3)
                    
                    for frame in input_container.decode(input_stream):
                        frame_count += 1
                        img = frame.to_ndarray(format='rgb24')
                        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        
                        if frame_count % DETECT_EVERY_N_FRAMES == 1 or last_detected_faces is None:
                            try:
                                detected_faces = FACE_ANALYSIS.get(img_bgr)
                                if detected_faces:
                                    last_detected_faces = detected_faces
                                    for face in detected_faces:
                                        face_history.append(face)
                            except Exception as e:
                                logger.warning(f"Frame {frame_count} detection failed: {e}")
                        
                        if last_detected_faces:
                            try:
                                for t_face in last_detected_faces:
                                    smoothed_face = smooth_face_track(t_face, list(face_history))
                                    img_bgr = FACE_SWAPPER.get(img_bgr, smoothed_face, source_face, paste_back=True)
                            except Exception as e:
                                logger.warning(f"Frame {frame_count} swap failed: {e}")
                        
                        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                        new_frame = av.VideoFrame.from_ndarray(img_rgb, format='rgb24')
                        for packet in output_stream.encode(new_frame):
                            output_container.mux(packet)
                        
                        if frame_count % 50 == 0:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    
                    for packet in output_stream.encode():
                        output_container.mux(packet)
            content_type = "video/mp4"

        # Upload to S3
        url = upload_to_s3(output_path, content_type)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        return {"status": "success", "type": "video" if is_video else "image", "url": url}

    except Exception as e:
        logger.error(f"Error in swap endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in temp_files:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

@app.get("/health")
async def health_check():
    gpu_available = torch.cuda.is_available()
    gpu_info = {}
    if gpu_available:
        gpu_info = {
            "device": torch.cuda.get_device_name(0),
            "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2, 2),
            "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024**2, 2),
            "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        }
    return {
        "status": "healthy",
        "gpu_available": gpu_available,
        "gpu_info": gpu_info,
        "s3_configured": s3_client is not None,
        "performance_settings": {"detect_every_n_frames": DETECT_EVERY_N_FRAMES, "detection_size": DETECTION_SIZE}
    }