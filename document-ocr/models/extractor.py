import os
import time
import json
import re
import torch
import gc
from dotenv import load_dotenv
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor


class Qwen3VLTextExtractor:
    def __init__(self, model_name: str, use_flash_attention: bool = False):
        load_dotenv()
        hf_token = os.getenv('HF_TOKEN')
        
        if hf_token:
            os.environ['HUGGING_FACE_HUB_TOKEN'] = hf_token
            print("✓ HuggingFace token loaded from .env")
        else:
            print("⚠ Warning: HF_TOKEN not found in .env file")
       
        self._display_gpu_info()
        print(f"\nLoading model: {model_name}...")
       
        if use_flash_attention:
            try:
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_name,
                    dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",
                    device_map="auto",
                    token=hf_token,
                    low_cpu_mem_usage=True
                )
                print("✓ Flash Attention enabled")
            except Exception as e:
                print(f"⚠ Flash Attention failed: {e}")
                use_flash_attention = False
       
        if not use_flash_attention:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                token=hf_token,
                low_cpu_mem_usage=True
            )
       
        self.processor = AutoProcessor.from_pretrained(model_name, token=hf_token)
       
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            if self.model.device.type != 'cuda':
                self.model = self.model.to(self.device)
        else:
            self.device = torch.device("cpu")
       
        print(f"✓ Model loaded on: {self.device}")
        self._display_memory_usage()
   
    def _display_gpu_info(self):
        print("\n" + "="*60)
        print("GPU Information")
        print("="*60)
        print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} | Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print("="*60)
   
    def _display_memory_usage(self):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            print(f"📊 GPU Memory: {allocated:.2f} GB allocated")
   
    def clear_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
 
    def _extract_raw(self, image_path: str, prompt: str, max_new_tokens: int = 512) -> str:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
           
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            ).to(self.device)
           
            with torch.cuda.amp.autocast(dtype=torch.float16):
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True
                )
           
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
           
            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
           
            del inputs, generated_ids, generated_ids_trimmed
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
           
            return output_text
           
        except Exception as e:
            return f"Error: {str(e)}"
 
    def extract_document(self, image_path: str) -> dict:
        """Extract document fields and return flat JSON with document_type and fields only."""
        prompt = """#*Given an Indian identity document image, identify the document type and extract all relevant fields in a structured flat JSON format.*
#*STEP 1* - *Identify document type*: Identify Driving License, PAN Card, Voter ID, Passport, or Aadhar based on distinguish type helpers.
*Distinguish document type helper*:
- Aadhaar Card: Look for "Aadhaar", "Goverment of India", 12-digit number format
- PAN Card: Look for "Permanent Account Number", "Income Tax Department"
- Voter ID: Look for "Election Commission of India", "Elector's Photo Identity Card", 10-character alphanumeric format
- Driving License: Look for "Driving Licence", "DL Number" format
- Passport: Look for "Passport", "Republic of India", "Ministry of External Affairs"
#*STEP 2* - *Extract relevant fields*: Based on the identified document type, extract only the relevant data with field name keeping edge cases in mind.
 
##*Guidelines*:
1. Prefer English text extraction; use Hindi text only if English is not available.
2. Handle Edge cases carefully to maximize field extraction.
3. Maximize extracted data with minimal loss of information.
 
#*Handle edge cases*:
1.*Handle Unlabeled IDs*: Capture ID numbers even if they appear without labels
- Aadhaar format: 12 digits (e.g., 1234 5678 9012)
- PAN format: 5 letters + 4 digits + 1 letter (e.g., ABCDE1234F)
- Voter ID format: 3 letters + 7 digits (e.g., GDN0225185)
- Driving License format: 2 letters + 2 digits + 11 alphanumeric characters (e.g., DL0420120141234).
2. Include Gender, DOB, Father's Name whereever labeled or clearly indicated.
3. Father's Name Extraction: If "S/O", "D/O", or "W/O" is present anywhere, extract the subsequent name as Father's Name.
4. Father's name may appear in the start of address.
5. E-Aadhaar and double Cards: Extract fields from both sides if present. 
6. Do not repeat fields already extracted.

##*Handle Errors and Missing Fields*:
1. If document type cannot be determined, return {}.
2. Do not include missing fields in the output JSON.
3. Ignore unrelated content and missing fields(signatures, decorative elements, watermarks, other unrealated information,mobile number, email).
 
OUTPUT: Return ONLY a flat JSON object, no explanation, no markdown covering all the relevant fields.:
{{"document_type": "...", "field1": "value1", "field2": "value2"}}"""
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
       
        raw_output = self._extract_raw(image_path, prompt, max_new_tokens=512)
       
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.perf_counter()
       
        inference_time_ms = (end_time - start_time) * 1000
        print(inference_time_ms, 2)
       
        result = self._parse_json(raw_output)
        return result
   
    def _parse_json(self, raw_output: str) -> dict:
        """Parse JSON from model output."""
        raw_output = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL)
        raw_output = raw_output.strip()
       
        try:
            return json.loads(raw_output)
        except json.JSONDecodeError:
            pass
       
        match = re.search(r'\{[^{}]*\}', raw_output)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
       
        return {"document_type": "Unknown", "parse_error": True, "raw": raw_output}