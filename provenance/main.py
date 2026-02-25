from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import manifest, signing

app = FastAPI(
    title="C2PA Provenance Service",
    description="API for reading and signing images with C2PA manifests",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(manifest.router)
app.include_router(signing.router)

@app.get("/")
async def root():
    return {
        "message": "C2PA Provenance Service API",
        "version": "1.0.0",
        "endpoints": {
            "read_manifest": "/manifest/read",
            "sign_image": "/signing/sign"
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}