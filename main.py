"""
ARIA - AI Video Analytics Platform
FastAPI Backend Application
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import asyncio
import torch
import os

# PyTorch 2.6+ weights_only workaround for Ultralytics YOLO
_original_load = torch.load
def safe_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = safe_load

# Force TensorFlow to use legacy Keras for DeepFace compatibility on TF 2.16+
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["KERAS_BACKEND"] = "tensorflow"

from api.routes import cameras, vehicles, plates, faces, people, events, upload, predictive
from database.db import engine, get_db
from models import models
from services.video_processor import run_analytics_loop

# Create database tables
models.Base.metadata.create_all(bind=engine)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start the background analytics loop for active cameras
    db = next(get_db())
    active_cams = db.query(models.Camera).filter(models.Camera.status == "active").all()
    cam_configs = [
        {
            "name": c.name, 
            "id": c.id, 
            "url": c.url,
            "modules": c.ai_modules.split(",")
        } for c in active_cams if c.ai_modules
    ]
    
    task = asyncio.create_task(run_analytics_loop(db, cam_configs))
    yield
    task.cancel()

app = FastAPI(
    title="ARIA - AI Video Analytics API",
    description="Backend API for AI-Based Integrated Video Analytics System",
    version="2.4.1",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

from fastapi.staticfiles import StaticFiles
import os

# Routers
app.include_router(cameras.router, prefix="/api/cameras", tags=["Cameras"])
app.include_router(people.router, prefix="/api/people", tags=["People"])
app.include_router(events.router, prefix="/api/events", tags=["Events"])
app.include_router(faces.router, prefix="/api/faces", tags=["Faces"])
app.include_router(vehicles.router, prefix="/api/vehicles", tags=["Vehicles"])
app.include_router(plates.router, prefix="/api/plates", tags=["Plates"])
app.include_router(predictive.router, prefix="/api/predictive", tags=["Predictive"])
app.include_router(upload.router, prefix="/api/upload", tags=["Upload"])
app.include_router(anpr.router, prefix="/api/anpr", tags=["ANPR"])

# Static Assets
frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

# Serve Watchlist & Uploaded Data for Frontend display
data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))
if os.path.exists(data_path):
    app.mount("/data", StaticFiles(directory=data_path), name="data")

# Fallback for root to serve dashboard.html
@app.get("/", include_in_schema=False)
async def serve_index():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(frontend_path, "dashboard.html"))

@app.get("/sentinel", include_in_schema=False)
async def serve_sentinel():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(frontend_path, "visionsentinel.html"))

@app.get("/anpr", include_in_schema=False)
async def serve_anpr():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(frontend_path, "anpr.html"))

@app.get("/")
async def root():
    return {
        "system": "ARIA Analytics Platform",
        "version": "2.4.1",
        "status": "operational",
        "docs": "/api/docs"
    }

@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "database": "connected",
        "ai_models": {
            "vehicle_detection": "active",
            "face_recognition": "active",
            "anpr": "active",
            "crowd_analytics": "active"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
