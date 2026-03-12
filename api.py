import os
import io
import time
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# Import the existing inference logic
try:
    from model.inference import run_inference
except ImportError as e:
    raise RuntimeError(f"Failed to load inference module. Ensure PyTorch is installed: {e}")

app = FastAPI(title="VisionGuard Inference API", version="2.0")

# Enable CORS for Next.js frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InferenceResult(BaseModel):
    prediction: str
    score: float
    inference_time: float
    heatmap_base64: str
    original_base64: str

def image_to_base64(img: Image.Image) -> str:
    buffered = io.BytesIO()
    # Convert RGBA to RGB if needed before saving as JPEG
    if img.mode == 'RGBA':
        img = img.convert('RGB')
    img.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

@app.get("/")
def health_check():
    return {"status": "online", "model": "Generalist Domain Generalization"}

@app.post("/predict", response_model=InferenceResult)
async def predict_surface(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {e}")
        
    # Run the PyTorch Inference
    prediction, score, heatmap_img, processed_img, inf_time = run_inference(image)
    
    if prediction is None:
        raise HTTPException(status_code=500, detail="Inference Pipeline failed. Check model checkpoints.")
        
    # Convert images to base64 for frontend rendering
    original_b64 = image_to_base64(image)
    # Return the processed overlay image rather than just the heatmap
    processed_b64 = image_to_base64(processed_img)
    
    return InferenceResult(
        prediction=prediction,
        score=score,
        inference_time=inf_time,
        heatmap_base64=processed_b64,
        original_base64=original_b64
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
