from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import random
from typing import Optional

app = FastAPI()

# Enable CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"status": "online", "message": "Synergrowth API is live!"}

@app.post("/upload")
async def upload_image(
    image: UploadFile = File(...),
    product_model: str = Form(...),
    production_line: str = Form(...),
    station_number: str = Form(...),
    production_shift: str = Form(...),
    operator: str = Form(...),
    component: str = Form(...),
    timestamp: str = Form(...),
    device_id: str = Form(...),
    machine_result: Optional[str] = Form(None),
    human_result: Optional[str] = Form(None),
):
    """
    Mock upload endpoint for POC.
    Receives image and metadata, returns mock pass/fail prediction.
    """
    # Read image data (for POC, we don't store it, but we could)
    image_data = await image.read()
    
    # For POC: Return random pass/fail result
    # In production, this would run the actual deep learning model
    result = random.choice(["PASS", "FAIL"])
    confidence = round(random.uniform(0.75, 0.98), 2)
    
    return {
        "machine_result": result,
        "confidence": confidence,
    }
