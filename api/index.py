import logging
import os

import base64
import json

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

load_dotenv()

# Matching threshold (0-100): PASS if matching_rate >= threshold
MATCHING_THRESHOLD = int(os.getenv("MATCHING_THRESHOLD", "50"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI()


@app.on_event("startup")
def startup():
    logger.info("Synergrowth API started")


# Enable CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def healthcheck():
    """Healthcheck endpoint for load balancers and monitoring."""
    logger.info("GET /health")
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze(
    product_image: UploadFile = File(...),
    captured_photo: UploadFile = File(...),
):
    """
    Compare reference product image with user-captured photo using GPT-4o-mini vision.
    Returns PASS if matching_rate >= MATCHING_THRESHOLD, else FAIL.
    """
    logger.info("POST /analyze")

    try:
        product_bytes = await product_image.read()
        captured_bytes = await captured_photo.read()
    except Exception as e:
        logger.error("Failed to read image files: %s", e)
        raise HTTPException(status_code=400, detail="Failed to read image files")

    product_b64 = base64.standard_b64encode(product_bytes).decode("utf-8")
    captured_b64 = base64.standard_b64encode(captured_bytes).decode("utf-8")

    client = OpenAI()
    system_prompt = (
        "You are a quality inspection system that compares a reference product image "
        "against a captured photo. Your PRIMARY task is to read and compare ALL visible "
        "text, labels, numbers, ratings, model numbers, and specifications on both images. "
        "Any difference in text content (e.g. different current rating, voltage, model number) "
        "is a critical mismatch and must drastically reduce the matching rate. "
        "Visual appearance similarity alone is NOT sufficient for a high matching rate."
    )
    user_prompt = (
        "Step 1: Read and list ALL visible text from the reference image (first image). "
        "Step 2: Read and list ALL visible text from the captured photo (second image). "
        "Step 3: Compare every text field. Any mismatch in ratings, numbers, or specifications "
        "should reduce the matching_rate by at least 30 points per mismatch. "
        "Step 4: Also compare overall visual layout and physical condition. "
        "Return ONLY a JSON object with exactly these fields: "
        '"matching_rate" (number 0-100), '
        '"justification" (one sentence citing specific text differences or confirming all text matches). '
        "No other text, only valid JSON."
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{product_b64}"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{captured_b64}"},
                        },
                    ],
                },
            ],
            max_tokens=256,
        )
    except Exception as e:
        logger.error("OpenAI API error: %s", e)
        raise HTTPException(status_code=500, detail="Image analysis failed")

    content = response.choices[0].message.content.strip()
    if not content:
        raise HTTPException(status_code=500, detail="Empty response from model")

    # Strip markdown code block if present (e.g. ```json\n{...}\n```)
    if content.startswith("```"):
        start = content.find("\n") + 1
        end = content.rfind("```")
        content = content[start:end] if end > start else content[start:]

    try:
        parsed = json.loads(content)
        matching_rate = float(parsed.get("matching_rate", 0))
        justification = str(parsed.get("justification", "No justification provided."))
    except (json.JSONDecodeError, ValueError) as e:
        logger.error("Failed to parse model response: %s", e)
        raise HTTPException(status_code=500, detail="Invalid model response format")

    prediction = "pass" if matching_rate >= MATCHING_THRESHOLD else "fail"
    score = matching_rate / 100.0

    result = {
        "prediction": prediction,
        "score": score,
        "matching_rate": matching_rate,
        "justification": justification,
    }
    logger.info("Analyze result: %s", result)
    return result
