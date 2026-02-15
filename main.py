import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

# Enable CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class AnalyzeFoodRequest(BaseModel):
    imageBase64: str
    imagePrompt: str
    nutritionPrompt: str


def _ensure_image_url(image_base64: str) -> str:
    """Ensure base64 string has data URL prefix for OpenAI vision API."""
    if image_base64.startswith("data:"):
        return image_base64
    return f"data:image/jpeg;base64,{image_base64}"


@app.get("/health")
def healthcheck():
    """Healthcheck endpoint for load balancers and monitoring."""
    return {"status": "healthy"}


@app.post("/analyze-food")
async def analyze_food(request: AnalyzeFoodRequest):
    """
    Analyze a food image and extract structured nutrition data.
    Replicates the N8N analyze-food workflow: vision analysis -> structured extraction.
    """
    if not client.api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured",
        )

    try:
        # Step 1: Analyze image with GPT-4o-mini vision
        image_url = _ensure_image_url(request.imageBase64)
        vision_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.imagePrompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                }
            ],
        )
        analysis_text = vision_response.choices[0].message.content

        # Step 2: Extract structured nutrition with GPT-4.1-mini
        extract_response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": request.nutritionPrompt},
                {"role": "user", "content": analysis_text},
            ],
            response_format={"type": "json_object"},
        )
        result_text = extract_response.choices[0].message.content

        # Parse and return the structured JSON
        result = json.loads(result_text)
        return result

    except json.JSONDecodeError as e:
        return {
            "success": False,
            "data": None,
            "error": f"Failed to parse model output as JSON: {str(e)}",
        }
    except Exception as e:
        return {
            "success": False,
            "data": None,
            "error": str(e),
        }
