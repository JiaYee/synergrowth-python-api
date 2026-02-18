import json
import logging
import os

from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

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

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
logger.info("OpenAI client initialized (API key %s)", "configured" if client.api_key else "missing")


DEFAULT_ANALYZE_FOOD_PROMPT = """Estimate total nutrition for all food in this image as one combined meal.
Assume Malaysian/SEA portions and preparation. Fall back to global averages if not regional.
Return only JSON: {"success":true,"data":{"items":[{"nutrition":{"calories":<int>,"protein":<number>,"carbs":<number>,"fat":<number>}}]},"error":null}
If no food: {"success":true,"data":{"items":[]},"error":null}"""


class AnalyzeFoodRequest(BaseModel):
    imageBase64: str
    prompt: str | None = None


def _log_truncated(label: str, text: str, max_len: int = 500) -> None:
    """Log text, truncating if longer than max_len."""
    if len(text) <= max_len:
        logger.info("%s: %s", label, text)
    else:
        logger.info("%s (%d chars): %s...", label, len(text), text[:max_len])


def _ensure_image_url(image_base64: str) -> str:
    """Ensure base64 string has data URL prefix for OpenAI vision API."""
    if image_base64.startswith("data:"):
        return image_base64
    return f"data:image/jpeg;base64,{image_base64}"


@app.get("/health")
def healthcheck():
    """Healthcheck endpoint for load balancers and monitoring."""
    logger.info("GET /health")
    return {"status": "healthy"}


@app.post("/analyze-food")
async def analyze_food(request: AnalyzeFoodRequest):
    """
    Analyze a food image and extract structured nutrition data.
    Single vision+JSON call for speed and token efficiency.
    """
    logger.info("POST /analyze-food (image %d chars base64)", len(request.imageBase64))
    if not client.api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured",
        )

    try:
        image_url = _ensure_image_url(request.imageBase64)
        prompt_text = request.prompt or DEFAULT_ANALYZE_FOOD_PROMPT
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            response_format={"type": "json_object"},
            max_tokens=200,
        )
        result_text = response.choices[0].message.content
        logger.info("OpenAI analyze-food result: %s", result_text)

        # Parse and return the structured JSON
        result = json.loads(result_text)

        # Normalize: model may return list, bare object, or full wrapper
        if isinstance(result, list):
            result = {"success": True, "data": {"items": result}, "error": None}
        elif isinstance(result, dict) and "data" not in result:
            result = {"success": True, "data": {"items": [result]}, "error": None}
        elif isinstance(result, dict) and isinstance(result.get("data"), list):
            result.setdefault("success", True)
            result["data"] = {"items": result["data"]}

        items = result.get("data") or {}
        items = items.get("items", []) if isinstance(items, dict) else []
        logger.info("Analyze-food success: %d items", len(items))
        return result

    except json.JSONDecodeError as e:
        logger.warning("JSON decode error: %s", e)
        return {
            "success": False,
            "data": None,
            "error": f"Failed to parse model output as JSON: {str(e)}",
        }
    except Exception as e:
        logger.exception("Analyze-food failed: %s", e)
        return {
            "success": False,
            "data": None,
            "error": str(e),
        }
