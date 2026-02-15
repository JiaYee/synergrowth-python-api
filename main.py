import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

import yt_dlp
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI()


@app.on_event("startup")
def startup():
    logger.info("Synergrowth API started")
    if not shutil.which("ffmpeg"):
        logger.warning(
            "ffmpeg not found in PATH; mp3 extraction via /download will fail. "
            "Install ffmpeg for audio conversion."
        )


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


class AnalyzeFoodRequest(BaseModel):
    imageBase64: str
    imagePrompt: str
    nutritionPrompt: str


class RecipeSuggesterRequest(BaseModel):
    ingredients: list[str]


RECIPE_SUGGESTER_SYSTEM_PROMPT = """You are a culinary assistant. Given a comma-separated list of available ingredients, propose one practical recipe that uses as many of them as reasonable. Return strictly the JSON schema provided.
Rules:
- Create a short recipe title.
- Return a short, numbered steps array (3–7 steps).
- Estimate total calories in kcal for the whole recipe. Prefer simple estimates (e.g., eggs ~70 kcal each; tomato (100g) ~18 kcal; spinach (50g) ~12 kcal; onion (50g) ~20 kcal; chicken breast (100g) ~165 kcal; olive oil (1 tbsp) ~120 kcal; cheese (30g) ~120 kcal; rice (1 cup cooked) ~200 kcal; bread slice ~80 kcal; milk (250ml) ~150 kcal). Adjust reasonably by portion.
- Only include ingredients that plausibly appear in the input (plus pantry basics like salt, pepper, small oil).
- Output ONLY valid JSON with keys: recipeTitle, ingredientsUsed, steps, totalCalories { unit:"kcal", value:number }."""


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


# YouTube URL pattern (youtube.com, music.youtube.com, youtu.be)
YT_URL_PATTERN = re.compile(
    r"^(https?://)?(www\.)?(youtube\.com/watch\?v=|music\.youtube\.com/watch\?v=|youtu\.be/)[\w-]+"
)


@app.get("/download")
async def download(
    url: str = Query(..., description="YouTube video URL"),
    format: str = Query(..., description="Output format: mp4 or mp3"),
):
    """
    Download a YouTube video as mp4 or extract audio as mp3.
    Returns the file directly for download.
    """
    logger.info("GET /download url=%s format=%s", url[:80], format)
    format_lower = format.strip().lower()
    if format_lower not in ("mp4", "mp3"):
        raise HTTPException(
            status_code=400,
            detail="format must be 'mp4' or 'mp3'",
        )
    if not url or not YT_URL_PATTERN.search(url.strip()):
        raise HTTPException(
            status_code=400,
            detail="url must be a valid YouTube URL (youtube.com, music.youtube.com, or youtu.be)",
        )

    tmp_dir = tempfile.mkdtemp()
    try:
        outtmpl = str(Path(tmp_dir) / "download.%(ext)s")
        if format_lower == "mp4":
            ydl_opts = {
                "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "outtmpl": outtmpl,
                "merge_output_format": "mp4",
                "quiet": True,
            }
            media_type = "video/mp4"
            expected_ext = "mp4"
        else:
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": outtmpl,
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                    }
                ],
                "quiet": True,
            }
            media_type = "audio/mpeg"
            expected_ext = "mp3"

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise HTTPException(status_code=500, detail="Failed to extract video info")

        # Find the downloaded file (postprocessor may change extension)
        files = list(Path(tmp_dir).glob("*.*"))
        if not files:
            raise HTTPException(status_code=500, detail="Download produced no output file")
        file_path = files[0]

        # Sanitize filename for Content-Disposition
        title = info.get("title", "download")[:80]
        safe_title = re.sub(r'[^\w\s\-.]', '', title).strip() or "download"
        filename = f"{safe_title}.{expected_ext}"

        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            filename=filename,
            background=BackgroundTask(shutil.rmtree, tmp_dir, ignore_errors=True),
        )
    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.exception("Download failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-food")
async def analyze_food(request: AnalyzeFoodRequest):
    """
    Analyze a food image and extract structured nutrition data.
    Vision analysis followed by structured nutrition extraction.
    """
    logger.info("POST /analyze-food (image %d chars base64)", len(request.imageBase64))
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
        logger.info("Vision analysis complete (%d chars)", len(analysis_text or ""))
        _log_truncated("OpenAI vision result", analysis_text or "", max_len=800)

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
        logger.info("OpenAI extraction result: %s", result_text)

        # Parse and return the structured JSON
        result = json.loads(result_text)

        # Normalize: model may return list, bare object, or full wrapper
        if isinstance(result, list):
            result = {"success": True, "data": {"items": result}, "error": None}
        elif isinstance(result, dict) and "data" not in result:
            result = {"success": True, "data": {"items": [result]}, "error": None}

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


@app.post("/recipe-suggester")
async def recipe_suggester(request: RecipeSuggesterRequest):
    """
    Suggest a recipe based on available ingredients.
    """
    logger.info("POST /recipe-suggester (%d ingredients)", len(request.ingredients))
    if not client.api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured",
        )

    try:
        user_message = json.dumps(request.ingredients)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": RECIPE_SUGGESTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
        )
        result_text = response.choices[0].message.content
        logger.info("Recipe-suggester result: %s", result_text[:200] + "..." if len(result_text or "") > 200 else result_text)

        result = json.loads(result_text)
        return result

    except json.JSONDecodeError as e:
        logger.warning("Recipe-suggester JSON decode error: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to parse model output as JSON: {str(e)}",
        )
    except Exception as e:
        logger.exception("Recipe-suggester failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
