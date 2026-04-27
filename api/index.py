import base64
import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

load_dotenv()

MATCHING_THRESHOLD = int(os.getenv("MATCHING_THRESHOLD", "90"))

OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI()


@app.on_event("startup")
def startup():
    logger.info("Synergrowth API started (OpenRouter vision analyze)")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _data_url(content: bytes, upload: UploadFile) -> str:
    ct = upload.content_type or "image/jpeg"
    if not ct.startswith("image/"):
        ct = "image/jpeg"
    b64 = base64.standard_b64encode(content).decode("utf-8")
    return f"data:{ct};base64,{b64}"


def _openrouter_client() -> OpenAI:
    if not OPENROUTER_API_KEY.strip():
        raise HTTPException(
            status_code=500,
            detail="OPENROUTER_API_KEY is not configured",
        )
    default_headers: dict[str, str] = {}
    referer = os.getenv("OPENROUTER_HTTP_REFERER")
    title = os.getenv("OPENROUTER_APP_TITLE", "SynergrowthInspection")
    if referer:
        default_headers["HTTP-Referer"] = referer
    if title:
        default_headers["X-Title"] = title
    kwargs: dict[str, Any] = {
        "base_url": OPENROUTER_BASE_URL,
        "api_key": OPENROUTER_API_KEY,
    }
    if default_headers:
        kwargs["default_headers"] = default_headers
    return OpenAI(**kwargs)


def _strip_code_fence(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        start = content.find("\n") + 1
        end = content.rfind("```")
        content = content[start:end] if end > start else content[start:]
    return content.strip()


@app.get("/health")
def healthcheck():
    logger.info("GET /health")
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze(
    product_image: UploadFile = File(
        ..., description="Approved reference image for this inspection point"
    ),
    captured_photo: UploadFile = File(
        ..., description="Photo captured on the line to compare"
    ),
    product_model: str | None = Form(None),
    inspection_point: str | None = Form(None),
    expected_specs: str | None = Form(None),
    production_line: str | None = Form(None),
    station_number: str | None = Form(None),
    production_shift: str | None = Form(None),
    operator: str | None = Form(None),
    device_id: str | None = Form(None),
):
    """
    Compare reference vs captured industrial component photos via OpenRouter (vision).
    Emphasizes specification text; e.g. 40A vs 400A is a critical mismatch.
    """
    logger.info("POST /analyze model=%s", OPENROUTER_MODEL)

    try:
        ref_bytes = await product_image.read()
        cap_bytes = await captured_photo.read()
    except Exception as e:
        logger.error("Failed to read image files: %s", e)
        raise HTTPException(status_code=400, detail="Failed to read image files")

    ref_url = _data_url(ref_bytes, product_image)
    cap_url = _data_url(cap_bytes, captured_photo)

    meta_bits = [
        f"product_model={product_model}" if product_model else None,
        f"inspection_point={inspection_point}" if inspection_point else None,
        f"expected_specs={expected_specs}" if expected_specs else None,
        f"production_line={production_line}" if production_line else None,
        f"station_number={station_number}" if station_number else None,
        f"production_shift={production_shift}" if production_shift else None,
        f"operator={operator}" if operator else None,
        f"device_id={device_id}" if device_id else None,
    ]
    meta_line = " | ".join(m for m in meta_bits if m) or "(no extra metadata)"

    system_prompt = (
        "You are an expert industrial electrical / mechanical quality inspector. "
        "You compare an APPROVED REFERENCE image (first image) with a CAPTURED "
        "inspection image (second image) of the same type of component or label area.\n\n"
        "Priority order:\n"
        "1) Read and compare ALL visible specification TEXT: ratings, current (e.g. A), "
        "voltage (V), power (W/kW), frequency (Hz), poles, trip curves, part numbers, "
        "model numbers, serials, date/lot codes, certifications (UL/CE), polarity, "
        "terminal labels, warnings, wire gauge, torque, IP ratings, etc.\n"
        "2) Treat digit and unit changes as CRITICAL: 40A vs 400A is a total mismatch, "
        "not a minor difference. Similarly 230V vs 400V, 50Hz vs 60Hz, etc.\n"
        "3) Only after text/spec comparison, consider layout, markings, damage, "
        "and obvious wrong component.\n"
        "Visual similarity alone must NOT yield a high matching_rate if any critical "
        "spec text disagrees.\n"
        "If glare/occlusion makes reading uncertain, lower confidence and mention it."
    )

    user_prompt = (
        f"Job metadata: {meta_line}\n\n"
        "Image 1 = REFERENCE (gold standard). Image 2 = CAPTURED (candidate).\n"
        "Steps:\n"
        "- Extract key spec strings from REFERENCE.\n"
        "- Extract key spec strings from CAPTURED.\n"
        "- Compare token-by-token for numbers/units/part numbers; list mismatches.\n"
        "- If expected_specs was provided, treat conflicts with it as critical too.\n\n"
        "Return ONLY valid JSON with exactly these keys:\n"
        '"matching_rate": number 0-100 (100 = all critical specs match),\n'
        '"confidence": number 0-100 (your certainty in the pass/fail decision),\n'
        '"explanation": string, one or two sentences citing concrete text differences '
        "or stating all critical specs match.\n"
        "No markdown, no code fences, JSON only."
    )

    client = _openrouter_client()

    try:
        response = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": ref_url}},
                        {"type": "image_url", "image_url": {"url": cap_url}},
                    ],
                },
            ],
            max_tokens=512,
        )
    except Exception as e:
        logger.error("OpenRouter API error: %s", e)
        raise HTTPException(status_code=500, detail="Image analysis failed")

    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise HTTPException(status_code=500, detail="Empty response from model")

    content = _strip_code_fence(content)

    try:
        parsed: dict[str, Any] = json.loads(content)
        matching_rate = float(parsed.get("matching_rate", 0))
        confidence = float(parsed.get("confidence", matching_rate))
        explanation = str(
            parsed.get("explanation")
            or parsed.get("justification")
            or "No explanation provided."
        )
    except (json.JSONDecodeError, ValueError) as e:
        logger.error("Failed to parse model response: %s | %s", e, content[:500])
        raise HTTPException(status_code=500, detail="Invalid model response format")

    matching_rate = max(0.0, min(100.0, matching_rate))
    confidence = max(0.0, min(100.0, confidence))

    prediction = "pass" if matching_rate >= MATCHING_THRESHOLD else "fail"
    score = matching_rate / 100.0

    result = {
        "prediction": prediction,
        "confidence": confidence,
        "matching_rate": matching_rate,
        "explanation": explanation,
        "justification": explanation,
        "score": score,
    }
    logger.info("Analyze result: %s", {k: result[k] for k in ("prediction", "matching_rate", "confidence")})
    return result
