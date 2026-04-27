# synergrowth-python-api

Python FastAPI backend for Synergrowth, deployed on Vercel as serverless functions.

## Project structure (Vercel-compatible)

```
synergrowth-python-api/
├── api/
│   └── index.py          # FastAPI app + routes (Vercel serverless handler)
├── main.py               # Re-exports app for local dev
├── vercel.json           # Rewrites all traffic to /api
├── requirements.txt
├── .env.example
├── Procfile              # Heroku-style deployment (optional)
└── README.md
```

- **`api/index.py`**: Single serverless handler. Vercel maps `/api` to this file.
- **`main.py`**: Re-exports `app` from `api.index` for `uvicorn main:app --reload`.
- **`vercel.json`**: Rewrites all requests to `/api` so the FastAPI app receives every route.

## Local development

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your OpenRouter key and model

uvicorn main:app --reload
```

API runs at `http://localhost:8000`.

## Deployment (Vercel)

1. Connect the repo to Vercel.
2. Set environment variables for **Production** in the Vercel dashboard (**Settings → Environment Variables**) or with `npx vercel env add <NAME> production` (see `.env.example`).
3. Deploy: `npx vercel deploy --prod`.

**Production base URL:** `https://synergrowth-python-api.vercel.app`  
Health check: `GET https://synergrowth-python-api.vercel.app/health`

## Environment variables

Copy `.env.example` to `.env` and fill in:

| Variable | Description |
|----------|-------------|
| `OPENROUTER_API_KEY` | API key from [OpenRouter](https://openrouter.ai/) |
| `OPENROUTER_MODEL` | Vision-capable model id (e.g. `openai/gpt-4o-mini`) |
| `MATCHING_THRESHOLD` | PASS if `matching_rate` ≥ this value (0–100) |
| `OPENROUTER_BASE_URL` | Optional; default `https://openrouter.ai/api/v1` |
| `OPENROUTER_HTTP_REFERER` | Optional site URL for OpenRouter rankings |
| `OPENROUTER_APP_TITLE` | Optional app title header for OpenRouter |

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check for load balancers and monitoring |
| POST | `/analyze` | Multipart: `product_image` (reference), `captured_photo` (live). Optional form fields: `product_model`, `inspection_point`, `expected_specs`, `production_line`, `station_number`, `production_shift`, `operator`, `device_id`. Returns JSON: `prediction` (`pass`/`fail`), `confidence` (0–100), `matching_rate` (0–100), `explanation`, `justification` (same as explanation), `score` (`matching_rate`/100). |

### Example: `curl` (two images)

```bash
curl -s -X POST "http://127.0.0.1:8000/analyze" \
  -F "product_image=@/path/to/reference.jpg" \
  -F "captured_photo=@/path/to/captured.jpg" \
  -F "product_model=TEST" \
  -F "inspection_point=Rating label"
```
