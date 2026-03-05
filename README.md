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
# Edit .env with your values

uvicorn main:app --reload
```

API runs at `http://localhost:8000`.

## Deployment (Vercel)

1. Connect the repo to Vercel.
2. Set environment variables in the Vercel dashboard (see `.env.example`).
3. Deploy. Vercel will build the Python runtime and use `api/index.py` as the handler.

## Environment variables

Copy `.env.example` to `.env` and fill in:

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key (when adding AI endpoints) |

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check for load balancers and monitoring |
