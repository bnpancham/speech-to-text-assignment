# Speech to Text: real-time Hindi + English transcription

Speak into your browser mic; words are transcribed live and each session is saved to a database.
A dashboard lists the history with full CRUD (create, read, edit, delete) and search.

**Stack:** FastAPI, WebSocket streaming, faster-whisper (open-source Whisper, self-hosted),
PostgreSQL (SQLite fallback for local dev), vanilla JS + AudioWorklet frontend.

## How it works
1. Browser captures mic audio, downsamples to 16 kHz PCM16 in an AudioWorklet, streams it over `/ws/transcribe`.
2. Server buffers the current utterance, runs Whisper every ~1.2 s for interim text (grey), and finalises after a ~0.8 s pause.
3. On "Stop and save" the full session is stored in the `transcriptions` table.
4. `/api/transcriptions` provides REST CRUD + search + pagination for the dashboard.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
WHISPER_MODEL=base uvicorn app.main:app --reload     # SQLite by default
# open http://localhost:8000  (mic works on localhost without HTTPS)
```

## Run with Docker (Postgres included)
```bash
docker compose up --build
```

## Deploy
Browsers require **HTTPS** for microphone access on non-localhost hosts, so use a host that gives you TLS.
- **Render / Railway / Fly.io:** create a Web Service from this repo (Docker), add a managed Postgres,
  and set `DATABASE_URL`. Use at least 2 GB RAM for `small`; use `WHISPER_MODEL=base` on small instances.
- **Hugging Face Spaces (Docker SDK):** free CPU tier works with `WHISPER_MODEL=base`; set `DATABASE_URL` to a free Neon/Supabase Postgres.

## Hindi + English notes
Whisper has no true code-switching mode. The "Hindi + English" modes force Hindi decoding with a Hinglish
prompt so English words stay in English. For better accuracy use `WHISPER_MODEL=medium` or `large-v3`
(needs more RAM / a GPU: `WHISPER_DEVICE=cuda WHISPER_COMPUTE=float16`).

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/transcriptions?q=&limit=&offset=` | list / search |
| GET | `/api/transcriptions/{id}` | read one |
| POST | `/api/transcriptions` | create |
| PUT | `/api/transcriptions/{id}` | update title/text |
| DELETE | `/api/transcriptions/{id}` | delete |
| WS | `/ws/transcribe?mode=hinglish` | live audio in, text out |
