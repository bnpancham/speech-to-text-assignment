import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .db import Base, SessionLocal, engine, get_db
from .models import Transcription
from .schemas import TranscriptionCreate, TranscriptionOut, TranscriptionPage, TranscriptionUpdate
from .transcriber import Transcriber

log = logging.getLogger("stt")
logging.basicConfig(level=logging.INFO)

SAMPLE_RATE = 16000
SILENCE_RMS = float(os.getenv("SILENCE_RMS", "0.012"))      # normalised amplitude 0..1
SILENCE_SECONDS = float(os.getenv("SILENCE_SECONDS", "0.8"))  # pause that ends an utterance
PARTIAL_EVERY = 1.2   # seconds of new speech between interim results
MAX_UTTERANCE = 20.0  # force-finalise very long utterances

transcriber: Transcriber | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global transcriber
    Base.metadata.create_all(engine)
    log.info("Loading speech model...")
    transcriber = await asyncio.get_running_loop().run_in_executor(None, Transcriber)
    log.info("Model ready")
    yield


app = FastAPI(title="Speech to Text", lifespan=lifespan)
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------- CRUD API
@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": transcriber is not None}


@app.get("/api/transcriptions", response_model=TranscriptionPage)
def list_transcriptions(
    q: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(Transcription)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Transcription.title.ilike(like), Transcription.text.ilike(like)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = db.scalars(stmt.order_by(Transcription.created_at.desc()).limit(limit).offset(offset)).all()
    return {"items": items, "total": total}


@app.get("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def get_transcription(tid: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    return row


@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create_transcription(body: TranscriptionCreate, db: Session = Depends(get_db)):
    row = Transcription(**body.model_dump())
    db.add(row)
    db.commit()
    return row


@app.put("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def update_transcription(tid: int, body: TranscriptionUpdate, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    db.commit()
    return row


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete_transcription(tid: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    db.delete(row)
    db.commit()


# ------------------------------------------------------- live transcription
@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket, mode: str = "hinglish"):
    """Client streams raw 16 kHz mono PCM16 frames; server replies with JSON:
    {"type":"partial","text":...} while speaking, {"type":"final","text":...} after a pause,
    and {"type":"saved","id":...} once the session is stored (after the client sends {"type":"stop"})."""
    await ws.accept()
    loop = asyncio.get_running_loop()

    buf = bytearray()       # audio of the utterance in progress
    heard_speech = False
    silence = 0             # trailing silent samples
    since_partial = 0       # samples since last interim result
    finals: list[str] = []
    languages: list[str] = []
    total_samples = 0
    saved = False

    async def run(pcm: bytes):
        return await loop.run_in_executor(None, transcriber.transcribe, pcm, mode)

    async def finalise():
        nonlocal buf, heard_speech, silence, since_partial
        pcm, buf = bytes(buf), bytearray()
        heard_speech, silence, since_partial = False, 0, 0
        text, lang = await run(pcm)
        if text:
            finals.append(text)
            if lang:
                languages.append(lang)
            await ws.send_json({"type": "final", "text": text})

    def save() -> int | None:
        if not finals:
            return None
        with SessionLocal() as db:
            row = Transcription(
                title=finals[0][:60],
                text=" ".join(finals),
                language=mode,
                duration_seconds=round(total_samples / SAMPLE_RATE, 1),
            )
            db.add(row)
            db.commit()
            return row.id

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text"):
                if json.loads(msg["text"]).get("type") == "stop":
                    if heard_speech:
                        await finalise()
                    saved = True
                    await ws.send_json({"type": "saved", "id": save()})
                    break
                continue

            chunk = msg.get("bytes")
            if not chunk:
                continue
            samples = np.frombuffer(chunk, dtype=np.int16)
            n = samples.size
            total_samples += n
            rms = float(np.sqrt(np.mean((samples / 32768.0) ** 2))) if n else 0.0

            if rms >= SILENCE_RMS:
                heard_speech, silence = True, 0
            else:
                silence += n

            if not heard_speech:
                continue  # drop leading silence

            buf.extend(chunk)
            since_partial += n

            if silence >= SILENCE_SECONDS * SAMPLE_RATE or len(buf) >= MAX_UTTERANCE * SAMPLE_RATE * 2:
                await finalise()
            elif since_partial >= PARTIAL_EVERY * SAMPLE_RATE:
                since_partial = 0
                text, _ = await run(bytes(buf))
                if text:
                    await ws.send_json({"type": "partial", "text": text})
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket error")
    finally:
        if not saved and finals:  # client dropped without pressing stop
            save()


# ---------------------------------------------------------------- frontend
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
