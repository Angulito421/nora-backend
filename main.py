"""
main.py — Sistema Integrado Nora
Igual que antes, pero chat_completion ahora recibe fatigue_state.
"""

import os
import uuid
import asyncio
import logging
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

import config

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from schemas import ChatRequest, ChatResponse, TranscribeResponse, AudioChatResponse
from openai_service import speech_to_text, chat_completion, text_to_speech

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("nora")

AUDIO_DIR = Path(tempfile.gettempdir()) / "nora_audio"
AUDIO_DIR.mkdir(exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚗  Nora backend arrancando...")
    logger.info(f"   Audio TTS: {AUDIO_DIR}")
    for f in AUDIO_DIR.glob("*.mp3"):
        f.unlink(missing_ok=True)
    yield
    logger.info("🛑  Nora backend detenido.")

app = FastAPI(title="Nora API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Nora API", "audio_dir": str(AUDIO_DIR),
            "openai_configured": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Texto → LLM (con fatigue_state opcional) → TTS"""
    logger.info(f"[/chat] Mensaje: {request.message[:60]!r}")
    if request.fatigue_state:
        logger.info(f"[/chat] Fatiga: {request.fatigue_state.get('state')} | riesgo {request.fatigue_state.get('finalRisk')}")

    try:
        # Pasar fatigue_state al LLM para adaptar el tono
        reply = await chat_completion(request.message, request.fatigue_state)
    except Exception as e:
        logger.error(f"[/chat] Error LLM: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    audio_url = None
    try:
        audio_url = await generate_tts_file(reply)
    except Exception as e:
        logger.warning(f"[/chat] TTS falló: {e}")

    return ChatResponse(assistant_reply=reply, audio_url=audio_url)


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio vacío.")
    try:
        text = await speech_to_text(audio_bytes, audio.filename or "audio.webm")
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))
    return TranscribeResponse(transcription=text)


@app.post("/chat-from-audio", response_model=AudioChatResponse)
async def chat_from_audio(audio: UploadFile = File(...)):
    """Audio → STT → LLM → TTS
    Nota: el fatigue_state no se envía aquí porque FormData no puede
    incluir JSON anidado fácilmente. El estado de fatiga se envía solo
    en /chat (entrada de texto). Para voz, el LLM usa el prompt base.
    En Fase 2 se puede añadir un campo hidden con el estado serializado.
    """
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio vacío.")

    try:
        transcription = await speech_to_text(audio_bytes, audio.filename or "audio.webm")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error STT: {e}")

    if not transcription.strip():
        raise HTTPException(status_code=422, detail="No se detectó habla.")

    try:
        reply = await chat_completion(transcription)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error LLM: {e}")

    audio_url = None
    try:
        audio_url = await generate_tts_file(reply)
    except Exception as e:
        logger.warning(f"[/chat-from-audio] TTS falló: {e}")

    return AudioChatResponse(transcription=transcription, assistant_reply=reply, audio_url=audio_url)


async def generate_tts_file(text: str) -> str:
    audio_data = await text_to_speech(text)
    filename   = f"{uuid.uuid4().hex}.mp3"
    filepath   = AUDIO_DIR / filename
    filepath.write_bytes(audio_data)
    asyncio.get_event_loop().call_later(60, _delete_file, filepath)
    return f"/audio/{filename}"

def _delete_file(filepath: Path):
    try:
        filepath.unlink(missing_ok=True)
        logger.info(f"[cleanup] {filepath.name}")
    except Exception as e:
        logger.warning(f"[cleanup] Error: {e}")