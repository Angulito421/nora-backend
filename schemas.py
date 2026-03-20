"""
schemas.py — Sistema Integrado
Incluye fatigue_state opcional en ChatRequest para que el LLM
pueda adaptar su tono según el estado de somnolencia detectado.
"""

from typing import Optional, Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    # fatigue_state viene del frontend si la cámara está activa.
    # Es None si no hay cámara. El backend lo usa para adaptar el prompt.
    fatigue_state: Optional[Any] = Field(None)


class ChatResponse(BaseModel):
    assistant_reply: str
    audio_url: Optional[str] = None


class TranscribeResponse(BaseModel):
    transcription: str


class AudioChatResponse(BaseModel):
    transcription: str
    assistant_reply: str
    audio_url: Optional[str] = None