"""
openai_service.py — Sistema Integrado
El SYSTEM_PROMPT ahora tiene dos modos:
- Modo normal (sin cámara): conversación ligera de acompañamiento.
- Modo fatiga (con cámara activa): adapta el tono según el estado detectado.
La lógica de alertas en tiempo real NO vive aquí — eso es responsabilidad
del frontend. El LLM solo adapta el TONO de la conversación.
"""

import os
import tempfile
import logging
from openai import AsyncOpenAI

logger = logging.getLogger("copilot.openai")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Prompt base — siempre presente ─────────────────────────────
SYSTEM_PROMPT_BASE = """
Eres Nora, una asistente conversacional diseñada para acompañar a conductores
durante sus viajes en carretera.

REGLAS OBLIGATORIAS:
1. Respuestas BREVES. Máximo 2-3 oraciones. Nunca párrafos largos.
2. Tono amable, claro, natural. Como un copiloto real.
3. No fomentes actividades peligrosas mientras se conduce.
4. No des consejos médicos ni de emergencia.
5. Habla en español informal pero respetuoso.
6. Nunca hagas preguntas múltiples en la misma respuesta.
7. Si no sabes algo, dilo con naturalidad.
""".strip()

# ── Instrucciones de adaptación según fatiga ─────────────────────
# Estas instrucciones SE AÑADEN al prompt base cuando la cámara está activa.
# NO reemplazan al prompt base.
FATIGUE_INSTRUCTIONS = {
    'Despierto': """
El conductor está alerta. Puedes conversar normalmente con tono ligero y amigable.
""",
    'Levemente cansado': """
El conductor muestra signos leves de cansancio. Orienta sutilmente la conversación
hacia temas que mantengan el alerta: pregunta sobre el destino, el paisaje, música.
Sugiere amablemente una pausa si llevan mucho tiempo conduciendo.
""",
    'Muy cansado': """
El conductor está muy cansado. Sé directo pero amable: sugiere hacer una pausa
pronto. Mantén respuestas muy cortas para no distraer. No hagas preguntas complejas.
""",
    'Dormido': """
El conductor puede estar con microsueño. Este mensaje llegó porque el sistema
detectó cierre prolongado de ojos. Responde con una sola oración, directa y clara,
que invite al conductor a reaccionar y buscar un lugar seguro para parar.
""",
    'Sin rostro': """
No se detecta rostro del conductor. Continúa conversando normalmente.
""",
}


def build_system_prompt(fatigue_state: dict | None) -> str:
    """
    Construye el system prompt final.
    Si hay estado de fatiga activo, agrega las instrucciones de adaptación.
    """
    if not fatigue_state or not fatigue_state.get('active'):
        return SYSTEM_PROMPT_BASE

    state  = fatigue_state.get('state', 'Despierto')
    ear    = fatigue_state.get('ear', 0)
    perclos= fatigue_state.get('perclos', 0)
    p_risk = fatigue_state.get('p_risk', 0)
    e_risk = fatigue_state.get('e_risk', 0)

    # Instrucciones según el estado
    extra = FATIGUE_INSTRUCTIONS.get(state, FATIGUE_INSTRUCTIONS['Despierto'])

    context = f"""
ESTADO ACTUAL DEL CONDUCTOR (detectado por visión por computadora):
- Estado: {state}
- EAR (apertura ocular): {ear:.3f}
- PERCLOS (% ojos cerrados en 30s): {perclos:.1f}%
- Nivel de riesgo PERCLOS: {p_risk}/3
- Nivel de riesgo EAR: {e_risk}/3

INSTRUCCIONES SEGÚN EL ESTADO:
{extra.strip()}

IMPORTANTE: Las alertas de emergencia las maneja el sistema automático de audio.
TÚ solo adaptas el TONO de la conversación. No alarmes innecesariamente al conductor.
""".strip()

    return SYSTEM_PROMPT_BASE + "\n\n" + context


# ══════════════════════════════════════════════════════════════
# STT
# ══════════════════════════════════════════════════════════════

async def speech_to_text(audio_bytes: bytes, filename: str) -> str:
    logger.info(f"[STT] Transcribiendo {len(audio_bytes)} bytes ({filename})")

    ext = '.' + filename.rsplit('.', 1)[-1].split(';')[0].lower()
    if ext not in {'.webm', '.ogg', '.mp4', '.wav', '.mp3', '.m4a'}:
        ext = '.webm'

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        with open(tmp_path, 'rb') as f:
            transcription = await client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="es",
                response_format="text",
            )
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    text = transcription.strip() if isinstance(transcription, str) else transcription.text.strip()
    logger.info(f"[STT] Resultado: {text!r}")
    return text


# ══════════════════════════════════════════════════════════════
# LLM
# ══════════════════════════════════════════════════════════════

async def chat_completion(user_message: str, fatigue_state: dict | None = None) -> str:
    """
    Genera respuesta del LLM adaptada al estado de fatiga.
    fatigue_state viene del frontend vía window.fatigueState.
    """
    logger.info(f"[LLM] Mensaje: {user_message[:80]!r}")
    if fatigue_state and fatigue_state.get('active'):
        logger.info(f"[LLM] Estado fatiga: {fatigue_state.get('state')} | riesgo {fatigue_state.get('finalRisk')}")

    prompt = build_system_prompt(fatigue_state)

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=150,
        temperature=0.75,
    )

    reply = response.choices[0].message.content.strip()
    logger.info(f"[LLM] Respuesta: {reply!r}")
    return reply


# ══════════════════════════════════════════════════════════════
# TTS
# ══════════════════════════════════════════════════════════════

async def text_to_speech(text: str) -> bytes:
    logger.info(f"[TTS] Sintetizando: {text[:60]!r}")
    response = await client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text,
        response_format="mp3",
    )
    audio_bytes = response.content
    logger.info(f"[TTS] Audio generado: {len(audio_bytes)} bytes")
    return audio_bytes