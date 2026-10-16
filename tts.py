import logging
import threading

import requests

import config

logger = logging.getLogger("icata-bot.tts")

# ---------------------------------------------------------------------------
# Kokoro singleton — se crea una sola vez con un lock para thread-safety.
# ---------------------------------------------------------------------------
_kokoro_pipeline = None
_kokoro_lock = threading.Lock()


def _get_kokoro_pipeline():
    """Devuelve (o crea) el KPipeline singleton para Kokoro TTS.
    Si el paquete no está instalado, devuelve None y loguea un error claro."""
    global _kokoro_pipeline
    if _kokoro_pipeline is not None:
        return _kokoro_pipeline

    with _kokoro_lock:
        # Double-check locking
        if _kokoro_pipeline is not None:
            return _kokoro_pipeline

        try:
            from kokoro import KPipeline
        except ImportError:
            logger.error(
                "El paquete 'kokoro' no está instalado. "
                "Instálalo con: pip install kokoro soundfile\n"
                "También necesitas espeak-ng en el PATH."
            )
            return None

        try:
            pipeline = KPipeline(lang_code=config.KOKORO_LANG)
            _kokoro_pipeline = pipeline
            logger.info("Kokoro TTS inicializado (lang=%s)", config.KOKORO_LANG)
            return _kokoro_pipeline
        except Exception:
            logger.exception("Error al inicializar KPipeline de Kokoro")
            return None


class TTS:
    def __init__(self):
        self.api_key = config.ELEVENLABS_API_KEY
        self.voice_id = config.ELEVENLABS_VOICE_ID
        self.url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"

    def process(self, text, output_path):
        """Genera audio a partir de texto y lo guarda en output_path.
        Devuelve True/False según si tuvo éxito."""
        if config.TTS_PROVIDER == "kokoro":
            return self._process_kokoro(text, output_path)
        return self._process_elevenlabs(text, output_path)

    # ------------------------------------------------------------------
    # ElevenLabs (código original, sin cambios)
    # ------------------------------------------------------------------
    def _process_elevenlabs(self, text, output_path):
        """Genera audio con la API de ElevenLabs (mp3)."""
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key,
        }
        data = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }

        try:
            response = requests.post(self.url, json=data, headers=headers, timeout=30)

            if response.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(response.content)
                return True

            logger.error("ElevenLabs devolvió %s: %s", response.status_code, response.text)
            return False
        except requests.exceptions.Timeout:
            logger.error("Timeout al conectar con ElevenLabs")
            return False
        except requests.exceptions.RequestException:
            logger.exception("Error de conexión con ElevenLabs")
            return False

    # ------------------------------------------------------------------
    # Kokoro (local, sin internet)
    # ------------------------------------------------------------------
    def _process_kokoro(self, text, output_path):
        """Genera audio con Kokoro TTS (WAV 24 kHz).
        Escribe en output_path independientemente de su extensión."""
        pipeline = _get_kokoro_pipeline()
        if pipeline is None:
            return False

        try:
            import numpy as np
            import soundfile as sf
        except ImportError:
            logger.error(
                "Falta 'soundfile' o 'numpy'. "
                "Instálalos con: pip install soundfile numpy"
            )
            return False

        voice = config.KOKORO_VOICE or "ef_dora"
        speed = config.KOKORO_SPEED

        try:
            segments = []
            for _graphemes, _phonemes, audio_chunk in pipeline(
                text, voice=voice, speed=speed
            ):
                if audio_chunk is not None:
                    segments.append(audio_chunk)

            if not segments:
                logger.error("Kokoro no generó ningún segmento de audio")
                return False

            audio = np.concatenate(segments)
            sf.write(output_path, audio, 24000)
            return True

        except Exception:
            logger.exception("Error al generar audio con Kokoro")
            return False
