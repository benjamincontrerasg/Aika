import logging
import os
import uuid

from openai import OpenAI

import config

logger = logging.getLogger("aika.transcriber")


class Transcriber:
    def __init__(self):
        self.client = None

    def _get_client(self):
        if self.client is None:
            self.client = OpenAI(
                api_key=config.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1",
            )
        return self.client

    def transcribe(self, audio_file):
        # Nombre único por llamada: antes era "temp_audio.wav" fijo, lo que
        # rompía con dos usuarios grabando al mismo tiempo.
        audio_path = os.path.join(config.TEMP_DIR, f"{uuid.uuid4().hex}_audio.wav")
        try:
            audio_file.save(audio_path)

            with open(audio_path, "rb") as file:
                transcription = self._get_client().audio.transcriptions.create(
                    file=(audio_path, file.read()),
                    model=config.WHISPER_MODEL,
                    response_format="text",
                )
            return transcription
        except Exception:
            logger.exception("Error en transcripción")
            return None
        finally:
            if os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
