"""Gestión de memoria de largo plazo para Aika:
- Resumen rodante de mensajes antiguos (fuera de la ventana reciente).
- Datos persistentes del usuario (nombre, preferencias, herramientas, etc.).
"""
import json
import logging
import sys
import threading

from anthropic import Anthropic

import config
import database

logger = logging.getLogger("aika.memory")

_session_locks = {}
_locks_guard = threading.Lock()


def _get_session_lock(session_id):
    with _locks_guard:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


def _parse_memory_response(raw_text):
    """Extrae {'summary': str, 'facts': dict} de la respuesta JSON del LLM."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    data = json.loads(text)
    summary = str(data.get("summary") or "").strip()
    raw_facts = data.get("facts") or {}
    facts = {}
    if isinstance(raw_facts, dict):
        for k, v in raw_facts.items():
            key = str(k).strip().lower()
            val = str(v).strip()
            if key and val:
                facts[key] = val
    return summary, facts


class MemoryManager:
    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = Anthropic(api_key=config.ANTHROPIC_API_KEY)
        return self._client

    def update_memory_sync(self, session_id, force=False):
        """Resume mensajes antiguos de session_id si alcanzan SUMMARY_BATCH_SIZE.
        Devuelve True si actualizó el resumen, False si no hacía falta o falló."""
        lock = _get_session_lock(session_id)
        if not lock.acquire(blocking=False):
            return False
        try:
            older = database.get_unsummarized_messages(
                session_id, keep_recent=config.HISTORY_MAX_MESSAGES
            )
            min_batch = 1 if force else max(1, getattr(config, "SUMMARY_BATCH_SIZE", 6))
            if len(older) < min_batch:
                return False

            current_summary = database.get_summary(session_id)["summary"]
            current_facts = database.get_memories(session_id)

            transcript = "\n".join(
                f"{'Usuario' if role == 'user' else 'Aika'}: {content}"
                for _mid, role, content in older
            )

            prompt = (
                "Actualiza el resumen rodante de la conversación y extrae datos persistentes "
                "del usuario (nombre, apodo, herramientas que usa, sistema, gustos, proyectos). "
                "Responde SOLO con un JSON válido con las claves exactas "
                '{"summary": "...", "facts": {"clave": "valor"}}.\n'
                "- 'summary' debe ser breve (máximo 5 frases), en español, conservando contexto útil.\n"
                "- En 'facts' incluye solo datos nuevos o actualizados claros (sin inventar nada).\n\n"
                f"Resumen anterior:\n{current_summary or '(vacío)'}\n\n"
                f"Datos conocidos actuales:\n{json.dumps(current_facts, ensure_ascii=False)}\n\n"
                f"Mensajes nuevos a incorporar:\n{transcript}"
            )

            response = self._get_client().messages.create(
                model=config.LLM_SUMMARY_MODEL,
                system="Eres un compactador de memoria conversacional. Responde únicamente JSON válido.",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=450,
            )
            text_block = next(
                (b for b in response.content if getattr(b, "type", None) == "text"), None
            )
            if not text_block:
                return False

            summary, facts = _parse_memory_response(text_block.text)
            if not summary:
                summary = current_summary

            last_id = older[-1][0]
            database.update_summary(session_id, summary, last_id)
            for k, v in facts.items():
                database.upsert_memory(session_id, k, v)
            logger.info(
                "Memoria actualizada para sesión %s: %d mensajes compactados, %d hechos guardados",
                session_id[:8], len(older), len(facts),
            )
            return True
        except Exception:
            logger.exception("Error actualizando resumen rodante para sesión %s", session_id)
            return False
        finally:
            lock.release()

    def maybe_update_memory_async(self, session_id):
        """Lanza la compactación en segundo plano para no añadir latencia al turno."""
        if "unittest" in sys.modules or not config.ANTHROPIC_API_KEY:
            return False
        older = database.get_unsummarized_messages(
            session_id, keep_recent=config.HISTORY_MAX_MESSAGES
        )
        if len(older) < max(1, getattr(config, "SUMMARY_BATCH_SIZE", 6)):
            return False
        threading.Thread(
            target=self.update_memory_sync,
            args=(session_id,),
            daemon=True,
            name=f"memory-{session_id[:6]}",
        ).start()
        return True


memory_manager = MemoryManager()
