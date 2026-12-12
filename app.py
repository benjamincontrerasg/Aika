import glob
import hmac
import json
import logging
import logging.handlers
import os
import re
import subprocess
import threading
import time
import uuid
from functools import wraps

from flask import Flask, Response, jsonify, render_template, request, session, stream_with_context
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import config
import database
import pc_tools
import code_agent
import computer_use
from browser_tool import browser_automation
from llm import LLM
from memory import memory_manager
from pc_command import PcCommand
from rvc_client import rvc_client
from transcriber import Transcriber
from tts import TTS
from weather import Weather

# Add file handler for debugging — RotatingFileHandler to prevent unbounded growth.
file_handler = logging.handlers.RotatingFileHandler(
    "app_debug.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
file_handler.setFormatter(file_formatter)

logging.basicConfig(
    level=logging.DEBUG if config.FLASK_DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), file_handler]
)
logger = logging.getLogger("aika")

app = Flask(__name__)
@app.after_request
def enable_wasm_threads(response):
    # ONNX Runtime's threaded WebAssembly binary requires cross-origin isolation.
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Embedder-Policy", "require-corp")
    return response

def _load_or_create_secret_key():
    env_secret = os.getenv("FLASK_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret
    if "unittest" in sys.modules:
        return os.urandom(24).hex()
    secret_file = os.path.join(config.DATA_DIR, ".flask_secret")
    try:
        if os.path.exists(secret_file):
            with open(secret_file, "r", encoding="utf-8") as f:
                val = f.read().strip()
                if val:
                    return val
        val = os.urandom(24).hex()
        with open(secret_file, "w", encoding="utf-8") as f:
            f.write(val)
        return val
    except OSError:
        return os.urandom(24).hex()


# Persistir la clave local en .flask_secret cuando no hay FLASK_SECRET_KEY en .env,
# para no perder historial ni memorias al reiniciar la app de escritorio.
app.secret_key = _load_or_create_secret_key()

# Para evitar ventanas cmd al usar subprocess en Windows
import sys
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


# --- Rate Limiting ---
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],  # Sin límite global, solo en endpoints específicos
    storage_uri="memory://",
)

os.makedirs(config.TEMP_DIR, exist_ok=True)
os.makedirs(config.STATIC_DIR, exist_ok=True)

transcriber = Transcriber()
tts = TTS()
weather = Weather()
pc = PcCommand()

# --- Precalentamiento de RVC ---
_warmup_started = False


def warmup_rvc():
    """Lanza en un hilo de fondo el inicio del worker RVC y una conversión de prueba
    para que los modelos y rmvpe queden en la caché del sistema/GPU. No bloquea ni rompe el arranque."""
    global _warmup_started
    if not config.USE_RVC or _warmup_started or "unittest" in sys.modules:
        return
    _warmup_started = True

    def _warmup_task():
        warmup_id = f"warmup_{uuid.uuid4().hex[:8]}"
        warmup_wav = os.path.join(config.TEMP_DIR, f"{warmup_id}_in.wav")
        warmup_out = os.path.join(config.TEMP_DIR, f"{warmup_id}_out.wav")
        try:
            logger.info("Precalentamiento RVC: iniciando worker persistente...")
            rvc_client.start()
            logger.info("Precalentamiento RVC: generando audio corto con ffmpeg...")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "0.5", warmup_wav],
                check=True, capture_output=True, creationflags=CREATE_NO_WINDOW
            )
            logger.info("Precalentamiento RVC: ejecutando inferencia de calentamiento...")
            ok = rvc_client.convert(warmup_wav, warmup_out)
            if ok:
                logger.info("Precalentamiento RVC completado con éxito (worker y rmvpe calientes).")
            else:
                logger.warning("Precalentamiento RVC no completó con éxito la conversión de prueba.")
        except Exception as e:
            logger.warning("Precalentamiento RVC falló o fue omitido: %s", e)
        finally:
            for f in (warmup_wav, warmup_out):
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except OSError:
                        pass

    threading.Thread(target=_warmup_task, daemon=True, name="rvc-warmup").start()


warmup_rvc()

# --- Timestamp de la última limpieza de audio ---
_last_audio_cleanup = 0.0


# --- Auth middleware ---
def require_api_key(f):
    """Decorator: si config.API_KEY está configurado, exige el header X-API-Key.
    Usa hmac.compare_digest para una comparación en tiempo constante y evitar
    timing attacks si el servicio se expone más allá de localhost."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if config.API_KEY:
            provided = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(provided, config.API_KEY):
                return jsonify({"error": "API key inválida o no proporcionada"}), 401
        return f(*args, **kwargs)
    return decorated


def get_sid():
    sid = session.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        session["sid"] = sid
    return sid


def _cleanup_old_audio():
    """Borra WAVs en static/ con más de AUDIO_CLEANUP_MAX_AGE segundos.
    Se throttlea a máximo una ejecución cada 5 minutos."""
    global _last_audio_cleanup
    now = time.time()
    if now - _last_audio_cleanup < 300:  # 5 minutos
        return
    _last_audio_cleanup = now

    cutoff = now - config.AUDIO_CLEANUP_MAX_AGE
    count = 0
    for wav in glob.glob(os.path.join(config.STATIC_DIR, "*_response*.wav")):
        try:
            if os.path.getmtime(wav) < cutoff:
                os.remove(wav)
                count += 1
        except OSError:
            pass
    if count:
        logger.info("Limpieza de audio: %d archivos eliminados de static/", count)


@app.before_request
def before_request_cleanup():
    _cleanup_old_audio()


@app.route("/")
def index():
    return render_template(
        "recorder.html",
        api_key=config.API_KEY,
        wake_word=config.WAKE_WORD,
        conversation_window_seconds=config.CONVERSATION_WINDOW_SECONDS,
    )


@app.route("/history", methods=["GET"])
def history_route():
    sid = get_sid()
    offset = request.args.get("offset", 0, type=int)
    limit = request.args.get("limit", 50, type=int)
    history = database.get_full_history_for_ui(sid, offset=offset, limit=limit)
    total = database.get_message_count(sid)
    return jsonify({"messages": history, "total": total, "offset": offset, "limit": limit})


@app.route("/memories", methods=["GET", "POST", "DELETE"])
@require_api_key
def memories_route():
    sid = get_sid()
    if request.method == "GET":
        return jsonify({
            "memories": database.get_memories(sid),
            "summary": database.get_summary(sid)["summary"],
        })
    data = request.get_json(silent=True) or {}
    if request.method == "POST":
        ok = database.upsert_memory(sid, data.get("key"), data.get("value"))
        if not ok:
            return jsonify({"error": "Debes indicar 'key' y 'value'"}), 400
        return jsonify({"result": "ok", "memories": database.get_memories(sid)})
    # DELETE
    if data.get("clear_summary"):
        database.update_summary(sid, "", 0)
        return jsonify({"result": "ok", "summary": ""})
    ok = database.delete_memory(sid, data.get("key"))
    return jsonify({"result": "ok", "deleted": ok, "memories": database.get_memories(sid)})


# --- Tool executors registry ---
# Maps tool names to callables that receive args and return a result dict.
# Adding a new tool only requires a new entry here + in llm.get_tools().
TOOL_EXECUTORS = {
    "get_weather": lambda args: weather.get(args.get("ubicacion")),
    "open_desktop_app": lambda args: _execute_open_app(args),
    "control_volume": lambda args: pc_tools.control_volume(args.get("action"), args.get("level")),
    "media_control": lambda args: pc_tools.media_control(args.get("action")),
    "open_url": lambda args: pc_tools.open_url(args.get("url")),
    "search_files": lambda args: pc_tools.search_files(
        args.get("query"), args.get("directory"), args.get("max_results", 15)
    ),
    "clipboard_read": lambda _args: pc_tools.clipboard_read(),
    "clipboard_write": lambda args: pc_tools.clipboard_write(args.get("text")),
    "take_screenshot": lambda args: pc_tools.take_screenshot(args.get("analyze_question")),
    "type_text": lambda args: pc_tools.type_text(args.get("text"), args.get("press_enter", False)),
    "browser_action": lambda args: browser_automation.run_action(
        args.get("action"),
        url=args.get("url"),
        selector=args.get("selector"),
        text=args.get("text"),
        key=args.get("key"),
    ),
    "delegate_coding_task": lambda args: code_agent.run_coding_task(
        args.get("task"),
        project_dir=args.get("project_dir"),
        session_id=args.get("session_id"),
    ),
    "computer_use": lambda args: computer_use.run_computer_use(
        args.get("task"),
        max_steps=args.get("max_steps"),
    ),
}


def _build_tool_executors(sid):
    def _remember(args):
        ok = database.upsert_memory(sid, args.get("key"), args.get("value"))
        return {
            "success": ok,
            "key": args.get("key"),
            "value": args.get("value"),
            "message": "Dato guardado" if ok else "No pude guardar ese dato",
        }

    def _forget(args):
        ok = database.delete_memory(sid, args.get("key"))
        return {"success": ok, "key": args.get("key")}

    return {
        **TOOL_EXECUTORS,
        "remember_fact": _remember,
        "forget_fact": _forget,
    }


def _extract_wake_word_command(text, wake_word=None):
    """Detecta la palabra de activación (ej: 'Aika...') y devuelve (matched, comando)."""
    raw = (text or "").strip()
    if not raw:
        return False, ""
    target = re.escape((wake_word or config.WAKE_WORD or "aika").strip().lower())
    # Variantes fonéticas frecuentes en Whisper para "Aika"
    variants = f"(?:{target}|aika|ayka|aica|ayca|ika)"
    pattern = re.compile(
        rf"^\s*(?:(?:oye|hey|eh|hola|oiga|buenas)\s+)*{variants}\b[,.:;!?\-]*\s*(.*)$",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.match(raw)
    if match:
        return True, match.group(1).strip()

    # También detectar si la palabra clave aparece después de una muletilla corta
    inline = re.search(rf"\b{variants}\b[,.:;!?\-]*\s*(.*)$", raw, re.IGNORECASE | re.DOTALL)
    if inline:
        prefix = raw[:inline.start()].strip()
        if len(prefix.split()) <= 2:
            return True, inline.group(1).strip()
    return False, raw


def _execute_open_app(args):
    app_name = args.get("app_name")
    opened = pc.open_app(app_name)
    return {
        "success": opened,
        "app_name": app_name,
        "message": f"Se abrió {app_name}" if opened else f"No se pudo abrir {app_name}",
    }


def _split_text_for_tts(text, max_chars=220):
    """Agrupa frases cortas para reducir llamadas a TTS sin exceder el límite."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    chunks = []
    current = ""

    for sentence in sentences:
        for word in sentence.split():
            if current and len(current) + len(word) + 1 > max_chars:
                chunks.append(current)
                current = ""
            while len(word) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(word[:max_chars])
                word = word[max_chars:]
            current = f"{current} {word}".strip()
        if current and len(current) >= max_chars * 0.7:
            chunks.append(current)
            current = ""

    if current:
        chunks.append(current)
    return chunks or [text.strip()]


def _synthesize_phrase(phrase, req_id, index):
    """Generate one speech chunk and publish only its final WAV."""
    tts_path = os.path.join(config.TEMP_DIR, f"{req_id}_{index}_tts.mp3")
    rvc_input = os.path.join(config.TEMP_DIR, f"{req_id}_{index}_rvc_input.wav")
    rvc_output = os.path.join(config.TEMP_DIR, f"{req_id}_{index}_rvc.wav")
    audio_name = f"{req_id}_response_{index:03d}.wav"
    audio_path = os.path.join(config.STATIC_DIR, audio_name)
    ffmpeg_output = rvc_input if config.USE_RVC else audio_path
    timings = {"tts": 0.0, "ffmpeg": 0.0, "rvc": 0.0}
    try:
        started = time.perf_counter()
        if not tts.process(phrase, tts_path):
            raise RuntimeError("Falló la generación de voz")
        timings["tts"] = time.perf_counter() - started

        started = time.perf_counter()
        subprocess.run(
            ["ffmpeg", "-y", "-i", tts_path,
             *(["-ar", "16000", "-ac", "1"] if config.USE_RVC else []), ffmpeg_output],
            check=True, capture_output=True, creationflags=CREATE_NO_WINDOW
        )
        timings["ffmpeg"] = time.perf_counter() - started

        if config.USE_RVC:
            started = time.perf_counter()
            if not rvc_client.convert(rvc_input, rvc_output):
                raise RuntimeError("RVC no pudo procesar el audio")
            timings["rvc"] = time.perf_counter() - started
            os.replace(rvc_output, audio_path)
        return audio_name, timings
    except Exception:
        if os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass
        raise
    finally:
        for path in (tts_path, rvc_input, rvc_output):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


def _stream_llm_and_tts(text_input, sid):
    """Streams Claude text deltas and speaks completed sentence chunks."""
    published_audio = []
    stream_completed = [False]

    @stream_with_context
    def generate():
        started = time.perf_counter()
        history = database.get_history(sid)
        memories = database.get_memories(sid)
        summary = database.get_summary(sid)["summary"]
        executors = _build_tool_executors(sid)
        t_llm_start = time.perf_counter()
        req_id = uuid.uuid4().hex
        response_parts = []
        sentence_buffer = ""
        speech_buffer = ""
        audio_index = 0
        first_sentence = True
        tts_time = ffmpeg_time = rvc_time = 0.0
        used_tools = []
        token_stream = None

        yield json.dumps({"type": "message_start", "user_text": text_input}, ensure_ascii=False) + "\n"

        def on_tool_call(name, _args):
            used_tools.append(name)

        def render_phrase(phrase):
            nonlocal audio_index, tts_time, ffmpeg_time, rvc_time
            audio_name, timings = _synthesize_phrase(phrase, req_id, audio_index)
            audio_index += 1
            tts_time += timings["tts"]
            ffmpeg_time += timings["ffmpeg"]
            rvc_time += timings["rvc"]
            audio_path = os.path.join(config.STATIC_DIR, audio_name)
            published_audio.append(audio_path)
            return {"type": "audio", "file": f"/static/{audio_name}"}

        def complete_sentences(buffer):
            sentences = []
            while True:
                match = re.search(r"(?<=[.!?])(?:\s+|$)|\n+", buffer)
                if not match:
                    break
                sentence = buffer[:match.start()].strip()
                buffer = buffer[match.end():]
                if sentence:
                    sentences.append(sentence)
            return sentences, buffer

        try:
            token_stream = LLM(history, memories=memories, summary=summary).stream_tool_loop(
                text_input, executors, on_tool_call=on_tool_call
            )
            while True:
                try:
                    delta = next(token_stream)
                except StopIteration as completed:
                    final_text = completed.value or ""
                    break
                while used_tools:
                    yield json.dumps({"type": "tool", "name": used_tools.pop(0)}, ensure_ascii=False) + "\n"
                response_parts.append(delta)
                sentence_buffer += delta
                yield json.dumps({"type": "text_delta", "text": delta}, ensure_ascii=False) + "\n"
                sentences, sentence_buffer = complete_sentences(sentence_buffer)
                for sentence in sentences:
                    speech_buffer = f"{speech_buffer} {sentence}".strip()
                    if first_sentence or len(speech_buffer) >= 150:
                        phrases = _split_text_for_tts(speech_buffer)
                        speech_buffer = ""
                        first_sentence = False
                        for phrase in phrases:
                            try:
                                audio_event = render_phrase(phrase)
                            except Exception as exc:
                                logger.exception("No se pudo sintetizar un fragmento")
                                yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"
                                break
                            yield json.dumps(audio_event, ensure_ascii=False) + "\n"
        except Exception:
            logger.exception("Error al procesar el LLM en modo streaming")
            final_text = "".join(response_parts)
            if not final_text:
                final_text = "Se me trabó el cerebro, repite lo que dijiste."
                response_parts.append(final_text)
                sentence_buffer = final_text
                yield json.dumps({"type": "text_delta", "text": final_text}, ensure_ascii=False) + "\n"
        finally:
            if token_stream is not None and hasattr(token_stream, "close"):
                try:
                    token_stream.close()
                except Exception:
                    pass
        t_llm = time.perf_counter() - t_llm_start
        response_text = "".join(response_parts) or final_text or "..."

        while used_tools:
            yield json.dumps({"type": "tool", "name": used_tools.pop(0)}, ensure_ascii=False) + "\n"

        # SDKs normally expose every text delta. This fallback also handles a
        # final response containing text but no text_stream deltas.
        if not response_parts:
            response_text = final_text or "..."
            yield json.dumps({"type": "text_delta", "text": response_text}, ensure_ascii=False) + "\n"
            sentence_buffer = response_text

        if sentence_buffer.strip():
            speech_buffer = f"{speech_buffer} {sentence_buffer.strip()}".strip()
        if speech_buffer:
            for phrase in _split_text_for_tts(speech_buffer):
                try:
                    yield json.dumps(render_phrase(phrase), ensure_ascii=False) + "\n"
                except Exception as exc:
                    logger.exception("No se pudo sintetizar el último fragmento")
                    yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"
                    break

        database.save_message(sid, "user", text_input)
        database.save_message(sid, "assistant", response_text)
        memory_manager.maybe_update_memory_async(sid)
        timings = {
            "llm": round(t_llm, 2),
            "tts": round(tts_time, 2),
            "ffmpeg": round(ffmpeg_time, 2),
            "rvc": round(rvc_time, 2),
            "total": round(time.perf_counter() - started, 2),
        }
        logger.info(
            "Timings streaming: llm=%.2fs, tts=%.2fs, ffmpeg=%.2fs, rvc=%.2fs, total=%.2fs",
            timings["llm"], timings["tts"], timings["ffmpeg"], timings["rvc"], timings["total"]
        )
        yield json.dumps({"type": "done", "timings": timings}, ensure_ascii=False) + "\n"
        stream_completed[0] = True

    response = Response(generate(), mimetype="application/x-ndjson")
    response.headers["X-Accel-Buffering"] = "no"
    response.headers["Cache-Control"] = "no-cache"
    def cleanup_interrupted_stream():
        if not stream_completed[0]:
            for path in published_audio:
                try:
                    os.remove(path)
                except OSError:
                    pass
    response.call_on_close(cleanup_interrupted_stream)
    return response


def _process_llm_and_tts(text_input, sid):
    """Lógica compartida entre /audio y /text: LLM → TTS → archivo de audio."""
    t_start = time.perf_counter()
    history = database.get_history(sid)
    memories = database.get_memories(sid)
    summary = database.get_summary(sid)["summary"]
    executors = _build_tool_executors(sid)
    req_id = uuid.uuid4().hex
    static_response = os.path.join(config.STATIC_DIR, f"{req_id}_response.wav")

    # 1. LLM — generic tool loop: keeps calling the API while there are tool_use blocks.
    t_llm_start = time.perf_counter()
    llm_instance = LLM(history, memories=memories, summary=summary)
    try:
        response_text = llm_instance.run_tool_loop(text_input, executors)

    except Exception:
        logger.exception("Error al procesar el LLM")
        response_text = "Se me trabó el cerebro, repite lo que dijiste."
    t_llm = time.perf_counter() - t_llm_start

    database.save_message(sid, "user", text_input)
    database.save_message(sid, "assistant", response_text)
    memory_manager.maybe_update_memory_async(sid)

    t_tts = 0.0
    t_ffmpeg = 0.0
    t_rvc = 0.0

    def _build_response():
        t_total = time.perf_counter() - t_start
        timings = {
            "llm": round(t_llm, 2),
            "tts": round(t_tts, 2),
            "ffmpeg": round(t_ffmpeg, 2),
            "rvc": round(t_rvc, 2),
            "total": round(t_total, 2),
        }
        logger.info(
            "Timings: llm=%.2fs, tts=%.2fs, ffmpeg=%.2fs, rvc=%.2fs, total=%.2fs",
            timings["llm"], timings["tts"], timings["ffmpeg"], timings["rvc"], timings["total"]
        )
        return jsonify({
            "result": "ok",
            "text": response_text,
            "user_text": text_input,
            "file": f"/static/{req_id}_response.wav",
            "timings": timings,
        })

    # Keep the non-streaming JSON endpoint compatible, but share its audio
    # pipeline with the NDJSON endpoint.
    streamed_audio_path = None
    try:
        audio_name, timings = _synthesize_phrase(response_text, req_id, 0)
        streamed_audio_path = os.path.join(config.STATIC_DIR, audio_name)
        t_tts, t_ffmpeg, t_rvc = timings["tts"], timings["ffmpeg"], timings["rvc"]
        os.replace(streamed_audio_path, static_response)
        return _build_response()
    except Exception as e:
        logger.exception("Error preparando audio")
        return jsonify({"error": str(e)}), 500
    finally:
        if streamed_audio_path and os.path.exists(streamed_audio_path):
            try:
                os.remove(streamed_audio_path)
            except OSError:
                pass


@app.route("/audio", methods=["POST"])
@require_api_key
@limiter.limit(config.RATE_LIMIT)
def audio():
    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify({"error": "No se recibió audio"}), 400

    # Límite de tamaño básico para evitar abusos / cargas gigantes.
    audio_file.seek(0, os.SEEK_END)
    size = audio_file.tell()
    audio_file.seek(0)
    if size > config.MAX_AUDIO_SIZE_BYTES:
        return jsonify({"error": "Audio demasiado grande"}), 413

    sid = get_sid()

    # Transcripción
    text_input = transcriber.transcribe(audio_file)
    if not text_input:
        return jsonify({"error": "No se pudo transcribir el audio"}), 400

    wake_word_mode = (request.args.get("wake_word") or request.form.get("wake_word")) == "1"
    conversation_active = (
        request.args.get("conversation_active") or request.form.get("conversation_active")
    ) == "1"
    if wake_word_mode and not conversation_active:
        matched, command_text = _extract_wake_word_command(text_input)
        if not matched:
            return jsonify({
                "result": "ignored",
                "reason": "no_wake_word",
                "user_text": text_input,
            }), 200
        if command_text:
            text_input = command_text

    if request.args.get("stream") == "1":
        return _stream_llm_and_tts(text_input, sid)
    return _process_llm_and_tts(text_input, sid)


@app.route("/text", methods=["POST"])
@require_api_key
@limiter.limit(config.RATE_LIMIT)
def text():
    data = request.get_json(silent=True) or {}
    text_input = data.get("text", "").strip()
    if not text_input:
        return jsonify({"error": "No se recibió texto"}), 400

    sid = get_sid()
    if request.args.get("stream") == "1":
        return _stream_llm_and_tts(text_input, sid)
    return _process_llm_and_tts(text_input, sid)


if __name__ == "__main__":
    config.validate()
    import threading
    import webview
    import time
    
    def start_flask():
        app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=False, use_reloader=False)

    # Start Flask server in a background thread
    threading.Thread(target=start_flask, daemon=True).start()
    
    host = "127.0.0.1" if config.FLASK_HOST == "0.0.0.0" else config.FLASK_HOST
    url = f"http://{host}:{config.FLASK_PORT}"
    
    # Resolve icon path (compatible with PyInstaller)
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    icon_path = os.path.join(base_path, "icon.ico")
    
    # Give the Flask server a moment to start
    time.sleep(1)
    
    # Create and start the desktop window
    webview.create_window("Aika", url, width=1024, height=768)
    webview.start(icon=icon_path)

