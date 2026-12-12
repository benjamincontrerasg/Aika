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
from llm import LLM
from pc_command import PcCommand
from transcriber import Transcriber
from tts import TTS
from weather import Weather
import database
from rvc_client import rvc_client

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
# NOTE: If FLASK_SECRET_KEY is not set in .env, a random key is generated on
# every restart, which invalidates all existing browser sessions. This is fine
# for local desktop use but should be set to a fixed value in production.
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(24).hex())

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
    return render_template("recorder.html", api_key=config.API_KEY)


@app.route("/history", methods=["GET"])
def history_route():
    sid = get_sid()
    offset = request.args.get("offset", 0, type=int)
    limit = request.args.get("limit", 50, type=int)
    history = database.get_full_history_for_ui(sid, offset=offset, limit=limit)
    total = database.get_message_count(sid)
    return jsonify({"messages": history, "total": total, "offset": offset, "limit": limit})


# --- Tool executors registry ---
# Maps tool names to callables that receive args and return a result dict.
# Adding a new tool only requires a new entry here + in llm.get_tools().
TOOL_EXECUTORS = {
    "get_weather": lambda args: weather.get(args.get("ubicacion")),
    "open_desktop_app": lambda args: _execute_open_app(args),
}


def _execute_open_app(args):
    app_name = args.get("app_name")
    opened = pc.open_app(app_name)
    return {
        "success": opened,
        "app_name": app_name,
        "message": f"Se abrió {app_name}" if opened else f"No se pudo abrir {app_name}",
    }


def _wait_for_file(filepath, min_size=100, timeout=0.2, interval=0.01):
    """Comprueba existencia y tamaño del archivo con polling rápido en vez de sleep fijo."""
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        if os.path.exists(filepath) and os.path.getsize(filepath) >= min_size:
            return True
        time.sleep(interval)
    return os.path.exists(filepath) and os.path.getsize(filepath) >= min_size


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


def _stream_llm_and_tts(text_input, sid):
    """Entrega texto y WAV por frases mientras se sintetizan los fragmentos."""
    @stream_with_context
    def generate():
        started = time.perf_counter()
        history = database.get_history(sid)
        t_llm_start = time.perf_counter()
        try:
            response_text = LLM(history).run_tool_loop(text_input, TOOL_EXECUTORS)
        except Exception:
            logger.exception("Error al procesar el LLM en modo streaming")
            response_text = "Se me trabó el cerebro, repite lo que dijiste."
        t_llm = time.perf_counter() - t_llm_start

        database.save_message(sid, "user", text_input)
        database.save_message(sid, "assistant", response_text)
        yield json.dumps({
            "type": "message", "text": response_text, "user_text": text_input
        }, ensure_ascii=False) + "\n"

        t_tts = 0.0
        t_ffmpeg = 0.0
        t_rvc = 0.0
        req_id = uuid.uuid4().hex
        generated_audio = []
        stream_completed = False
        try:
            for index, phrase in enumerate(_split_text_for_tts(response_text)):
                tts_path = os.path.join(config.TEMP_DIR, f"{req_id}_{index}_tts.mp3")
                converted_path = os.path.join(config.TEMP_DIR, f"{req_id}_{index}_rvc.wav")
                audio_name = f"{req_id}_response_{index:03d}.wav"
                audio_path = os.path.join(config.STATIC_DIR, audio_name)
                try:
                    tts_started = time.perf_counter()
                    if not tts.process(phrase, tts_path):
                        yield json.dumps({"type": "error", "error": "Falló la generación de voz"}, ensure_ascii=False) + "\n"
                        break
                    t_tts += time.perf_counter() - tts_started

                    ffmpeg_started = time.perf_counter()
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", tts_path,
                         *(["-ar", "16000", "-ac", "1"] if config.USE_RVC else []), audio_path],
                        check=True, capture_output=True, creationflags=CREATE_NO_WINDOW
                    )
                    t_ffmpeg += time.perf_counter() - ffmpeg_started
                    if config.USE_RVC:
                        rvc_started = time.perf_counter()
                        if not rvc_client.convert(audio_path, converted_path):
                            yield json.dumps({"type": "error", "error": "RVC no pudo procesar el audio"}, ensure_ascii=False) + "\n"
                            break
                        t_rvc += time.perf_counter() - rvc_started
                        os.replace(converted_path, audio_path)
                    generated_audio.append(audio_path)
                    yield json.dumps({"type": "audio", "file": f"/static/{audio_name}"}, ensure_ascii=False) + "\n"
                except subprocess.CalledProcessError:
                    logger.exception("ffmpeg falló al convertir una frase")
                    yield json.dumps({"type": "error", "error": "ffmpeg falló al procesar el audio"}, ensure_ascii=False) + "\n"
                    break
                except Exception:
                    logger.exception("Error generando una frase de voz")
                    yield json.dumps({"type": "error", "error": "No se pudo preparar el audio"}, ensure_ascii=False) + "\n"
                    break
                finally:
                    for path in (tts_path, converted_path):
                        if os.path.exists(path):
                            try:
                                os.remove(path)
                            except OSError:
                                pass

            timings = {
                "llm": round(t_llm, 2),
                "tts": round(t_tts, 2),
                "ffmpeg": round(t_ffmpeg, 2),
                "rvc": round(t_rvc, 2),
                "total": round(time.perf_counter() - started, 2),
            }
            logger.info(
                "Timings streaming: llm=%.2fs, tts=%.2fs, ffmpeg=%.2fs, rvc=%.2fs, total=%.2fs",
                timings["llm"], timings["tts"], timings["ffmpeg"], timings["rvc"], timings["total"]
            )
            yield json.dumps({"type": "done", "timings": timings}, ensure_ascii=False) + "\n"
            stream_completed = True
        finally:
            if not stream_completed:
                for path in generated_audio:
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    response = Response(generate(), mimetype="application/x-ndjson")
    response.headers["X-Accel-Buffering"] = "no"
    response.headers["Cache-Control"] = "no-cache"
    return response


def _process_llm_and_tts(text_input, sid):
    """Lógica compartida entre /audio y /text: LLM → TTS → archivo de audio."""
    t_start = time.perf_counter()
    history = database.get_history(sid)
    req_id = uuid.uuid4().hex
    input_wav = os.path.join(config.TEMP_DIR, f"{req_id}_input.wav")
    output_wav = os.path.join(config.TEMP_DIR, f"{req_id}_rvc_output.wav")
    tts_mp3 = os.path.join(config.TEMP_DIR, f"{req_id}_tts.mp3")
    static_response = os.path.join(config.STATIC_DIR, f"{req_id}_response.wav")

    # 1. LLM — generic tool loop: keeps calling the API while there are tool_use blocks.
    t_llm_start = time.perf_counter()
    llm_instance = LLM(history)
    try:
        response_text = llm_instance.run_tool_loop(text_input, TOOL_EXECUTORS)

    except Exception:
        logger.exception("Error al procesar el LLM")
        response_text = "Se me trabó el cerebro, repite lo que dijiste."
    t_llm = time.perf_counter() - t_llm_start

    database.save_message(sid, "user", text_input)
    database.save_message(sid, "assistant", response_text)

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

    # 2. Texto a voz (ElevenLabs)
    try:
        t_tts_start = time.perf_counter()
        if not tts.process(response_text, tts_mp3):
            return jsonify({"error": "Falló la generación de voz (ElevenLabs)"}), 500

        if not _wait_for_file(tts_mp3, min_size=100, timeout=0.2):
            return jsonify({"error": "Audio base no generado"}), 500
        t_tts = time.perf_counter() - t_tts_start

        if not config.USE_RVC:
            t_ffmpeg_start = time.perf_counter()
            subprocess.run(
                ["ffmpeg", "-y", "-i", tts_mp3, static_response],
                check=True, capture_output=True, creationflags=CREATE_NO_WINDOW
            )
            t_ffmpeg = time.perf_counter() - t_ffmpeg_start
            return _build_response()

        # ffmpeg: convertir a WAV 16kHz mono para RVC
        t_ffmpeg_start = time.perf_counter()
        subprocess.run(
            ["ffmpeg", "-y", "-i", tts_mp3, "-ar", "16000", "-ac", "1", input_wav],
            check=True, capture_output=True, creationflags=CREATE_NO_WINDOW
        )
        t_ffmpeg = time.perf_counter() - t_ffmpeg_start

        # RVC (Worker persistente con fallback automático a infer_cli.py)
        t_rvc_start = time.perf_counter()
        rvc_ok = rvc_client.convert(input_wav, output_wav)
        t_rvc = time.perf_counter() - t_rvc_start

        if rvc_ok and os.path.exists(output_wav):
            os.replace(output_wav, static_response)
            return _build_response()

        logger.error("RVC no pudo procesar el audio (falló worker y fallback)")
        return jsonify({"error": "RVC no pudo procesar el audio"}), 500

    except subprocess.CalledProcessError as e:
        logger.exception("Error ejecutando ffmpeg")
        return jsonify({"error": f"ffmpeg falló: {e}"}), 500
    except Exception as e:
        logger.exception("Error crítico en el pipeline de audio")
        return jsonify({"error": str(e)}), 500
    finally:
        for f in (input_wav, output_wav, tts_mp3):
            if os.path.exists(f):
                try:
                    os.remove(f)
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

