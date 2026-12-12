"""
Configuración centralizada del proyecto.
Todo lo que antes estaba hardcodeado (rutas de RVC, modelo, device, etc.)
ahora se lee de variables de entorno, con valores por defecto razonables.
"""
import os
import sys
from dotenv import load_dotenv

if getattr(sys, 'frozen', False):
    # PyInstaller execution
    BASE_DIR = sys._MEIPASS
    DATA_DIR = os.path.dirname(sys.executable)
else:
    # Normal execution
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = BASE_DIR

env_path = os.path.join(DATA_DIR, ".env")
env_example_path = os.path.join(BASE_DIR, ".env.example")

if not os.path.exists(env_path) and os.path.exists(env_example_path):
    import shutil
    shutil.copy2(env_example_path, env_path)
    if getattr(sys, 'frozen', False):
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("Configuración", f"Se ha creado el archivo .env en:\n{DATA_DIR}\n\nPor favor, complétalo con tus API keys y vuelve a abrir el programa.")
        sys.exit(0)

load_dotenv(env_path)


def _bool_env(name, default=False):
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- Claves de API ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_multilingual_v2")

# --- TTS Provider ---
# "elevenlabs" (default, requiere API key) | "kokoro" (local, sin internet)
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "elevenlabs")
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "")        # vacío = auto (ef_dora para español)
KOKORO_LANG = os.getenv("KOKORO_LANG", "e")          # "e" = español
KOKORO_SPEED = float(os.getenv("KOKORO_SPEED", "1.0"))

# --- Seguridad ---
# Si API_KEY está vacío, la auth se desactiva (uso local sin fricción).
API_KEY = os.getenv("API_KEY", "")
# Rate limit para /audio y /text (formato flask-limiter).
RATE_LIMIT = os.getenv("RATE_LIMIT", "10/minute")

# --- RVC (conversión de voz) ---
# Si USE_RVC=false, el asistente responde directo con la voz de ElevenLabs
# y se salta todo el paso de RVC (útil si no tienes RVC instalado, o en
# sistemas que no sean Windows).
USE_RVC = _bool_env("USE_RVC", default=False)
RVC_PATH = os.getenv("RVC_PATH", r"C:\RVC\Retrieval-based-Voice-Conversion-WebUI")
RVC_PYTHON = os.getenv("RVC_PYTHON", os.path.join(RVC_PATH, "rvcenv", "Scripts", "python.exe"))
RVC_INFER_CLI = os.getenv("RVC_INFER_CLI", os.path.join(RVC_PATH, "tools", "infer_cli.py"))
RVC_MODEL_FILENAME = os.getenv("RVC_MODEL_FILENAME", "icata-bot_450e_14850s.pth")
RVC_INDEX_PATH = os.getenv(
    "RVC_INDEX_PATH",
    os.path.join(RVC_PATH, "assets", "weights", "icata-bot_450e_14850s.index"),
)
RVC_F0_METHOD = os.getenv("RVC_F0_METHOD", "rmvpe")
RVC_F0_UP_KEY = os.getenv("RVC_F0_UP_KEY", "0")
RVC_DEVICE = os.getenv("RVC_DEVICE", "cpu")  # "cpu" o "cuda:0"

# --- Flask ---
FLASK_DEBUG = _bool_env("FLASK_DEBUG", default=False)
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))

# --- Carpetas de trabajo ---
# BASE_DIR was defined at the top
TEMP_DIR = os.path.join(DATA_DIR, "temp")
STATIC_DIR = os.path.join(BASE_DIR, "static")

MAX_AUDIO_SIZE_BYTES = int(os.getenv("MAX_AUDIO_SIZE_BYTES", str(15 * 1024 * 1024)))  # 15 MB
HISTORY_MAX_MESSAGES = int(os.getenv("HISTORY_MAX_MESSAGES", "10"))
SUMMARY_BATCH_SIZE = int(os.getenv("SUMMARY_BATCH_SIZE", "6"))
LLM_SUMMARY_MODEL = os.getenv("LLM_SUMMARY_MODEL") or LLM_MODEL

# --- Palabra de activación (manos libres) ---
WAKE_WORD = (os.getenv("WAKE_WORD") or "aika").strip().lower()
CONVERSATION_WINDOW_SECONDS = int(os.getenv("CONVERSATION_WINDOW_SECONDS", "20"))

# --- Control del PC y herramientas ---
ENABLE_PC_TOOLS = _bool_env("ENABLE_PC_TOOLS", default=True)
ENABLE_BROWSER_TOOL = _bool_env("ENABLE_BROWSER_TOOL", default=True)
BROWSER_HEADLESS = _bool_env("BROWSER_HEADLESS", default=False)
ENABLE_CODE_AGENT = _bool_env("ENABLE_CODE_AGENT", default=True)
CODE_AGENT_DEFAULT_DIR = os.getenv("CODE_AGENT_DEFAULT_DIR") or DATA_DIR
CODE_AGENT_ALLOWED_ROOTS = os.getenv("CODE_AGENT_ALLOWED_ROOTS", "")
CODE_AGENT_TIMEOUT = int(os.getenv("CODE_AGENT_TIMEOUT", "300"))
CODE_AGENT_MAX_BUDGET_USD = float(os.getenv("CODE_AGENT_MAX_BUDGET_USD", "2.0"))
CODE_AGENT_PERMISSION_MODE = os.getenv("CODE_AGENT_PERMISSION_MODE") or "acceptEdits"
ENABLE_COMPUTER_USE = _bool_env("ENABLE_COMPUTER_USE", default=True)
COMPUTER_USE_MODEL = os.getenv("COMPUTER_USE_MODEL") or LLM_MODEL
COMPUTER_USE_MAX_STEPS = int(os.getenv("COMPUTER_USE_MAX_STEPS", "12"))

# Antigüedad máxima (en segundos) de los WAV en static/ antes de ser limpiados.
AUDIO_CLEANUP_MAX_AGE = int(os.getenv("AUDIO_CLEANUP_MAX_AGE", str(60 * 60)))  # 1 hora


def validate():
    """Revisa que las claves mínimas necesarias existan y avisa claro si falta algo."""
    missing = []
    if not ANTHROPIC_API_KEY:
        missing.append("ANTHROPIC_API_KEY")
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if TTS_PROVIDER == "elevenlabs" and not ELEVENLABS_API_KEY:
        missing.append("ELEVENLABS_API_KEY")
    if missing:
        msg = "Faltan variables de entorno requeridas en tu .env:\n" + ", ".join(missing) + "\n\nPor favor, complétalo y vuelve a abrir el programa."
        if getattr(sys, 'frozen', False):
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Error de Configuración", msg)
            sys.exit(1)
        else:
            raise RuntimeError(msg)
    if USE_RVC and not os.path.exists(RVC_PATH):
        print(
            f"[config] AVISO: USE_RVC=true pero no se encontró RVC_PATH ({RVC_PATH}). "
            "El pipeline fallará al intentar convertir la voz."
        )
