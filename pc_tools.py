"""Herramientas seguras de control del PC (Nivel 1):
volumen, música/media, abrir URLs, buscar archivos, portapapeles,
capturas de pantalla (con análisis opcional por visión) y escritura de texto.
"""
import base64
import ctypes
import io
import logging
import os
import subprocess
import sys
import time
import uuid
import webbrowser
from urllib.parse import urlparse

from anthropic import Anthropic

import config

logger = logging.getLogger("aika.pc_tools")

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# Códigos de teclas virtuales de Windows
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_RETURN = 0x0D

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
INPUT_KEYBOARD = 1

_SKIP_SEARCH_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "AppData", "$Recycle.Bin", "System Volume Information",
}


def _press_vk(vk_code):
    """Pulsa y suelta una tecla virtual en Windows usando user32.keybd_event."""
    if sys.platform != "win32":
        raise RuntimeError("Teclas multimedia solo soportadas nativamente en Windows")
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
    user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)


def control_volume(action, level=None):
    """Controla el volumen del sistema: 'up', 'down', 'mute' o 'set' (0..100)."""
    action = (action or "").strip().lower()
    if action not in ("up", "down", "mute", "set"):
        return {"success": False, "error": f"Acción de volumen inválida: {action}"}

    if sys.platform != "win32":
        return {"success": False, "error": "Control de volumen solo implementado para Windows"}

    try:
        if action == "mute":
            _press_vk(VK_VOLUME_MUTE)
            return {"success": True, "action": "mute", "message": "Silencio alternado"}

        if action == "up":
            steps = 5 if level is None else max(1, min(25, int(level) // 2))
            for _ in range(steps):
                _press_vk(VK_VOLUME_UP)
            return {"success": True, "action": "up", "message": "Subí el volumen"}

        if action == "down":
            steps = 5 if level is None else max(1, min(25, int(level) // 2))
            for _ in range(steps):
                _press_vk(VK_VOLUME_DOWN)
            return {"success": True, "action": "down", "message": "Bajé el volumen"}

        # action == "set"
        if level is None:
            return {"success": False, "error": "Debes indicar 'level' (0 a 100) para set"}
        target = max(0, min(100, int(level)))
        # Intentar con pycaw si está instalado; si no, reset a 0 + subir en pasos de 2%.
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            volume.SetMasterVolumeLevelScalar(target / 100.0, None)
            return {"success": True, "action": "set", "level": target, "message": f"Volumen en {target}%"}
        except ImportError:
            for _ in range(50):
                _press_vk(VK_VOLUME_DOWN)
            for _ in range(round(target / 2)):
                _press_vk(VK_VOLUME_UP)
            return {"success": True, "action": "set", "level": target, "message": f"Volumen ajustado cerca de {target}%"}
    except Exception as exc:
        logger.exception("Error controlando volumen")
        return {"success": False, "error": str(exc)}


def media_control(action):
    """Controla reproducción multimedia: 'play_pause', 'next', 'previous', 'stop'."""
    action_map = {
        "play_pause": VK_MEDIA_PLAY_PAUSE,
        "play": VK_MEDIA_PLAY_PAUSE,
        "pause": VK_MEDIA_PLAY_PAUSE,
        "next": VK_MEDIA_NEXT_TRACK,
        "previous": VK_MEDIA_PREV_TRACK,
        "prev": VK_MEDIA_PREV_TRACK,
        "stop": VK_MEDIA_STOP,
    }
    key = (action or "").strip().lower()
    vk = action_map.get(key)
    if not vk:
        return {"success": False, "error": f"Acción multimedia inválida: {action}"}
    if sys.platform != "win32":
        return {"success": False, "error": "Control multimedia solo implementado para Windows"}
    try:
        _press_vk(vk)
        return {"success": True, "action": key, "message": f"Ejecuté {key} en multimedia"}
    except Exception as exc:
        logger.exception("Error en media_control")
        return {"success": False, "error": str(exc)}


def open_url(url):
    """Abre una URL http/https en el navegador predeterminado."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"success": False, "error": "Solo se permiten URLs http:// o https:// válidas"}
    try:
        opened = webbrowser.open(raw)
        return {"success": bool(opened), "url": raw, "message": f"Abrí {raw}" if opened else "No se pudo abrir el navegador"}
    except Exception as exc:
        logger.exception("Error abriendo URL")
        return {"success": False, "error": str(exc)}


def _allowed_search_roots():
    home = os.path.realpath(os.path.expanduser("~"))
    return [home, os.path.realpath(config.DATA_DIR)]


def _is_within_roots(path, roots):
    real = os.path.realpath(path)
    for root in roots:
        try:
            if os.path.commonpath([real, root]) == root:
                return True
        except ValueError:
            continue
    return False


def search_files(query, directory=None, max_results=15):
    """Busca archivos por nombre dentro de carpetas seguras del usuario."""
    needle = (query or "").strip().lower()
    if not needle:
        return {"success": False, "error": "Debes indicar qué archivo buscar"}

    home = os.path.expanduser("~")
    roots = _allowed_search_roots()
    if directory:
        expanded = os.path.expanduser(directory)
        if not os.path.isabs(expanded):
            expanded = os.path.join(home, expanded)
        if not _is_within_roots(expanded, roots):
            return {"success": False, "error": "Solo puedo buscar dentro de tu carpeta de usuario"}
        search_dirs = [os.path.realpath(expanded)]
    else:
        candidates = [
            os.path.join(home, "Desktop"),
            os.path.join(home, "Documents"),
            os.path.join(home, "Downloads"),
            os.path.join(home, "OneDrive", "Desktop"),
            os.path.join(home, "OneDrive", "Documents"),
        ]
        search_dirs = []
        seen = set()
        for c in candidates:
            if os.path.isdir(c):
                rc = os.path.realpath(c)
                if rc not in seen:
                    seen.add(rc)
                    search_dirs.append(rc)
        if not search_dirs:
            search_dirs = [os.path.realpath(config.DATA_DIR)]

    limit = max(1, min(30, int(max_results or 15)))
    matches = []
    started = time.monotonic()

    for base in search_dirs:
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in _SKIP_SEARCH_DIRS and not d.startswith(".")]
            for name in files:
                if needle in name.lower():
                    matches.append(os.path.join(root, name))
                    if len(matches) >= limit:
                        return {"success": True, "matches": matches, "truncated": True}
            if time.monotonic() - started > 5.0:
                return {"success": True, "matches": matches, "truncated": True}

    return {"success": True, "matches": matches, "truncated": False}


def clipboard_get():
    """Lee el texto actual del portapapeles."""
    try:
        import pyperclip
        return {"success": True, "text": pyperclip.paste()}
    except ImportError:
        pass

    if sys.platform != "win32":
        return {"success": False, "error": "Instala pyperclip para leer el portapapeles en este sistema"}
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw"],
            capture_output=True, text=True, encoding="utf-8", timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            return {"success": True, "text": res.stdout.rstrip("\r\n")}
        return {"success": False, "error": res.stderr.strip() or "No se pudo leer el portapapeles"}
    except Exception as exc:
        logger.exception("Error leyendo portapapeles")
        return {"success": False, "error": str(exc)}


def clipboard_set(text):
    """Escribe texto en el portapapeles sin interpolación en shell."""
    content = "" if text is None else str(text)
    try:
        import pyperclip
        pyperclip.copy(content)
        return {"success": True, "length": len(content)}
    except ImportError:
        pass

    if sys.platform != "win32":
        return {"success": False, "error": "Instala pyperclip para escribir el portapapeles en este sistema"}
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
             "$text = [Console]::In.ReadToEnd(); Set-Clipboard -Value $text"],
            input=content, capture_output=True, text=True, encoding="utf-8", timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            return {"success": True, "length": len(content)}
        return {"success": False, "error": res.stderr.strip() or "No se pudo copiar al portapapeles"}
    except Exception as exc:
        logger.exception("Error escribiendo portapapeles")
        return {"success": False, "error": str(exc)}


def capture_screenshot_bytes(max_width=1280):
    """Captura la pantalla principal y devuelve (png_bytes, width, height, orig_w, orig_h)."""
    import mss
    from PIL import Image

    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    orig_w, orig_h = img.size
    if max_width and orig_w > max_width:
        ratio = max_width / orig_w
        new_size = (max_width, max(1, int(orig_h * ratio)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.size[0], img.size[1], orig_w, orig_h


def take_screenshot(analyze_question=None):
    """Toma una captura de pantalla y opcionalmente la describe con Claude Vision."""
    try:
        png_bytes, w, h, orig_w, orig_h = capture_screenshot_bytes(max_width=1280)
        os.makedirs(config.TEMP_DIR, exist_ok=True)
        filename = f"screenshot_{uuid.uuid4().hex[:8]}.png"
        out_path = os.path.join(config.TEMP_DIR, filename)
        with open(out_path, "wb") as f:
            f.write(png_bytes)

        result = {
            "success": True,
            "path": out_path,
            "resolution": f"{orig_w}x{orig_h}",
        }

        if analyze_question and config.ANTHROPIC_API_KEY:
            b64 = base64.standard_b64encode(png_bytes).decode("ascii")
            client = Anthropic(api_key=config.ANTHROPIC_API_KEY)
            resp = client.messages.create(
                model=config.LLM_MODEL,
                max_tokens=512,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64},
                        },
                        {"type": "text", "text": analyze_question},
                    ],
                }],
            )
            text_block = next((b for b in resp.content if getattr(b, "type", None) == "text"), None)
            if text_block:
                result["description"] = text_block.text

        return result
    except Exception as exc:
        logger.exception("Error tomando captura de pantalla")
        return {"success": False, "error": str(exc)}


# Estructuras Win32 para SendInput Unicode
class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUT_UNION)]


def _send_unicode_char(ch):
    code = ord(ch)
    extra = ctypes.c_ulong(0)
    down = _INPUT(
        type=INPUT_KEYBOARD,
        u=_INPUT_UNION(ki=_KEYBDINPUT(0, code, KEYEVENTF_UNICODE, 0, ctypes.pointer(extra))),
    )
    up = _INPUT(
        type=INPUT_KEYBOARD,
        u=_INPUT_UNION(ki=_KEYBDINPUT(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, ctypes.pointer(extra))),
    )
    arr = (_INPUT * 2)(down, up)
    ctypes.windll.user32.SendInput(2, arr, ctypes.sizeof(_INPUT))


def type_text(text, press_enter=False):
    """Escribe texto en la ventana activa usando SendInput Unicode (soporta tildes/ñ)."""
    content = "" if text is None else str(text)
    if not content:
        return {"success": False, "error": "No hay texto para escribir"}

    if sys.platform == "win32":
        try:
            for ch in content:
                if ch == "\n":
                    _press_vk(VK_RETURN)
                else:
                    _send_unicode_char(ch)
                time.sleep(0.005)
            if press_enter:
                _press_vk(VK_RETURN)
            return {"success": True, "length": len(content), "pressed_enter": bool(press_enter)}
        except Exception as exc:
            logger.exception("Error escribiendo texto")
            return {"success": False, "error": str(exc)}

    try:
        import pyautogui
        pyautogui.write(content, interval=0.01)
        if press_enter:
            pyautogui.press("enter")
        return {"success": True, "length": len(content), "pressed_enter": bool(press_enter)}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
