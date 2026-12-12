"""Ciclo de Computer Use de Anthropic en Windows (Nivel 4).

Soporta tanto el formato GA actual (`computer_toolset_20260801` para modelos
Claude 5.x, con acciones individuales y ejecución por lotes) como el formato
beta clásico (`computer_20251124` / `computer_20250124` para Claude 3.x / 4.x).
"""
import base64
import ctypes
import logging
import sys
import time

from anthropic import Anthropic

import config
import pc_tools

logger = logging.getLogger("aika.computer_use")

TARGET_VIEWPORT_WIDTH = 1280

# Constantes Win32 para fallback de mouse sin pyautogui
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800

_VK_MAP = {
    "return": 0x0D, "enter": 0x0D,
    "tab": 0x09,
    "escape": 0x1B, "esc": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E, "del": 0x2E,
    "space": 0x20,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23,
    "page_up": 0x21, "pageup": 0x21,
    "page_down": 0x22, "pagedown": 0x22,
    "ctrl": 0x11, "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "super": 0x5B, "win": 0x5B, "command": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}


def select_computer_tool_spec(model_name, scaled_w, scaled_h):
    """Elige la definición de tool y headers según la familia de modelo."""
    name = (model_name or "").lower()
    if any(tag in name for tag in ("5-5", "5.5", "5-2", "5.2", "claude-5")):
        return (
            [{"type": "computer_toolset_20260801"}],
            None,
            "toolset_20260801",
        )
    if any(tag in name for tag in ("4-5", "4.5", "4-6", "4.6", "4-7", "4.7", "opus-4", "sonnet-4")):
        return (
            [{
                "type": "computer_20251124",
                "name": "computer",
                "display_width_px": scaled_w,
                "display_height_px": scaled_h,
            }],
            {"anthropic-beta": "computer-use-2025-11-24"},
            "computer_20251124",
        )
    return (
        [{
            "type": "computer_20250124",
            "name": "computer",
            "display_width_px": scaled_w,
            "display_height_px": scaled_h,
        }],
        {"anthropic-beta": "computer-use-2025-01-24"},
        "computer_20250124",
    )


def _scale_coord(coord, scaled_size, real_size):
    x = int(round(coord[0] * (real_size[0] / scaled_size[0])))
    y = int(round(coord[1] * (real_size[1] / scaled_size[1])))
    return max(0, min(real_size[0] - 1, x)), max(0, min(real_size[1] - 1, y))


def _exec_key_combo(combo):
    parts = [p.strip().lower() for p in str(combo).replace("-", "+").split("+") if p.strip()]
    if not parts:
        return
    try:
        import pyautogui
        if len(parts) == 1:
            pyautogui.press(parts[0])
        else:
            pyautogui.hotkey(*parts)
        return
    except ImportError:
        pass

    if sys.platform != "win32":
        raise RuntimeError("Instala pyautogui para ejecutar teclas fuera de Windows")
    user32 = ctypes.windll.user32
    vks = []
    for p in parts:
        vk = _VK_MAP.get(p)
        if vk is None and len(p) == 1:
            vk = ord(p.upper())
        if vk is not None:
            vks.append(vk)
    for vk in vks:
        user32.keybd_event(vk, 0, 0, 0)
    for vk in reversed(vks):
        user32.keybd_event(vk, 0, 0x0002, 0)


def _exec_mouse_action(action_name, coord, scaled_size, real_size, params):
    """Ejecuta una acción de mouse o teclado en el escritorio local."""
    try:
        import pyautogui
        pyautogui.FAILSAFE = False
    except ImportError:
        pyautogui = None

    def move_to(c):
        rx, ry = _scale_coord(c, scaled_size, real_size)
        if pyautogui:
            pyautogui.moveTo(rx, ry)
        elif sys.platform == "win32":
            ctypes.windll.user32.SetCursorPos(rx, ry)
        else:
            raise RuntimeError("Instala pyautogui para controlar el mouse")
        return rx, ry

    if action_name in ("screenshot",):
        return None  # Solo captura

    if action_name == "mouse_move":
        move_to(coord)
        return "moved"

    if action_name in ("left_click", "right_click", "middle_click", "double_click", "triple_click"):
        if coord:
            rx, ry = move_to(coord)
        if pyautogui:
            clicks = {"double_click": 2, "triple_click": 3}.get(action_name, 1)
            button = {"right_click": "right", "middle_click": "middle"}.get(action_name, "left")
            pyautogui.click(button=button, clicks=clicks)
        elif sys.platform == "win32":
            u32 = ctypes.windll.user32
            if action_name == "right_click":
                u32.mouse_event(MOUSEEVENTF_RIGHTDOWN | MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
            elif action_name == "middle_click":
                u32.mouse_event(MOUSEEVENTF_MIDDLEDOWN | MOUSEEVENTF_MIDDLEUP, 0, 0, 0, 0)
            else:
                repeats = {"double_click": 2, "triple_click": 3}.get(action_name, 1)
                for _ in range(repeats):
                    u32.mouse_event(MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                    time.sleep(0.05)
        return action_name

    if action_name == "left_click_drag":
        start = params.get("start_coordinate") or coord
        end = params.get("coordinate") or params.get("end_coordinate")
        if start and end:
            move_to(start)
            ex, ey = _scale_coord(end, scaled_size, real_size)
            if pyautogui:
                pyautogui.dragTo(ex, ey, duration=0.25, button="left")
            elif sys.platform == "win32":
                u32 = ctypes.windll.user32
                u32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                time.sleep(0.05)
                u32.SetCursorPos(ex, ey)
                time.sleep(0.05)
                u32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        return "dragged"

    if action_name == "scroll":
        if coord:
            move_to(coord)
        direction = (params.get("scroll_direction") or params.get("direction") or "down").lower()
        amount = int(params.get("scroll_amount") or params.get("amount") or 3)
        delta = amount * 120 * (1 if direction == "up" else -1)
        if pyautogui:
            pyautogui.scroll(amount if direction == "up" else -amount)
        elif sys.platform == "win32":
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
        return f"scrolled {direction}"

    if action_name == "type":
        pc_tools.type_text(params.get("text", ""), press_enter=False)
        return "typed"

    if action_name == "key":
        _exec_key_combo(params.get("text") or params.get("key") or "")
        return "key"

    if action_name == "wait":
        dur = min(5.0, max(0.1, float(params.get("duration") or 1.0)))
        time.sleep(dur)
        return f"waited {dur}s"

    return f"unsupported:{action_name}"


def run_computer_use(task, max_steps=None, client=None):
    """Ejecuta un ciclo acotado de Computer Use sobre el escritorio de Windows."""
    if not config.ENABLE_COMPUTER_USE:
        return {"success": False, "error": "Computer Use está deshabilitado en config"}
    goal = (task or "").strip()
    if not goal:
        return {"success": False, "error": "Debes indicar qué tarea hacer en pantalla"}

    steps_limit = max(1, min(25, int(max_steps or config.COMPUTER_USE_MAX_STEPS)))
    anthropic_client = client or Anthropic(api_key=config.ANTHROPIC_API_KEY)
    model_name = config.COMPUTER_USE_MODEL

    png_bytes, sw, sh, rw, rh = pc_tools.capture_screenshot_bytes(max_width=TARGET_VIEWPORT_WIDTH)
    tools, extra_headers, mode = select_computer_tool_spec(model_name, sw, sh)

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(png_bytes).decode("ascii"),
                },
            },
            {
                "type": "text",
                "text": (
                    f"Resolución de esta captura: {sw}x{sh}. "
                    f"Ejecuta esta tarea en el PC de Windows paso a paso y detente apenas la completes:\n{goal}"
                ),
            },
        ],
    }]

    last_text = ""
    for step in range(steps_limit):
        kwargs = {
            "model": model_name,
            "max_tokens": 1024,
            "tools": tools,
            "messages": messages,
        }
        if extra_headers:
            kwargs["extra_headers"] = extra_headers

        response = anthropic_client.messages.create(**kwargs)
        tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
        text_blocks = [b.text for b in response.content if getattr(b, "type", None) == "text" and b.text]
        if text_blocks:
            last_text = "\n".join(text_blocks)

        if not tool_uses:
            return {
                "success": True,
                "mode": mode,
                "steps": step + 1,
                "summary": last_text or "Tarea completada",
            }

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for tu in tool_uses:
            params = tu.input or {}
            action_name = params.get("action") if tu.name == "computer" else tu.name
            coord = params.get("coordinate")
            try:
                _exec_mouse_action(action_name, coord, (sw, sh), (rw, rh), params)
                time.sleep(0.25)
                shot_bytes, sw, sh, rw, rh = pc_tools.capture_screenshot_bytes(
                    max_width=TARGET_VIEWPORT_WIDTH
                )
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": [{
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(shot_bytes).decode("ascii"),
                        },
                    }],
                })
            except Exception as exc:
                logger.exception("Error ejecutando acción computer_use %s", action_name)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "is_error": True,
                    "content": str(exc),
                })

        messages.append({"role": "user", "content": tool_results})

    return {
        "success": False,
        "mode": mode,
        "steps": steps_limit,
        "error": f"Se alcanzó el límite de {steps_limit} pasos",
        "summary": last_text,
    }
