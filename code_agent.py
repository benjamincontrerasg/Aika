"""Delegación de tareas de programación a Claude Code en modo headless (Nivel 3)."""
import json
import logging
import os
import shutil
import subprocess
import sys

import config

logger = logging.getLogger("aika.code_agent")

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _resolve_project_dir(project_dir):
    target = os.path.expanduser((project_dir or "").strip() or config.CODE_AGENT_DEFAULT_DIR)
    real_target = os.path.realpath(target)
    if not os.path.isdir(real_target):
        return None, f"La carpeta del proyecto no existe: {real_target}"

    allowed_raw = (config.CODE_AGENT_ALLOWED_ROOTS or "").strip()
    if allowed_raw:
        roots = [
            os.path.realpath(os.path.expanduser(r.strip()))
            for r in allowed_raw.split(os.pathsep)
            if r.strip()
        ]
        allowed = False
        for root in roots:
            try:
                if os.path.commonpath([real_target, root]) == root:
                    allowed = True
                    break
            except ValueError:
                continue
        if not allowed:
            return None, "Carpeta fuera de CODE_AGENT_ALLOWED_ROOTS"

    return real_target, None


def run_coding_task(task, project_dir=None, session_id=None):
    """Ejecuta `claude -p` sobre project_dir y devuelve un resumen estructurado."""
    if not config.ENABLE_CODE_AGENT:
        return {"success": False, "error": "El agente de programación está deshabilitado en config"}

    prompt = (task or "").strip()
    if not prompt:
        return {"success": False, "error": "Debes indicar qué tarea de programación realizar"}

    claude_bin = shutil.which("claude")
    if not claude_bin:
        return {
            "success": False,
            "error": "No se encontró el CLI 'claude' en el PATH. Instala Claude Code primero.",
        }

    resolved_dir, err = _resolve_project_dir(project_dir)
    if err:
        return {"success": False, "error": err}

    cmd = [
        claude_bin,
        "-p", prompt,
        "--output-format", "json",
        "--permission-mode", config.CODE_AGENT_PERMISSION_MODE,
        "--max-budget-usd", str(config.CODE_AGENT_MAX_BUDGET_USD),
    ]
    if session_id:
        cmd.extend(["--resume", str(session_id).strip()])

    try:
        proc = subprocess.run(
            cmd,
            cwd=resolved_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=config.CODE_AGENT_TIMEOUT,
            creationflags=CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": f"Claude Code excedió el timeout de {config.CODE_AGENT_TIMEOUT}s",
            "project_dir": resolved_dir,
        }
    except OSError as exc:
        logger.exception("No se pudo lanzar Claude Code")
        return {"success": False, "error": str(exc)}

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    try:
        data = json.loads(stdout)
        is_error = bool(data.get("is_error")) or proc.returncode != 0
        return {
            "success": not is_error,
            "summary": data.get("result") or stdout[:2000],
            "session_id": data.get("session_id"),
            "cost_usd": data.get("total_cost_usd"),
            "duration_ms": data.get("duration_ms"),
            "project_dir": resolved_dir,
            **({"error": stderr or data.get("result")} if is_error else {}),
        }
    except ValueError:
        if proc.returncode != 0:
            return {
                "success": False,
                "error": (stderr or stdout or f"Código de salida {proc.returncode}")[:2000],
                "project_dir": resolved_dir,
            }
        return {
            "success": True,
            "summary": stdout[:3000],
            "project_dir": resolved_dir,
        }
