import logging
import shutil
import subprocess
import sys

logger = logging.getLogger("aika.pc_command")


class PcCommand:
    def __init__(self):
        self.apps = {
            "terraria": "steam://rungameid/105600",
            "tmodloader": "steam://rungameid/1281930",
            "roblox": "roblox-player:",
            "vscode": "code",
            "steam": r"C:\Program Files (x86)\Steam\steam.exe",
            "brave": r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        }

    def _command_for(self, app_name, target):
        if sys.platform == "win32":
            return ["cmd", "/c", "start", "", target]

        if sys.platform == "darwin":
            if app_name in ("terraria", "tmodloader", "roblox"):
                return ["open", target]
            app_titles = {
                "brave": "Brave Browser",
                "steam": "Steam",
                "vscode": "Visual Studio Code",
            }
            return ["open", "-a", app_titles[app_name]]

        if sys.platform.startswith("linux"):
            if app_name in ("terraria", "tmodloader"):
                return ["steam", target]
            if app_name == "roblox":
                return ["xdg-open", target]
            commands = {
                "brave": ("brave-browser", "brave"),
                "steam": ("steam",),
                "vscode": ("code",),
            }
            for executable in commands[app_name]:
                if shutil.which(executable):
                    return [executable]
            raise FileNotFoundError(f"No se encontró el lanzador de {app_name}")

        raise OSError(f"Sistema operativo no compatible: {sys.platform}")

    def open_app(self, app_name):
        if not app_name:
            return False
        app_name = app_name.lower()
        target = self.apps.get(app_name)
        if not target:
            logger.warning("Intento de abrir app no permitida: %s", app_name)
            return False

        try:
            subprocess.Popen(self._command_for(app_name, target), shell=False)
            return True
        except (OSError, KeyError):
            logger.exception("No se pudo abrir la app %s", app_name)
            return False
