import logging
import subprocess

logger = logging.getLogger("icata-bot.pc_command")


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

    def open_app(self, app_name):
        if not app_name:
            return False
        app_name = app_name.lower()
        target = self.apps.get(app_name)
        if not target:
            logger.warning("Intento de abrir app no permitida: %s", app_name)
            return False

        try:
            # subprocess con lista de argumentos en vez de os.system(f"start ...")
            # evita problemas de shell-injection si algún día 'target' viene
            # de una fuente menos controlada que este diccionario fijo.
            subprocess.Popen(["cmd", "/c", "start", "", target], shell=False)
            return True
        except OSError:
            logger.exception("No se pudo abrir la app %s", app_name)
            return False
