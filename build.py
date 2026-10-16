import os
import subprocess
import sys


def main():
    # Install pyinstaller if not present
    try:
        import PyInstaller
    except ImportError:
        print("Instalando PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    # Path to the current directory
    base_dir = os.path.dirname(os.path.abspath(__file__))

    print("Compilando Aika...")

    args = [
        sys.executable, "-m", "PyInstaller",
        "--name", "Aika",
        "--onedir",
        "--noconfirm",
        "--clean",
        # ===== CLAVE: sin consola, se abre como app de escritorio =====
        "--noconsole",
        "--windowed",
        # ==============================================================
        "--icon", os.path.join(base_dir, "icon.ico"),
        # --- Data files ---
        "--add-data", f"{os.path.join(base_dir, 'static')};static",
        "--add-data", f"{os.path.join(base_dir, 'templates')};templates",
        "--add-data", f"{os.path.join(base_dir, '.env.example')};.",
        "--add-data", f"{os.path.join(base_dir, 'icon.ico')};.",
        # --- Hidden imports: Flask & extensions ---
        "--hidden-import", "flask_limiter",
        "--hidden-import", "flask_limiter.util",
        # --- Hidden imports: pywebview y su backend Windows ---
        "--hidden-import", "webview",
        "--hidden-import", "webview.platforms.edgechromium",
        "--hidden-import", "clr_loader",
        "--hidden-import", "pythonnet",
        # --- Hidden imports: APIs ---
        "--hidden-import", "anthropic",
        "--hidden-import", "openai",
        "--hidden-import", "requests",
        "--hidden-import", "dotenv",
        # --- Hidden imports: otros ---
        "--hidden-import", "sqlite3",
        # --- Entry point ---
        os.path.join(base_dir, "app.py"),
    ]

    subprocess.check_call(args, cwd=base_dir)

    print("\n\n=== COMPILACIÓN COMPLETADA ===")
    print(f"El ejecutable está en: {os.path.join(base_dir, 'dist', 'Aika', 'Aika.exe')}")
    print("RECUERDA: copia tu .env al lado del Aika.exe si no está ahí.")


if __name__ == "__main__":
    main()
