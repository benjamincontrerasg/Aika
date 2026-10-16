"""Gestor del proceso worker persistente de RVC.

Mantiene un subproceso continuo en el venv de RVC con los modelos cargados.
Atiende inferencias con latencia sub-segundo, con auto-reinicio si muere
y fallback a infer_cli.py si falla.
"""
import atexit
import json
import logging
import os
import queue
import subprocess
import sys
import threading

import config

logger = logging.getLogger("icata-bot.rvc")

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class RVCWorkerError(Exception):
    """Excepción cuando el worker persistente de RVC falla."""
    pass


class RVCClient:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.ready_event = threading.Event()
        self._stdout_queue = queue.Queue()
        self._reader_thread = None
        self._stderr_thread = None
        self.worker_script = os.path.join(config.BASE_DIR, "rvc_worker.py")
        atexit.register(self.stop)

    def is_alive(self):
        return self.process is not None and self.process.poll() is None

    def start(self, timeout=45):
        """Inicia el subproceso worker si no está corriendo y espera a que esté READY."""
        with self.lock:
            if self.is_alive() and self.ready_event.is_set():
                return True

            self._stop_unlocked()

            if not config.USE_RVC:
                return False

            if not os.path.exists(config.RVC_PYTHON):
                logger.warning("RVC_PYTHON no existe en %s", config.RVC_PYTHON)
                return False

            if not os.path.exists(self.worker_script):
                logger.warning("Worker script no existe en %s", self.worker_script)
                return False

            cmd = [
                config.RVC_PYTHON,
                self.worker_script,
                "--model_name", config.RVC_MODEL_FILENAME,
                "--device", config.RVC_DEVICE,
            ]

            try:
                logger.info("Iniciando worker persistente de RVC: %s", " ".join(cmd))
                self.process = subprocess.Popen(
                    cmd,
                    cwd=config.RVC_PATH,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    creationflags=CREATE_NO_WINDOW,
                )
            except Exception as e:
                logger.exception("Error al iniciar el worker persistente de RVC: %s", e)
                self.process = None
                return False

            self.ready_event.clear()
            self._stdout_queue = queue.Queue()

            # Hilo para leer stdout y alimentar la cola de respuestas
            def _stdout_reader():
                try:
                    for line in iter(self.process.stdout.readline, ""):
                        if not line:
                            break
                        if "READY" in line:
                            self.ready_event.set()
                        else:
                            self._stdout_queue.put(line)
                except Exception:
                    pass
                finally:
                    if not self.ready_event.is_set():
                        self.ready_event.set()

            # Hilo para drenar stderr y evitar buffer full deadlock
            def _stderr_reader():
                try:
                    for line in iter(self.process.stderr.readline, ""):
                        if not line:
                            break
                        line_str = line.strip()
                        if line_str:
                            logger.debug("[RVC-Worker] %s", line_str)
                except Exception:
                    pass

            self._reader_thread = threading.Thread(target=_stdout_reader, daemon=True, name="rvc-stdout-reader")
            self._reader_thread.start()

            self._stderr_thread = threading.Thread(target=_stderr_reader, daemon=True, name="rvc-stderr-reader")
            self._stderr_thread.start()

        ready = self.ready_event.wait(timeout=timeout)
        if not ready or not self.is_alive():
            logger.error("El worker de RVC no llegó al estado READY a tiempo o murió")
            self.stop()
            return False

        logger.info("Worker persistente de RVC listo.")
        return True

    def infer(self, input_path, opt_path, timeout=30):
        """Envía una petición de inferencia al worker persistente.
        Lanza RVCWorkerError si falla, permitiendo fallback."""
        with self.lock:
            if not self.is_alive() or not self.ready_event.is_set():
                logger.info("Worker no disponible; intentando iniciar...")
                if not self.start(timeout=30):
                    raise RVCWorkerError("No se pudo iniciar el worker persistente de RVC")

            req = {
                "input_path": os.path.abspath(input_path),
                "opt_path": os.path.abspath(opt_path),
                "f0up_key": int(config.RVC_F0_UP_KEY),
                "f0method": config.RVC_F0_METHOD,
                "index_path": config.RVC_INDEX_PATH,
            }

            try:
                while not self._stdout_queue.empty():
                    try:
                        self._stdout_queue.get_nowait()
                    except queue.Empty:
                        break

                req_str = json.dumps(req) + "\n"
                self.process.stdin.write(req_str)
                self.process.stdin.flush()
            except Exception as e:
                self._stop_unlocked()
                raise RVCWorkerError(f"Error escribiendo al worker: {e}")

            try:
                res_line = self._stdout_queue.get(timeout=timeout)
                res = json.loads(res_line)
                if res.get("status") == "ok" and os.path.exists(opt_path):
                    return True
                error_msg = res.get("error", "Respuesta desconocida")
                raise RVCWorkerError(f"Worker devolvió error: {error_msg}")
            except queue.Empty:
                self._stop_unlocked()
                raise RVCWorkerError(f"Timeout ({timeout}s) esperando respuesta del worker")
            except json.JSONDecodeError as e:
                self._stop_unlocked()
                raise RVCWorkerError(f"Respuesta inválida del worker: {e}")

    def fallback_infer(self, input_path, opt_path):
        """Método clásico usando infer_cli.py por subprocess.run."""
        logger.info("Ejecutando inferencia RVC vía fallback (infer_cli.py)...")
        cmd = [
            config.RVC_PYTHON, config.RVC_INFER_CLI,
            "--f0up_key", str(config.RVC_F0_UP_KEY),
            "--input_path", os.path.abspath(input_path),
            "--index_path", config.RVC_INDEX_PATH,
            "--f0method", config.RVC_F0_METHOD,
            "--opt_path", os.path.abspath(opt_path),
            "--model_name", config.RVC_MODEL_FILENAME,
            "--device", config.RVC_DEVICE,
        ]
        result = subprocess.run(
            cmd, cwd=config.RVC_PATH, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW
        )
        if result.returncode == 0 and os.path.exists(opt_path):
            return True
        logger.error("Fallback infer_cli.py falló: %s", result.stderr)
        return False

    def convert(self, input_path, opt_path, timeout=30):
        """Intenta con el worker persistente. Si falla, hace fallback automático a infer_cli.py."""
        try:
            return self.infer(input_path, opt_path, timeout=timeout)
        except Exception as e:
            logger.warning("Fallo en worker persistente de RVC (%s). Recurriendo a fallback infer_cli.py", e)
            threading.Thread(target=self.start, daemon=True, name="rvc-worker-restart").start()
            return self.fallback_infer(input_path, opt_path)

    def _stop_unlocked(self):
        if self.process is not None:
            try:
                if self.process.poll() is None:
                    self.process.terminate()
                    self.process.wait(timeout=2)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            finally:
                self.process = None
        self.ready_event.clear()

    def stop(self):
        with self.lock:
            self._stop_unlocked()


# Singleton global
rvc_client = RVCClient()
