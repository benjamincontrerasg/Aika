"""Worker persistente para RVC (Retrieval-based Voice Conversion).

Carga los modelos pesados (PyTorch, VC, Hubert/rmvpe, checkpoints) UNA SOLA VEZ
al inicio, y atiende peticiones de inferencia secuenciales mediante JSON
por stdin/stdout.
"""
import argparse
import json
import os
import sys
import traceback

# 1. Parsear los argumentos propios del worker y limpiar sys.argv.
# Config() de RVC parsea sys.argv internamente y fallaría si ve flags no reconocidos.
parser = argparse.ArgumentParser(description="Persistent RVC Inference Worker")
parser.add_argument("--model_name", type=str, required=True, help="Nombre del modelo en assets/weights")
parser.add_argument("--device", type=str, default=None, help="cpu o cuda:0")
parser.add_argument("--is_half", action="store_true", default=None, help="Usar precisión media (half)")
args = parser.parse_args()
sys.argv = sys.argv[:1]

# 2. Configurar el path del entorno RVC y cargar las variables de RVC
now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

from dotenv import load_dotenv
load_dotenv(os.path.join(now_dir, ".env"))

# Fallbacks de rutas estándar de RVC si no estuvieran en .env
if not os.getenv("weight_root"):
    os.environ["weight_root"] = os.path.join("assets", "weights")
if not os.getenv("rmvpe_root"):
    os.environ["rmvpe_root"] = os.path.join("assets", "rmvpe")
if not os.getenv("index_root"):
    os.environ["index_root"] = "logs"

from scipy.io import wavfile

from configs.config import Config
from infer.modules.vc.modules import VC


def main():
    config = Config()
    if args.device:
        config.device = args.device
    if args.is_half is not None:
        config.is_half = args.is_half

    # Cargar modelos una sola vez
    vc = VC(config)
    vc.get_vc(args.model_name)

    # Indicar a Aika que el worker está listo para recibir audios
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    # Bucle de inferencia
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            input_path = req["input_path"]
            opt_path = req["opt_path"]
            f0up_key = int(req.get("f0up_key", 0))
            f0method = req.get("f0method", "rmvpe")
            index_path = req.get("index_path", "")
            index_rate = float(req.get("index_rate", 0.66))
            filter_radius = int(req.get("filter_radius", 3))
            resample_sr = int(req.get("resample_sr", 0))
            rms_mix_rate = float(req.get("rms_mix_rate", 1.0))
            protect = float(req.get("protect", 0.33))

            _, wav_opt = vc.vc_single(
                0,
                input_path,
                f0up_key,
                None,
                f0method,
                index_path,
                None,
                index_rate,
                filter_radius,
                resample_sr,
                rms_mix_rate,
                protect,
            )
            wavfile.write(opt_path, wav_opt[0], wav_opt[1])
            res = {"status": "ok"}
        except Exception as e:
            res = {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }

        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
