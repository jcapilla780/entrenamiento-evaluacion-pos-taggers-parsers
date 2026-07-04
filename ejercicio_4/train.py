from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ejercicio_4.build_corpora import (
    build_bilingual_corpora,
    PAIR_NAME,
)

BASE_DIR = Path("ejercicio_4")
MODEL_DIR = BASE_DIR / "models"

UDPIPE_EXE = Path(
    "tools/udpipe/udpipe-1.4.0-bin/bin-win64/udpipe.exe"
)


def train_bilingual(force: bool = False) -> tuple[Path, float]:
    """
    Entrena un único modelo bilingüe UDPipe.
    """

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{PAIR_NAME}.udpipe"

    if model_path.exists() and not force:
        print(f"[skip] Modelo ya existe: {model_path}")
        return model_path, 0.0

    train_file, dev_file = build_bilingual_corpora()

    cmd = [
        str(UDPIPE_EXE),
        "--train",
        str(model_path),
        f"--heldout={dev_file}",
        str(train_file),
    ]

    print("[train]")
    print(" ".join(cmd))

    start = time.perf_counter()

    subprocess.run(cmd, check=True)

    elapsed = time.perf_counter() - start

    print(f"\nModelo guardado en: {model_path}")
    print(f"Tiempo entrenamiento: {elapsed:.2f} s")

    return model_path, elapsed


def main():

    train_bilingual()


if __name__ == "__main__":
    main()