from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES


UDPIPE_EXE = Path("tools/udpipe/udpipe-1.4.0-bin/bin-win64/udpipe.exe")
MODEL_DIR = Path("ejercicio_3/parser_1_udpipe/models")


def train_udpipe(language: str, force: bool = False) -> tuple[Path, float]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{language}.udpipe"

    if model_path.exists() and not force:
        print(f"[skip] Modelo ya existe: {model_path}")
        return model_path, 0.0

    train_file = UD_FILES[language]["train"]
    dev_file = UD_FILES[language]["dev"]

    cmd = [
        str(UDPIPE_EXE),
        "--train",
        str(model_path),
        f"--heldout={dev_file}",
        str(train_file),
    ]

    print("[train]", " ".join(cmd))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start

    return model_path, elapsed

def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "language",
        choices=["english", "spanish", "german", "turkish", "all"],
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    languages = (
        ["english", "spanish", "german", "turkish"]
        if args.language == "all"
        else [args.language]
    )

    for language in languages:
        print("\n" + "=" * 70)
        print(language.upper())
        print("=" * 70)

        model_path, elapsed = train_udpipe(language, force=args.force)

        print(f"Model: {model_path}")
        print(f"Training time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()