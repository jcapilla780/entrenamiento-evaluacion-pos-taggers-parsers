from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import UD_FILES
from ejercicio_4.build_corpora import LANG_PAIR, PAIR_NAME


BASE_DIR = Path("ejercicio_4")
PRED_DIR = BASE_DIR / "predictions"

UDPIPE_EXE = Path("tools/udpipe/udpipe-1.4.0-bin/bin-win64/udpipe.exe")


def predict_language(language: str, model_path: Path) -> tuple[Path, float]:
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    test_file = UD_FILES[language]["test"]
    pred_path = PRED_DIR / f"{PAIR_NAME}_on_{language}.conllu"

    cmd = [
        str(UDPIPE_EXE),
        "--input=conllu",
        "--tag",
        "--parse",
        str(model_path),
        str(test_file),
    ]

    print("[predict]", " ".join(cmd))

    start = time.perf_counter()

    with pred_path.open("w", encoding="utf-8") as out:
        subprocess.run(cmd, stdout=out, check=True)

    elapsed = time.perf_counter() - start

    return pred_path, elapsed


def predict_all(model_path: Path) -> dict:
    predictions = {}

    for language in LANG_PAIR:
        pred_path, elapsed = predict_language(language, model_path)
        predictions[language] = {
            "prediction_path": pred_path,
            "prediction_time_seconds": elapsed,
        }

    return predictions