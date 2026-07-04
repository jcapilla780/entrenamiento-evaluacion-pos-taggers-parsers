from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES


UDPIPE_EXE = Path("tools/udpipe/udpipe-1.4.0-bin/bin-win64/udpipe.exe")
PRED_DIR = Path("ejercicio_3/parser_1_udpipe/predictions")


def predict_udpipe(language: str, model_path: Path) -> tuple[Path, float]:
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    test_file = UD_FILES[language]["test"]
    pred_path = PRED_DIR / f"{language}_pred.conllu"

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