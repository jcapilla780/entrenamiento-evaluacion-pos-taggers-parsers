from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES
from ejercicio_3.common.dependency_metrics import compute_uas_las


def evaluate_udpipe(language: str, pred_path: Path) -> dict:
    gold_path = UD_FILES[language]["test"]

    metrics = compute_uas_las(
        gold_path=gold_path,
        pred_path=pred_path,
    )

    return metrics