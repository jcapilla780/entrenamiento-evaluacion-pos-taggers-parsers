from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES
from ejercicio_3.common.dependency_metrics import compute_uas_las


def evaluate_stanza(language: str, pred_path: Path) -> dict:
    return compute_uas_las(
        gold_path=UD_FILES[language]["test"],
        pred_path=pred_path,
    )