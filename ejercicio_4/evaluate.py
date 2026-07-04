from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import UD_FILES
from ejercicio_3.common.dependency_metrics import compute_uas_las


MONOLINGUAL_RESULTS_PATH = Path("results/tables/exercise_3_udpipe_results_all.json")


def load_monolingual_baseline(language: str) -> dict:
    results = json.loads(MONOLINGUAL_RESULTS_PATH.read_text(encoding="utf-8"))

    for row in results:
        if row["language"] == language:
            return row

    raise ValueError(f"No se encontró baseline monolingüe para: {language}")


def evaluate_bilingual(language: str, pred_path: Path) -> dict:
    return compute_uas_las(
        gold_path=UD_FILES[language]["test"],
        pred_path=pred_path,
    )


def build_comparison_row(
    language: str,
    model_path: Path,
    pred_path: Path,
    train_time: float,
    prediction_time: float,
) -> dict:
    monolingual = load_monolingual_baseline(language)
    bilingual = evaluate_bilingual(language, pred_path)

    return {
        "exercise": "4",
        "parser": "UDPipe 1.4",
        "experiment": "bilingual_dependency_parsing",
        "model_type": "bilingual",
        "language_pair": "english_spanish",
        "evaluated_language": language,
        "train_file": "ejercicio_4/data/english_spanish_train.conllu",
        "dev_file": "ejercicio_4/data/english_spanish_dev.conllu",
        "test_file": str(UD_FILES[language]["test"]),
        "model_path": str(model_path),
        "prediction_path": str(pred_path),
        "train_time_seconds": train_time,
        "prediction_time_seconds": prediction_time,
        "monolingual_uas": monolingual["uas"],
        "monolingual_las": monolingual["las"],
        "bilingual_uas": bilingual["uas"],
        "bilingual_las": bilingual["las"],
        "delta_uas": bilingual["uas"] - monolingual["uas"],
        "delta_las": bilingual["las"] - monolingual["las"],
        "tokens": bilingual["tokens"],
        "uas_correct": bilingual["uas_correct"],
        "las_correct": bilingual["las_correct"],
    }