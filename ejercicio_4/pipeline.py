from pathlib import Path
import argparse
import json
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import TABLES_DIR
from ejercicio_4.build_corpora import LANG_PAIR
from ejercicio_4.train import train_bilingual
from ejercicio_4.predict import predict_all
from ejercicio_4.evaluate import build_comparison_row


BASE_DIR = Path("ejercicio_4")
RESULTS_DIR = BASE_DIR / "results"


def run_pipeline(force_train: bool = False) -> list[dict]:
    model_path, train_time = train_bilingual(force=force_train)

    predictions = predict_all(model_path)

    results = []

    for language in LANG_PAIR:
        pred_info = predictions[language]

        row = build_comparison_row(
            language=language,
            model_path=model_path,
            pred_path=pred_info["prediction_path"],
            train_time=train_time,
            prediction_time=pred_info["prediction_time_seconds"],
        )

        print("\n" + "=" * 70)
        print(f"Evaluación bilingüe sobre: {language}")
        print("=" * 70)
        print(f"Monolingual UAS: {row['monolingual_uas']:.4f}")
        print(f"Bilingual  UAS: {row['bilingual_uas']:.4f}")
        print(f"Delta UAS:      {row['delta_uas']:.4f}")
        print(f"Monolingual LAS: {row['monolingual_las']:.4f}")
        print(f"Bilingual  LAS: {row['bilingual_las']:.4f}")
        print(f"Delta LAS:      {row['delta_las']:.4f}")

        results.append(row)

    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Reentrena el modelo bilingüe aunque ya exista.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    results = run_pipeline(force_train=args.force_train)

    local_path = RESULTS_DIR / "metrics_bilingual_english_spanish_udpipe.json"
    global_path = TABLES_DIR / "exercise_4_bilingual_udpipe_english_spanish_results.json"

    local_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    global_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Local results:  {local_path}")
    print(f"Global results: {global_path}")


if __name__ == "__main__":
    main()