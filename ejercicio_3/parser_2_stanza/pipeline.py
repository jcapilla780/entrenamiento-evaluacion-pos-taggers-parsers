from pathlib import Path
import argparse
import json
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import LANGUAGES, UD_FILES, TABLES_DIR
from ejercicio_3.parser_2_stanza.train import train_stanza
from ejercicio_3.parser_2_stanza.predict import predict_stanza
from ejercicio_3.parser_2_stanza.evaluate import evaluate_stanza


RESULTS_DIR = Path("ejercicio_3/parser_2_stanza/results")


def run_language(language: str, force_train: bool = False) -> dict:
    print("\n" + "=" * 70)
    print(f"Language: {language}")
    print("=" * 70)

    model_path, train_time = train_stanza(language, force=force_train)
    pred_path, pred_time = predict_stanza(language, model_path)
    metrics = evaluate_stanza(language, pred_path)

    print(f"UAS: {metrics['uas']:.4f}")
    print(f"LAS: {metrics['las']:.4f}")

    return {
        "exercise": "3",
        "parser": "Stanza Dependency Parser",
        "language": language,
        "train_file": str(UD_FILES[language]["train"]),
        "dev_file": str(UD_FILES[language]["dev"]),
        "test_file": str(UD_FILES[language]["test"]),
        "model_path": str(model_path),
        "prediction_path": str(pred_path),
        "train_time_seconds": train_time,
        "prediction_time_seconds": pred_time,
        **metrics,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("language", choices=LANGUAGES + ["all"])
    parser.add_argument("--force-train", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    selected_languages = LANGUAGES if args.language == "all" else [args.language]

    results = [
        run_language(language, force_train=args.force_train)
        for language in selected_languages
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    local_path = RESULTS_DIR / f"metrics_{args.language}.json"
    global_path = TABLES_DIR / f"exercise_3_stanza_results_{args.language}.json"

    local_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    global_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Local results:  {local_path}")
    print(f"Global results: {global_path}")


if __name__ == "__main__":
    main()