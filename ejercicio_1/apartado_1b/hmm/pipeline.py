from pathlib import Path
import sys
import time
import json
import warnings

import nltk

sys.path.append(str(Path(__file__).resolve().parents[3]))

from common.config import LANGUAGES, UD_FILES, TABLES_DIR
from common.conllu_reader import read_pos_sentences


RAW_INPUT_DIR = Path("ejercicio_1/apartado_1b/raw_inputs")


def build_raw_input_from_ud_test(language: str, max_tokens: int = 10_000) -> Path:
    RAW_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RAW_INPUT_DIR / f"{language}_INPUT_RAW.txt"

    if raw_path.exists():
        return raw_path

    test_sentences = read_pos_sentences(UD_FILES[language]["test"])

    tokens = []
    for sentence in test_sentences:
        for word, _tag in sentence:
            tokens.append(word)
            if len(tokens) >= max_tokens:
                break
        if len(tokens) >= max_tokens:
            break

    raw_path.write_text(" ".join(tokens), encoding="utf-8")
    return raw_path


def simple_tokenize_raw_text(text: str) -> list[str]:
    return text.replace("\n", " ").split()


def train_hmm(train_sentences):
    trainer = nltk.HiddenMarkovModelTrainer()
    return trainer.train_supervised(train_sentences)


def evaluate_accuracy(tagger, test_sentences):
    total = 0
    correct = 0

    for sentence in test_sentences:
        words = [word for word, tag in sentence]
        gold_tags = [tag for word, tag in sentence]

        predicted = tagger.tag(words)
        predicted_tags = [tag for word, tag in predicted]

        for gold, pred in zip(gold_tags, predicted_tags):
            total += 1
            correct += int(gold == pred)

    accuracy = correct / total if total else 0.0
    return accuracy, correct, total


def tag_raw_text(language: str, tagger) -> bool:
    input_path = build_raw_input_from_ud_test(language)

    output_path = (
        Path("ejercicio_1")
        / "apartado_1b"
        / "hmm"
        / "results"
        / language
        / "OUTPUT_RAW_HMM.txt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = input_path.read_text(encoding="utf-8")
    tokens = simple_tokenize_raw_text(text)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tagged = tagger.tag(tokens)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("TOKEN\tUPOS\n")
        for token, tag in tagged:
            f.write(f"{token}\t{tag}\n")

    print(f"[raw tagging] saved: {output_path}")
    return True


def run_language(language: str) -> dict:
    print("\n" + "=" * 70)
    print(f"Language: {language}")
    print("=" * 70)

    train_path = UD_FILES[language]["train"]
    test_path = UD_FILES[language]["test"]

    print("[load] train")
    train_sentences = read_pos_sentences(train_path)

    print("[load] test")
    test_sentences = read_pos_sentences(test_path)

    train_tokens = sum(len(s) for s in train_sentences)
    test_tokens = sum(len(s) for s in test_sentences)

    print(f"Train sentences: {len(train_sentences)}")
    print(f"Test sentences:  {len(test_sentences)}")
    print(f"Train tokens:    {train_tokens}")
    print(f"Test tokens:     {test_tokens}")

    print("[train] HMM")
    start = time.perf_counter()
    tagger = train_hmm(train_sentences)
    train_time = time.perf_counter() - start
    print(f"[train] done in {train_time:.2f} seconds")

    print("[evaluate] HMM on UD test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        accuracy, correct, total = evaluate_accuracy(tagger, test_sentences)

    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")

    raw_text_tagged = tag_raw_text(language, tagger)
    raw_input_path = build_raw_input_from_ud_test(language)

    return {
        "exercise": "1b",
        "model_family": "HMM",
        "tagger": "NLTK HiddenMarkovModelTrainer",
        "language": language,
        "train_file": str(train_path),
        "test_file": str(test_path),
        "train_sentences": len(train_sentences),
        "test_sentences": len(test_sentences),
        "train_tokens": train_tokens,
        "test_tokens": test_tokens,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "train_time_seconds": train_time,
        "raw_text_tagged": raw_text_tagged,
        "raw_input_file": str(raw_input_path),
    }


def main() -> None:
    results = []

    for language in LANGUAGES:
        results.append(run_language(language))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = TABLES_DIR / "exercise_1b_hmm_results.json"
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    local_output = (
        Path("ejercicio_1")
        / "apartado_1b"
        / "hmm"
        / "results"
        / "metrics.json"
    )
    local_output.parent.mkdir(parents=True, exist_ok=True)
    local_output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Global results saved to: {output_path}")
    print(f"Local results saved to:  {local_output}")


if __name__ == "__main__":
    main()