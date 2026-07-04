from pathlib import Path
import sys
import argparse
import json
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[3]))

from common.config import LANGUAGES, UD_FILES, TABLES_DIR, MODELS_DIR
from common.conllu_reader import read_pos_sentences
from ejercicio_1.apartado_1b.neural.dataset import (
    PosDataset,
    build_vocabs,
    collate_batch,
    UNK,
)
from ejercicio_1.apartado_1b.neural.model import BiLSTMTagger


RAW_INPUT_DIR = Path("ejercicio_1/apartado_1b/raw_inputs")

BATCH_SIZE = 32
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
LEARNING_RATE = 0.001
PATIENCE = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def simple_tokenize_raw_text(text: str):
    return text.replace("\n", " ").split()


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0

    for words, tags, lengths, _ in loader:
        words = words.to(DEVICE)
        tags = tags.to(DEVICE)

        optimizer.zero_grad()
        logits = model(words)

        loss = criterion(
            logits.view(-1, logits.shape[-1]),
            tags.view(-1),
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def evaluate(model, loader):
    model.eval()
    total = 0
    correct = 0

    with torch.no_grad():
        for words, tags, lengths, _ in loader:
            words = words.to(DEVICE)
            tags = tags.to(DEVICE)

            logits = model(words)
            predictions = logits.argmax(dim=-1)

            for i in range(words.shape[0]):
                length = lengths[i].item()

                gold = tags[i, :length]
                pred = predictions[i, :length]

                correct += (gold == pred).sum().item()
                total += length

    accuracy = correct / total if total else 0.0
    return accuracy, correct, total


def tag_raw_text(language, model, word2idx, idx2tag):
    input_path = build_raw_input_from_ud_test(language)

    output_path = (
        Path("ejercicio_1")
        / "apartado_1b"
        / "neural"
        / "results"
        / language
        / "OUTPUT_RAW_BILSTM.txt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = input_path.read_text(encoding="utf-8")
    tokens = simple_tokenize_raw_text(text)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("TOKEN\tUPOS\n")

        batch_size = 512

        for start in range(0, len(tokens), batch_size):
            batch_tokens = tokens[start:start + batch_size]
            word_ids = [
                word2idx.get(tok.lower(), word2idx[UNK])
                for tok in batch_tokens
            ]

            x = torch.tensor([word_ids], dtype=torch.long).to(DEVICE)

            model.eval()
            with torch.no_grad():
                logits = model(x)
                preds = logits.argmax(dim=-1)[0].cpu().tolist()

            for token, pred in zip(batch_tokens, preds):
                f.write(f"{token}\t{idx2tag[pred]}\n")

    print(f"[raw tagging] saved: {output_path}")
    return True


def run_language(language: str, epochs: int):
    print("\n" + "=" * 70)
    print(f"Language: {language}")
    print("=" * 70)

    print(f"Device: {DEVICE}")

    train_sentences = read_pos_sentences(UD_FILES[language]["train"])
    dev_sentences = read_pos_sentences(UD_FILES[language]["dev"])
    test_sentences = read_pos_sentences(UD_FILES[language]["test"])

    train_tokens = sum(len(s) for s in train_sentences)
    dev_tokens = sum(len(s) for s in dev_sentences)
    test_tokens = sum(len(s) for s in test_sentences)

    print(f"Train sentences: {len(train_sentences)} | tokens: {train_tokens}")
    print(f"Dev sentences:   {len(dev_sentences)} | tokens: {dev_tokens}")
    print(f"Test sentences:  {len(test_sentences)} | tokens: {test_tokens}")

    word2idx, tag2idx, idx2tag = build_vocabs(train_sentences)

    print(f"Vocabulary size: {len(word2idx)}")
    print(f"Tagset size:     {len(tag2idx)}")

    train_loader = DataLoader(
        PosDataset(train_sentences, word2idx, tag2idx),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
    )

    dev_loader = DataLoader(
        PosDataset(dev_sentences, word2idx, tag2idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )

    test_loader = DataLoader(
        PosDataset(test_sentences, word2idx, tag2idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = BiLSTMTagger(
        vocab_size=len(word2idx),
        tagset_size=len(tag2idx),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_dev_acc = -1.0
    best_state = None
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion)
        dev_acc, dev_correct, dev_total = evaluate(model, dev_loader)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"loss={loss:.4f} | dev_acc={dev_acc:.4f}"
        )

        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_state = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("[early stopping]")
            break

    train_time = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    test_acc, test_correct, test_total = evaluate(model, test_loader)

    model_dir = MODELS_DIR / "pos" / "bilstm"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"bilstm_{language}.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "word2idx": word2idx,
            "tag2idx": tag2idx,
            "idx2tag": idx2tag,
            "config": {
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "batch_size": BATCH_SIZE,
                "epochs_requested": epochs,
                "best_dev_accuracy": best_dev_acc,
            },
        },
        model_path,
    )

    raw_text_tagged = tag_raw_text(language, model, word2idx, idx2tag)
    raw_input_path = build_raw_input_from_ud_test(language)

    print(f"Best dev accuracy: {best_dev_acc:.4f}")
    print(f"Test accuracy:     {test_acc:.4f} ({test_correct}/{test_total})")
    print(f"Training time:     {train_time:.2f} seconds")
    print(f"Model saved:       {model_path}")

    return {
        "exercise": "1b",
        "model_family": "Neural",
        "tagger": "PyTorch BiLSTM",
        "language": language,
        "train_file": str(UD_FILES[language]["train"]),
        "dev_file": str(UD_FILES[language]["dev"]),
        "test_file": str(UD_FILES[language]["test"]),
        "train_sentences": len(train_sentences),
        "dev_sentences": len(dev_sentences),
        "test_sentences": len(test_sentences),
        "train_tokens": train_tokens,
        "dev_tokens": dev_tokens,
        "test_tokens": test_tokens,
        "vocab_size": len(word2idx),
        "tagset_size": len(tag2idx),
        "best_dev_accuracy": best_dev_acc,
        "test_accuracy": test_acc,
        "correct": test_correct,
        "total": test_total,
        "train_time_seconds": train_time,
        "model_path": str(model_path),
        "raw_text_tagged": raw_text_tagged,
        "raw_input_file": str(raw_input_path),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "language",
        choices=LANGUAGES + ["all"],
        help="Idioma: english, spanish, german, turkish o all",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Número máximo de épocas",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(42)
    torch.manual_seed(42)

    selected_languages = LANGUAGES if args.language == "all" else [args.language]

    results = []
    for language in selected_languages:
        results.append(run_language(language, args.epochs))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    suffix = args.language
    global_output = TABLES_DIR / f"exercise_1b_bilstm_results_{suffix}.json"
    global_output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    local_output = (
        Path("ejercicio_1")
        / "apartado_1b"
        / "neural"
        / "results"
        / f"metrics_{suffix}.json"
    )
    local_output.parent.mkdir(parents=True, exist_ok=True)
    local_output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Global results saved to: {global_output}")
    print(f"Local results saved to:  {local_output}")


if __name__ == "__main__":
    main()