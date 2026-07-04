from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES

MODEL_DIR = Path("ejercicio_3/parser_2_stanza/models")


STANZA_SHORTHANDS = {
    "english": "en_ewt",
    "spanish": "es_ancora",
    "german": "de_gsd",
    "turkish": "tr_imst",
}


def train_stanza(language: str, force: bool = False) -> tuple[Path, float]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{language}.pt"

    if model_path.exists() and not force:
        print(f"[skip] Modelo ya existe: {model_path}")
        return model_path, 0.0

    train_file = UD_FILES[language]["train"]
    dev_file = UD_FILES[language]["dev"]

    cmd = [
        sys.executable,
        "-m",
        "stanza.models.parser",
        "--mode", "train",
        "--train_file", str(train_file),
        "--eval_file", str(dev_file),
        "--save_dir", str(MODEL_DIR),
        "--save_name", f"{language}.pt",
        "--shorthand", STANZA_SHORTHANDS[language],
        "--lang", language[:2],
        "--no_pretrain",
        "--no_char",
        "--no_bert_model",
        "--cpu",
        "--max_steps", "1500",
        "--eval_interval", "500",
        "--max_steps_before_stop", "500",
    ]

    print("[train]", " ".join(cmd))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start

    return model_path, elapsed