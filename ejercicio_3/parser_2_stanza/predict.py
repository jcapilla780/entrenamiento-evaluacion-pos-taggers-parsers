from pathlib import Path
import subprocess
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES

MODEL_DIR = Path("ejercicio_3/parser_2_stanza/models")
PRED_DIR = Path("ejercicio_3/parser_2_stanza/predictions")


STANZA_SHORTHANDS = {
    "english": "en_ewt",
    "spanish": "es_ancora",
    "german": "de_gsd",
    "turkish": "tr_imst",
}


def predict_stanza(language: str, model_path: Path) -> tuple[Path, float]:
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    test_file = UD_FILES[language]["test"]
    pred_path = PRED_DIR / f"{language}_pred.conllu"

    cmd = [
        sys.executable,
        "-m",
        "stanza.models.parser",
        "--mode", "predict",
        "--eval_file", str(test_file),
        "--output_file", str(pred_path),
        "--save_dir", str(MODEL_DIR),
        "--save_name", model_path.name,
        "--shorthand", STANZA_SHORTHANDS[language],
        "--lang", language[:2],
        "--no_pretrain",
        "--no_char",
        "--no_bert_model",
        "--cpu",
    ]

    print("[predict]", " ".join(cmd))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start

    return pred_path, elapsed