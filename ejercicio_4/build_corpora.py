from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import UD_FILES


BASE_DIR = Path("ejercicio_4")
DATA_DIR = BASE_DIR / "data"

LANG_PAIR = ("english", "spanish")
PAIR_NAME = "english_spanish"


def read_conllu(path: Path) -> str:
    """
    Lee un archivo CoNLL-U y garantiza separación final entre frases/corpus.
    """
    return path.read_text(encoding="utf-8").strip() + "\n\n"


def build_bilingual_corpora() -> tuple[Path, Path]:
    """
    Construye los corpus bilingües siguiendo la metodología de Vilares et al.:
    concatenar train(L1)+train(L2) y dev(L1)+dev(L2).
    Los test NO se mezclan.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_out = DATA_DIR / f"{PAIR_NAME}_train.conllu"
    dev_out = DATA_DIR / f"{PAIR_NAME}_dev.conllu"

    train_text = ""
    dev_text = ""

    for language in LANG_PAIR:
        train_text += read_conllu(UD_FILES[language]["train"])
        dev_text += read_conllu(UD_FILES[language]["dev"])

    train_out.write_text(train_text, encoding="utf-8")
    dev_out.write_text(dev_text, encoding="utf-8")

    print(f"[data] train bilingüe guardado en: {train_out}")
    print(f"[data] dev bilingüe guardado en:   {dev_out}")

    return train_out, dev_out


def main() -> None:
    build_bilingual_corpora()


if __name__ == "__main__":
    main()