from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.config import UD_FILES, LANGUAGES
from common.conllu_reader import read_conllu_sentences, read_pos_sentences


def main() -> None:
    for language in LANGUAGES:
        path = UD_FILES[language]["train"]

        print("\n" + "=" * 60)
        print(f"[{language}] {path}")

        full_sentences = read_conllu_sentences(path)
        pos_sentences = read_pos_sentences(path)

        n_sentences = len(pos_sentences)
        n_tokens = sum(len(sentence) for sentence in pos_sentences)

        print(f"Sentences: {n_sentences}")
        print(f"Tokens:    {n_tokens}")

        print("POS example:")
        print(pos_sentences[0][:12])

        print("Full token example:")
        print(full_sentences[0][0])


if __name__ == "__main__":
    main()