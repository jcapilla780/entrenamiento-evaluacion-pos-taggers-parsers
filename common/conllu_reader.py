from pathlib import Path
from typing import Any
from conllu import parse_incr


def _serialize_feats(feats: Any) -> str:
    if not feats:
        return "_"

    if isinstance(feats, dict):
        return "|".join(f"{key}={value}" for key, value in sorted(feats.items()))

    return str(feats)


def read_conllu_sentences(conllu_path: str | Path) -> list[list[dict]]:
    """
    Lee un archivo CoNLL-U y devuelve una lista de frases.
    Cada frase es una lista de diccionarios con información lingüística.

    Se ignoran:
    - multiword tokens, con id tipo 1-2
    - empty nodes, con id tipo 3.1
    """
    conllu_path = Path(conllu_path)
    sentences: list[list[dict]] = []

    with conllu_path.open("r", encoding="utf-8") as f:
        for tokenlist in parse_incr(f):
            sentence = []

            for token in tokenlist:
                token_id = token["id"]

                if not isinstance(token_id, int):
                    continue

                sentence.append(
                    {
                        "id": token["id"],
                        "form": token["form"],
                        "lemma": token["lemma"],
                        "upos": token["upos"],
                        "xpos": token["xpos"],
                        "feats": _serialize_feats(token["feats"]),
                        "head": token["head"],
                        "deprel": token["deprel"],
                    }
                )

            if sentence:
                sentences.append(sentence)

    return sentences


def read_pos_sentences(conllu_path: str | Path) -> list[list[tuple[str, str]]]:
    """
    Devuelve frases para entrenamiento POS:
    [
        [("The", "DET"), ("dog", "NOUN")],
        ...
    ]
    """
    sentences = read_conllu_sentences(conllu_path)

    return [
        [
            (token["form"], token["upos"])
            for token in sentence
            if token["form"] and token["upos"]
        ]
        for sentence in sentences
    ]


def read_words_sentences(conllu_path: str | Path) -> list[list[str]]:
    """Devuelve solo palabras por frase."""
    sentences = read_conllu_sentences(conllu_path)

    return [
        [token["form"] for token in sentence if token["form"]]
        for sentence in sentences
    ]


def flatten_pos_sentences(sentences: list[list[tuple[str, str]]]) -> list[tuple[str, str]]:
    return [token for sentence in sentences for token in sentence]