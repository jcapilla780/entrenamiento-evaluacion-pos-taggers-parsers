from pathlib import Path
from conllu import parse_incr


def read_dependencies(path: str | Path) -> list[list[dict]]:
    """
    Lee un archivo CoNLL-U y devuelve, para cada frase,
    los datos necesarios para evaluar dependencias.
    """
    sentences = []

    with Path(path).open("r", encoding="utf-8") as f:
        for tokenlist in parse_incr(f):
            sentence = []

            for token in tokenlist:
                token_id = token["id"]

                # Ignorar multiword tokens y empty nodes
                if not isinstance(token_id, int):
                    continue

                sentence.append(
                    {
                        "id": token["id"],
                        "form": token["form"],
                        "head": token["head"],
                        "deprel": token["deprel"],
                    }
                )

            if sentence:
                sentences.append(sentence)

    return sentences


def compute_uas_las(gold_path: str | Path, pred_path: str | Path) -> dict:
    """
    Calcula UAS y LAS comparando un archivo gold CoNLL-U
    con un archivo predicho CoNLL-U.

    UAS: HEAD correcto.
    LAS: HEAD correcto + DEPREL correcto.
    """
    gold_sentences = read_dependencies(gold_path)
    pred_sentences = read_dependencies(pred_path)

    total = 0
    uas_correct = 0
    las_correct = 0

    if len(gold_sentences) != len(pred_sentences):
        raise ValueError(
            f"Distinto número de frases: "
            f"gold={len(gold_sentences)}, pred={len(pred_sentences)}"
        )

    for gold_sent, pred_sent in zip(gold_sentences, pred_sentences):
        if len(gold_sent) != len(pred_sent):
            raise ValueError(
                f"Distinto número de tokens en una frase: "
                f"gold={len(gold_sent)}, pred={len(pred_sent)}"
            )

        for gold_token, pred_token in zip(gold_sent, pred_sent):
            total += 1

            if gold_token["head"] == pred_token["head"]:
                uas_correct += 1

                if gold_token["deprel"] == pred_token["deprel"]:
                    las_correct += 1

    return {
        "tokens": total,
        "uas": uas_correct / total if total else 0.0,
        "las": las_correct / total if total else 0.0,
        "uas_correct": uas_correct,
        "las_correct": las_correct,
    }