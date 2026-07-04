from pathlib import Path
import spacy


MODELS = {
    "english": "en_core_web_sm",
    "spanish": "es_core_news_sm",
}


def tag_language(language: str, model_name: str) -> None:
    folder = Path("ejercicio_1") / "apartado_1a" / language
    input_path = folder / "INPUT_RAW.txt"
    output_path = folder / "OUTPUT_RAW.txt"

    print(f"[{language}] Loading model: {model_name}")
    nlp = spacy.load(model_name)

    text = input_path.read_text(encoding="utf-8")

    # Por seguridad, aunque con 10k palabras no debería haber problema.
    nlp.max_length = max(nlp.max_length, len(text) + 1000)

    print(f"[{language}] Tagging text...")
    doc = nlp(text)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("TOKEN\tLEMMA\tUPOS\tXPOS\tMORPH\n")
        for token in doc:
            if token.is_space:
                continue

            morph = str(token.morph) if token.morph else "_"
            xpos = token.tag_ if token.tag_ else "_"
            lemma = token.lemma_ if token.lemma_ else "_"

            f.write(
                f"{token.text}\t{lemma}\t{token.pos_}\t{xpos}\t{morph}\n"
            )

    print(f"[{language}] Saved: {output_path}")


def main() -> None:
    for language, model_name in MODELS.items():
        tag_language(language, model_name)


if __name__ == "__main__":
    main()