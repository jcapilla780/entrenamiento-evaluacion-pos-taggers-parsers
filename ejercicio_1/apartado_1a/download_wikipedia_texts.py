from pathlib import Path
import requests
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.text_utils import count_words, truncate_to_words


TARGET_WORDS = 10_000
MAX_WORDS = 10_500

LANG_CONFIG = {
    "english": {
        "api": "https://en.wikipedia.org/w/api.php",
        "base_url": "https://en.wikipedia.org/wiki/",
        "pages": [
            "Artificial intelligence",
            "Natural language processing",
            "Machine learning",
            "Deep learning",
        ],
    },
    "spanish": {
        "api": "https://es.wikipedia.org/w/api.php",
        "base_url": "https://es.wikipedia.org/wiki/",
        "pages": [
            "Inteligencia artificial",
            "Procesamiento de lenguaje natural",
            "Aprendizaje automático",
            "Aprendizaje profundo",
        ],
    },
}


def fetch_wikipedia_plain_text(api_url: str, title: str) -> str:
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
    }

    headers = {
        "User-Agent": (
            "PNL_Practica_UIMP/1.0 "
            "(academic NLP coursework; contact: capillaromerosa@gmail.com)"
        )
    }

    response = requests.get(api_url, params=params, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))

    if "extract" not in page:
        raise ValueError(f"No extract found for page: {title}")

    return page["extract"]


def clean_text(text: str) -> str:
    # Remove common Wikipedia tail sections.
    cut_markers = [
        "\nReferences\n",
        "\nExternal links\n",
        "\nSee also\n",
        "\nBibliography\n",
        "\nReferencias\n",
        "\nEnlaces externos\n",
        "\nVéase también\n",
        "\nBibliografía\n",
    ]

    for marker in cut_markers:
        if marker in text:
            text = text.split(marker)[0]

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("=="):
            continue
        lines.append(line)

    return "\n\n".join(lines)


def build_language_corpus(language: str, config: dict) -> None:
    out_dir = Path("ejercicio_1") / "apartado_1a" / language
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = []
    urls = []

    for title in config["pages"]:
        print(f"[{language}] Downloading: {title}")
        raw = fetch_wikipedia_plain_text(config["api"], title)
        cleaned = clean_text(raw)

        texts.append(cleaned)
        urls.append(config["base_url"] + title.replace(" ", "_"))

        current_words = count_words("\n\n".join(texts))
        print(f"  Current words: {current_words}")

        if current_words >= TARGET_WORDS:
            break

    corpus = "\n\n".join(texts)
    corpus = truncate_to_words(corpus, max_words=MAX_WORDS)

    input_path = out_dir / "INPUT_RAW.txt"
    url_path = out_dir / "URL.txt"

    input_path.write_text(corpus, encoding="utf-8")
    url_path.write_text("\n".join(urls), encoding="utf-8")

    print(f"\n[{language}] Saved:")
    print(f"  {input_path}")
    print(f"  {url_path}")
    print(f"  Final word count: {count_words(corpus)}\n")


def main() -> None:
    for language, config in LANG_CONFIG.items():
        build_language_corpus(language, config)


if __name__ == "__main__":
    main()