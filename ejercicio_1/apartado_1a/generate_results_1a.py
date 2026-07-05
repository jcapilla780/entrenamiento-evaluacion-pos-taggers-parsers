from pathlib import Path
import json
import re

import matplotlib.pyplot as plt


LANGUAGES = {
    "english": {
        "label": "inglés",
        "model": "en_core_web_sm",
    },
    "spanish": {
        "label": "español",
        "model": "es_core_news_sm",
    },
}


def project_root() -> Path:
    """
    Devuelve la raíz del proyecto asumiendo que este script está situado en:
    ejercicio_1/apartado_1a/
    """
    return Path(__file__).resolve().parents[2]


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def read_pos_output(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")

        expected_header = ["TOKEN", "LEMMA", "UPOS", "XPOS", "MORPH"]
        if header != expected_header:
            raise ValueError(
                f"Cabecera inesperada en {path}. "
                f"Esperado: {expected_header}. Encontrado: {header}"
            )

        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue

            token, lemma, upos, xpos, morph = parts
            rows.append(
                {
                    "token": token,
                    "lemma": lemma,
                    "upos": upos,
                    "xpos": xpos,
                    "morph": morph,
                }
            )

    return rows


def count_by_field(rows: list[dict], field: str) -> dict[str, int]:
    counts = {}
    for row in rows:
        value = row[field]
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0]))


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def plot_upos_distribution(upos_counts: dict[str, int], title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(upos_counts.keys())
    values = list(upos_counts.values())

    plt.figure(figsize=(9, 4.8))
    plt.bar(labels, values)
    plt.xlabel("Etiqueta UPOS")
    plt.ylabel("Frecuencia")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main() -> None:
    root = project_root()

    input_dir = root / "ejercicio_1" / "apartado_1a"
    tables_dir = root / "results" / "tables"
    images_dir = root / "results" / "generated" / "images"

    summary = []
    upos_distribution = {}

    for language, cfg in LANGUAGES.items():
        language_dir = input_dir / language

        input_path = language_dir / "INPUT_RAW.txt"
        output_path = language_dir / "OUTPUT_RAW.txt"
        url_path = language_dir / "URL.txt"

        if not input_path.exists():
            raise FileNotFoundError(f"No existe {input_path}")
        if not output_path.exists():
            raise FileNotFoundError(f"No existe {output_path}")
        if not url_path.exists():
            raise FileNotFoundError(f"No existe {url_path}")

        text = input_path.read_text(encoding="utf-8")
        urls = [line.strip() for line in url_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = read_pos_output(output_path)

        upos_counts = count_by_field(rows, "upos")
        xpos_counts = count_by_field(rows, "xpos")

        total_tokens = len(rows)
        upos_distribution[language] = {
            "language": cfg["label"],
            "model": cfg["model"],
            "total_tokens": total_tokens,
            "counts": upos_counts,
            "percentages": {
                tag: round(count / total_tokens * 100, 4)
                for tag, count in upos_counts.items()
            },
        }

        summary.append(
            {
                "language": cfg["label"],
                "model": cfg["model"],
                "input_words": count_words(text),
                "output_tokens": total_tokens,
                "source_urls": urls,
                "num_source_urls": len(urls),
                "unique_upos_tags": len(upos_counts),
                "unique_xpos_tags": len(xpos_counts),
            }
        )

        plot_upos_distribution(
            upos_counts=upos_counts,
            title=f"Distribución de etiquetas UPOS ({cfg['label']})",
            output_path=images_dir / f"ex_1a_upos_{language}.png",
        )

    save_json(summary, tables_dir / "ex_1a_summary.json")
    save_json(upos_distribution, tables_dir / "ex_1a_upos_dist.json")

    print("Tablas generadas:")
    print(f"  {tables_dir / 'exercise_1a_summary.json'}")
    print(f"  {tables_dir / 'exercise_1a_upos_distribution.json'}")
    print("Figuras generadas:")
    for language in LANGUAGES:
        print(f"  {images_dir / f'exercise_1a_upos_{language}.png'}")


if __name__ == "__main__":
    main()
