from pathlib import Path
import csv
import json
from docx import Document


TABLES_DIR = Path("results/tables")
OUT_MD = Path("results/generated/markdown")
OUT_WORD = Path("results/generated/word")
OUT_CSV = Path("results/generated/csv")

for folder in [OUT_MD, OUT_WORD, OUT_CSV]:
    folder.mkdir(parents=True, exist_ok=True)


def load_json(name):
    path = TABLES_DIR / name
    if not path.exists():
        print(f"[WARN] No existe: {path}")
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x):
    return f"{100*x:.2f}%" if isinstance(x, (int, float)) else ""


def seconds(x):
    if not isinstance(x, (int, float)):
        return ""
    h = int(x // 3600)
    m = int((x % 3600) // 60)
    s = int(x % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get(row, *names):
    for name in names:
        if name in row:
            return row[name]
    return None


def save_csv(filename, headers, rows):
    path = OUT_CSV / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"[csv] {path}")


def save_md(filename, title, headers, rows):
    path = OUT_MD / filename
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md] {path}")


def add_table(doc, title, headers, rows):
    doc.add_heading(title, level=2)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)

    doc.add_paragraph("")


def main():
    doc = Document()
    doc.add_heading("Tablas de resultados - Práctica 1", level=1)

    # =========================
    # Ejercicio 1.a
    # =========================
    headers_1a = ["Apartado", "Tagger", "Idiomas", "Entrada", "Salida"]
    rows_1a = [
        [
            "1.a",
            "spaCy preentrenado",
            "English, Spanish",
            "INPUT_RAW.txt",
            "OUTPUT_RAW.txt",
        ]
    ]

    save_md("exercise_1a_summary.md", "Ejercicio 1.a - Etiquetadores preentrenados", headers_1a, rows_1a)
    save_csv("exercise_1a_summary.csv", headers_1a, rows_1a)
    add_table(doc, "Ejercicio 1.a - Etiquetadores preentrenados", headers_1a, rows_1a)

    # =========================
    # Ejercicio 1.b
    # =========================
    hmm = load_json("exercise_1b_hmm_results.json")
    bilstm = load_json("exercise_1b_bilstm_results_all.json")

    by_lang = {}

    for row in hmm:
        lang = row["language"]
        by_lang.setdefault(lang, {})
        by_lang[lang]["hmm_acc"] = get(row, "accuracy", "test_accuracy")
        by_lang[lang]["hmm_time"] = get(row, "train_time_seconds", "training_time_seconds")

    for row in bilstm:
        lang = row["language"]
        by_lang.setdefault(lang, {})
        by_lang[lang]["bilstm_acc"] = get(row, "test_accuracy", "accuracy")
        by_lang[lang]["bilstm_time"] = get(row, "train_time_seconds", "training_time_seconds")

    headers_1b = ["Idioma", "HMM accuracy", "BiLSTM accuracy", "Mejora", "HMM tiempo", "BiLSTM tiempo"]
    rows_1b = []

    for lang in sorted(by_lang):
        h = by_lang[lang].get("hmm_acc")
        b = by_lang[lang].get("bilstm_acc")
        improvement = b - h if isinstance(h, (int, float)) and isinstance(b, (int, float)) else None

        rows_1b.append([
            lang,
            pct(h),
            pct(b),
            pct(improvement),
            seconds(by_lang[lang].get("hmm_time")),
            seconds(by_lang[lang].get("bilstm_time")),
        ])

    save_md("exercise_1b_pos_tagging.md", "Ejercicio 1.b - Comparación HMM vs BiLSTM", headers_1b, rows_1b)
    save_csv("exercise_1b_pos_tagging.csv", headers_1b, rows_1b)
    add_table(doc, "Ejercicio 1.b - Comparación HMM vs BiLSTM", headers_1b, rows_1b)

    # =========================
    # Ejercicio 3
    # =========================
    udpipe = load_json("exercise_3_udpipe_results_all.json")
    stanza = load_json("exercise_3_stanza_results_all.json")

    headers_3 = ["Idioma", "Parser", "UAS", "LAS", "Tiempo entrenamiento", "Tiempo predicción"]
    rows_3 = []

    for row in udpipe:
        rows_3.append([
            row["language"],
            "UDPipe",
            pct(row["uas"]),
            pct(row["las"]),
            seconds(row.get("train_time_seconds")),
            seconds(row.get("prediction_time_seconds")),
        ])

    for row in stanza:
        rows_3.append([
            row["language"],
            "Stanza",
            pct(row["uas"]),
            pct(row["las"]),
            seconds(row.get("train_time_seconds")),
            seconds(row.get("prediction_time_seconds")),
        ])

    save_md("exercise_3_dependency_parsing.md", "Ejercicio 3 - Parsers de dependencias", headers_3, rows_3)
    save_csv("exercise_3_dependency_parsing.csv", headers_3, rows_3)
    add_table(doc, "Ejercicio 3 - Parsers de dependencias", headers_3, rows_3)

    # =========================
    # Ejercicio 4
    # =========================
    bilingual = load_json("exercise_4_bilingual_udpipe_english_spanish_results.json")

    headers_4 = [
        "Idioma",
        "Mono UAS",
        "Bilingüe UAS",
        "Δ UAS",
        "Mono LAS",
        "Bilingüe LAS",
        "Δ LAS",
    ]

    rows_4 = []

    for row in bilingual:
        rows_4.append([
            row["evaluated_language"],
            pct(row["monolingual_uas"]),
            pct(row["bilingual_uas"]),
            pct(row["delta_uas"]),
            pct(row["monolingual_las"]),
            pct(row["bilingual_las"]),
            pct(row["delta_las"]),
        ])

    save_md("exercise_4_bilingual_parsing.md", "Ejercicio 4 - Parser bilingüe EN+ES", headers_4, rows_4)
    save_csv("exercise_4_bilingual_parsing.csv", headers_4, rows_4)
    add_table(doc, "Ejercicio 4 - Parser bilingüe EN+ES", headers_4, rows_4)

    # =========================
    # Guardar Word
    # =========================
    word_path = OUT_WORD / "tablas_memoria.docx"
    doc.save(word_path)
    print(f"[word] {word_path}")


if __name__ == "__main__":
    main()