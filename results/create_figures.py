from pathlib import Path
import json
import matplotlib.pyplot as plt


TABLES_DIR = Path("results/tables")
OUT_IMG = Path("results/generated/images")
OUT_IMG.mkdir(parents=True, exist_ok=True)


def load_json(filename):
    return json.loads((TABLES_DIR / filename).read_text(encoding="utf-8"))


def pct(x):
    return 100 * x


def save_current(name):
    path = OUT_IMG / name
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figure] {path}")


def figure_1_pos_accuracy():
    hmm = load_json("exercise_1b_hmm_results.json")
    bilstm = load_json("exercise_1b_bilstm_results_all.json")

    hmm_by_lang = {r["language"]: r.get("accuracy", r.get("test_accuracy")) for r in hmm}
    bilstm_by_lang = {r["language"]: r.get("test_accuracy", r.get("accuracy")) for r in bilstm}

    languages = sorted(set(hmm_by_lang) & set(bilstm_by_lang))
    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], [pct(hmm_by_lang[l]) for l in languages], width, label="HMM")
    plt.bar([i + width / 2 for i in x], [pct(bilstm_by_lang[l]) for l in languages], width, label="BiLSTM")

    plt.xticks(list(x), languages)
    plt.ylabel("Accuracy (%)")
    plt.title("Ejercicio 1.b - Accuracy de etiquetadores POS")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_1b_accuracy_hmm_vs_bilstm.png")


def figure_2_pos_training_time():
    hmm = load_json("exercise_1b_hmm_results.json")
    bilstm = load_json("exercise_1b_bilstm_results_all.json")

    hmm_by_lang = {r["language"]: r.get("train_time_seconds", r.get("training_time_seconds", 0)) for r in hmm}
    bilstm_by_lang = {r["language"]: r.get("train_time_seconds", r.get("training_time_seconds", 0)) for r in bilstm}

    languages = sorted(set(hmm_by_lang) & set(bilstm_by_lang))
    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], [hmm_by_lang[l] for l in languages], width, label="HMM")
    plt.bar([i + width / 2 for i in x], [bilstm_by_lang[l] for l in languages], width, label="BiLSTM")

    plt.xticks(list(x), languages)
    plt.ylabel("Tiempo de entrenamiento (s)")
    plt.title("Ejercicio 1.b - Tiempo de entrenamiento")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_1b_training_time_hmm_vs_bilstm.png")


def figure_3_dependency_las():
    udpipe = load_json("exercise_3_udpipe_results_all.json")
    stanza = load_json("exercise_3_stanza_results_all.json")

    ud_by_lang = {r["language"]: r["las"] for r in udpipe}
    st_by_lang = {r["language"]: r["las"] for r in stanza}

    languages = sorted(set(ud_by_lang) & set(st_by_lang))
    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], [pct(ud_by_lang[l]) for l in languages], width, label="UDPipe")
    plt.bar([i + width / 2 for i in x], [pct(st_by_lang[l]) for l in languages], width, label="Stanza")

    plt.xticks(list(x), languages)
    plt.ylabel("LAS (%)")
    plt.title("Ejercicio 3 - LAS de parsers de dependencias")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_3_las_udpipe_vs_stanza.png")


def figure_4_dependency_uas():
    udpipe = load_json("exercise_3_udpipe_results_all.json")
    stanza = load_json("exercise_3_stanza_results_all.json")

    ud_by_lang = {r["language"]: r["uas"] for r in udpipe}
    st_by_lang = {r["language"]: r["uas"] for r in stanza}

    languages = sorted(set(ud_by_lang) & set(st_by_lang))
    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], [pct(ud_by_lang[l]) for l in languages], width, label="UDPipe")
    plt.bar([i + width / 2 for i in x], [pct(st_by_lang[l]) for l in languages], width, label="Stanza")

    plt.xticks(list(x), languages)
    plt.ylabel("UAS (%)")
    plt.title("Ejercicio 3 - UAS de parsers de dependencias")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_3_uas_udpipe_vs_stanza.png")


def figure_5_dependency_training_time():
    udpipe = load_json("exercise_3_udpipe_results_all.json")
    stanza = load_json("exercise_3_stanza_results_all.json")

    ud_by_lang = {r["language"]: r["train_time_seconds"] / 3600 for r in udpipe}
    st_by_lang = {r["language"]: r["train_time_seconds"] / 3600 for r in stanza}

    languages = sorted(set(ud_by_lang) & set(st_by_lang))
    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], [ud_by_lang[l] for l in languages], width, label="UDPipe")
    plt.bar([i + width / 2 for i in x], [st_by_lang[l] for l in languages], width, label="Stanza")

    plt.xticks(list(x), languages)
    plt.ylabel("Tiempo de entrenamiento (h)")
    plt.title("Ejercicio 3 - Tiempo de entrenamiento")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_3_training_time_udpipe_vs_stanza.png")


def figure_6_bilingual_delta():
    bilingual = load_json("exercise_4_bilingual_udpipe_english_spanish_results.json")

    languages = [r["evaluated_language"] for r in bilingual]
    delta_uas = [pct(r["delta_uas"]) for r in bilingual]
    delta_las = [pct(r["delta_las"]) for r in bilingual]

    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], delta_uas, width, label="Δ UAS")
    plt.bar([i + width / 2 for i in x], delta_las, width, label="Δ LAS")

    plt.axhline(0, linewidth=1)
    plt.xticks(list(x), languages)
    plt.ylabel("Diferencia bilingüe - monolingüe (puntos porcentuales)")
    plt.title("Ejercicio 4 - Efecto del entrenamiento bilingüe")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_4_bilingual_delta.png")


def figure_7_bilingual_comparison():
    bilingual = load_json("exercise_4_bilingual_udpipe_english_spanish_results.json")

    languages = [r["evaluated_language"] for r in bilingual]
    mono_las = [pct(r["monolingual_las"]) for r in bilingual]
    bi_las = [pct(r["bilingual_las"]) for r in bilingual]

    x = range(len(languages))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], mono_las, width, label="Monolingüe")
    plt.bar([i + width / 2 for i in x], bi_las, width, label="Bilingüe")

    plt.xticks(list(x), languages)
    plt.ylabel("LAS (%)")
    plt.title("Ejercicio 4 - LAS monolingüe vs bilingüe")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_current("exercise_4_las_mono_vs_bilingual.png")


def main():
    figure_1_pos_accuracy()
    figure_2_pos_training_time()
    figure_3_dependency_las()
    figure_4_dependency_uas()
    figure_5_dependency_training_time()
    figure_6_bilingual_delta()
    figure_7_bilingual_comparison()


if __name__ == "__main__":
    main()