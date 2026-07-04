from pathlib import Path


# Root del proyecto: PNL_Práctica/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS_DIR = PROJECT_ROOT / "datasets"
UD_DIR = DATASETS_DIR / "universal_dependencies"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

MODELS_DIR = PROJECT_ROOT / "models"


LANGUAGES = ["english", "spanish", "german", "turkish"]

UD_FILES = {
    language: {
        "train": UD_DIR / language / "train.conllu",
        "dev": UD_DIR / language / "dev.conllu",
        "test": UD_DIR / language / "test.conllu",
    }
    for language in LANGUAGES
}