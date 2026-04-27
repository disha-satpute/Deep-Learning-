from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RAW_TEXT_PATH = DATA_DIR / "sample_corpus.txt"
MODEL_PATH = ARTIFACTS_DIR / "lstm_next_word.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.joblib"

MAX_SEQUENCE_LEN = 25
EMBEDDING_DIM = 64
LSTM_UNITS = 128
