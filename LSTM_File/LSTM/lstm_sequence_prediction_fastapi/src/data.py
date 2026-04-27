import re
from pathlib import Path
from typing import Tuple

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from .config import MAX_SEQUENCE_LEN


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\\s']", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_tokenizer(text: str) -> Tokenizer:
    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts([text])
    return tokenizer


def create_training_data(tokenizer: Tokenizer, text: str) -> Tuple[np.ndarray, np.ndarray]:
    token_list = tokenizer.texts_to_sequences([text])[0]
    sequences = []
    for i in range(2, len(token_list)):
        start = max(0, i - MAX_SEQUENCE_LEN + 1)
        n_gram = token_list[start : i + 1]
        sequences.append(n_gram)

    padded = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LEN, padding="pre")
    X = padded[:, :-1]
    y = padded[:, -1]
    return X, y
