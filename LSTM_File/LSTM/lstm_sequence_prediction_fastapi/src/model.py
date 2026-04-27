import numpy as np
from tensorflow.keras.layers import Dense, Embedding, Input, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .config import EMBEDDING_DIM, LSTM_UNITS, MAX_SEQUENCE_LEN


def build_lstm_model(vocab_size: int) -> Sequential:
    model = Sequential(
        [
            Input(shape=(MAX_SEQUENCE_LEN - 1,)),
            Embedding(vocab_size, EMBEDDING_DIM),
            LSTM(LSTM_UNITS),
            Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def _sample_with_temperature(probs: np.ndarray, temperature: float) -> int:
    probs = np.asarray(probs).astype("float64")
    probs = np.log(probs + 1e-10) / max(temperature, 1e-3)
    exp_probs = np.exp(probs)
    probs = exp_probs / np.sum(exp_probs)
    return int(np.random.choice(len(probs), p=probs))


def predict_next_word(model, tokenizer, seed_text: str, temperature: float = 1.0) -> str:
    seq = tokenizer.texts_to_sequences([seed_text])[0]
    seq = pad_sequences([seq], maxlen=MAX_SEQUENCE_LEN - 1, padding="pre")
    probs = model.predict(seq, verbose=0)[0]
    predicted_id = _sample_with_temperature(probs, temperature)
    return tokenizer.index_word.get(predicted_id, "<unk>")
