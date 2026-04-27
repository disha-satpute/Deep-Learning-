import argparse

import joblib
from tensorflow.keras.callbacks import EarlyStopping

from .config import ARTIFACTS_DIR, METADATA_PATH, MODEL_PATH, RAW_TEXT_PATH, TOKENIZER_PATH
from .data import build_tokenizer, create_training_data, load_text, normalize_text
from .model import build_lstm_model


def train(epochs: int = 20, batch_size: int = 64) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    text = normalize_text(load_text(RAW_TEXT_PATH))
    tokenizer = build_tokenizer(text)

    X, y = create_training_data(tokenizer, text)
    vocab_size = len(tokenizer.word_index) + 1

    model = build_lstm_model(vocab_size)
    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(
        X,
        y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1,
    )

    model.save(MODEL_PATH)
    joblib.dump(tokenizer, TOKENIZER_PATH)
    metadata = {
        "vocab_size": vocab_size,
        "train_samples": int(X.shape[0]),
        "max_sequence_len": X.shape[1] + 1,
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
    }
    joblib.dump(metadata, METADATA_PATH)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM next-word predictor.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    output = train(epochs=args.epochs, batch_size=args.batch_size)
    print(output)
