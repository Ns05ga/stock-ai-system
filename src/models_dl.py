"""
Deep Learning Models
AI-Based Stock Market Prediction & Portfolio Optimization System

Architectures:
1. LSTM
2. GRU
3. Bidirectional LSTM
4. Transformer

Features:
- Uses existing 60-day sequences
- Chronological train / validation / test data
- Early stopping
- Learning-rate reduction
- Saves trained models
- Saves loss curves
- Evaluates RMSE, MAE, MAPE, R2 and directional accuracy
- Selects best model using validation MAE
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    GRU,
    Dense,
    Dropout,
    Bidirectional,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Embedding,
    Add,
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

def load_config():
    config_path = ROOT_DIR / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ---------------------------------------------------------
# Load sequence data
# ---------------------------------------------------------

def load_ticker_data(ticker_dir):
    X_train = np.load(ticker_dir / "X_train.npy")
    y_train = np.load(ticker_dir / "y_train.npy")

    X_val = np.load(ticker_dir / "X_val.npy")
    y_val = np.load(ticker_dir / "y_val.npy")

    X_test = np.load(ticker_dir / "X_test.npy")
    y_test = np.load(ticker_dir / "y_test.npy")

    y_scaler = joblib.load(ticker_dir / "y_scaler.pkl")

    return (
        X_train.astype(np.float32),
        y_train.astype(np.float32),
        X_val.astype(np.float32),
        y_val.astype(np.float32),
        X_test.astype(np.float32),
        y_test.astype(np.float32),
        y_scaler,
    )


# ---------------------------------------------------------
# LSTM
# ---------------------------------------------------------

def build_lstm(input_shape):
    inputs = Input(shape=input_shape)

    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)

    x = LSTM(32)(x)
    x = Dropout(0.2)(x)

    x = Dense(16, activation="relu")(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs, name="LSTM")

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )

    return model


# ---------------------------------------------------------
# GRU
# ---------------------------------------------------------

def build_gru(input_shape):
    inputs = Input(shape=input_shape)

    x = GRU(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)

    x = GRU(32)(x)
    x = Dropout(0.2)(x)

    x = Dense(16, activation="relu")(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs, name="GRU")

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )

    return model


# ---------------------------------------------------------
# Bidirectional LSTM
# ---------------------------------------------------------

def build_bilstm(input_shape):
    inputs = Input(shape=input_shape)

    x = Bidirectional(
        LSTM(64, return_sequences=True)
    )(inputs)
    x = Dropout(0.2)(x)

    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.2)(x)

    x = Dense(16, activation="relu")(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs, name="BiLSTM")

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )

    return model


# ---------------------------------------------------------
# Transformer block
# ---------------------------------------------------------

def transformer_block(inputs, num_heads=4, key_dim=16):
    attention = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=0.1,
    )(inputs, inputs)

    x = Add()([inputs, attention])
    x = LayerNormalization()(x)

    feed_forward = Dense(128, activation="relu")(x)
    feed_forward = Dropout(0.1)(feed_forward)
    feed_forward = Dense(64)(feed_forward)

    x = Add()([x, feed_forward])
    x = LayerNormalization()(x)

    return x


# ---------------------------------------------------------
# Transformer
# ---------------------------------------------------------

def build_transformer(input_shape):
    sequence_length = input_shape[0]

    inputs = Input(shape=input_shape)

    # Project input features into a 64-dimensional embedding.
    x = Dense(64)(inputs)

    # Create learnable positional embeddings.
    positions = tf.range(
        start=0,
        limit=sequence_length,
        delta=1,
    )

    position_embedding = Embedding(
        input_dim=sequence_length,
        output_dim=64,
    )(positions)

    # IMPORTANT:
    # Embedding initially has shape (sequence_length, 64).
    # Expand axis 0 to obtain (1, sequence_length, 64),
    # which broadcasts correctly with x: (batch, sequence_length, 64).
    position_embedding = tf.keras.ops.expand_dims(
        position_embedding,
        axis=0,
    )

    x = Add()([x, position_embedding])

    x = transformer_block(
        x,
        num_heads=4,
        key_dim=16,
    )

    x = GlobalAveragePooling1D()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation="relu")(x)

    outputs = Dense(1)(x)

    model = Model(
        inputs,
        outputs,
        name="Transformer",
    )

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )

    return model


# ---------------------------------------------------------
# Model builders
# ---------------------------------------------------------

def get_model_builders():
    # Store functions instead of prebuilt models. This avoids
    # building all models before clear_session() is called.
    return {
        "LSTM": build_lstm,
        "GRU": build_gru,
        "BiLSTM": build_bilstm,
        "Transformer": build_transformer,
    }


# ---------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    nonzero = np.abs(actual) > 1e-8
    if nonzero.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    r2 = r2_score(actual, predicted)

    directional_accuracy = np.mean(
        np.sign(actual) == np.sign(predicted)
    ) * 100

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2,
        "Directional_Accuracy": directional_accuracy,
    }


# ---------------------------------------------------------
# Plot loss curves
# ---------------------------------------------------------

def save_loss_curve(history, ticker, model_name):
    plot_dir = REPORT_DIR / "learning_curves"
    plot_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.plot(
        history.history["loss"],
        label="Training Loss",
    )
    plt.plot(
        history.history["val_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"{ticker} - {model_name} Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = plot_dir / f"{ticker}_{model_name}_loss.png"
    plt.savefig(output_path, dpi=150)
    plt.close()


# ---------------------------------------------------------
# Train models for one ticker
# ---------------------------------------------------------

def train_ticker(ticker_dir):
    ticker = ticker_dir.name

    print("\n" + "=" * 60)
    print(f"DEEP LEARNING TRAINING: {ticker}")
    print("=" * 60)

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        y_scaler,
    ) = load_ticker_data(ticker_dir)

    input_shape = (
        X_train.shape[1],
        X_train.shape[2],
    )

    model_builders = get_model_builders()

    results = []
    best_model_name = None
    best_val_mae = float("inf")

    # Convert targets back to original return scale once.
    y_val_real = y_scaler.inverse_transform(
        y_val.reshape(-1, 1)
    ).flatten()

    y_test_real = y_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    for model_name, model_builder in model_builders.items():
        print(f"\nTraining {model_name}...")

        # Clear graph state before constructing each model.
        tf.keras.backend.clear_session()
        tf.random.set_seed(RANDOM_SEED)

        model = model_builder(input_shape)

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            shuffle=False,
            verbose=1,
        )

        # Validation predictions and validation MAE.
        val_predictions_scaled = model.predict(
            X_val,
            verbose=0,
        ).flatten()

        val_predictions = y_scaler.inverse_transform(
            val_predictions_scaled.reshape(-1, 1)
        ).flatten()

        val_mae = mean_absolute_error(
            y_val_real,
            val_predictions,
        )

        print(f"{model_name} Validation MAE: {val_mae:.6f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model_name = model_name

        # Test evaluation.
        test_predictions_scaled = model.predict(
            X_test,
            verbose=0,
        ).flatten()

        test_predictions = y_scaler.inverse_transform(
            test_predictions_scaled.reshape(-1, 1)
        ).flatten()

        metrics = calculate_metrics(
            y_test_real,
            test_predictions,
        )

        metrics["Ticker"] = ticker
        metrics["Model"] = model_name
        metrics["Validation_MAE"] = val_mae
        results.append(metrics)

        # Save trained model.
        model_path = ticker_dir / f"{model_name}.keras"
        model.save(model_path)

        # Save learning curve.
        save_loss_curve(
            history,
            ticker,
            model_name,
        )

        print(f"Saved model: {model_path}")

        # Release model resources before next architecture.
        del model
        del history
        tf.keras.backend.clear_session()

    # Save selected model name.
    best_model_file = ticker_dir / "best_dl_model_name.txt"
    with open(best_model_file, "w", encoding="utf-8") as file:
        file.write(best_model_name)

    print(f"\nBest DL model: {best_model_name}")
    print(f"Best validation MAE: {best_val_mae:.6f}")

    return results


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    if not MODELS_DIR.exists():
        print("Models directory not found. Run src/sequences.py first.")
        return

    ticker_dirs = [
        path
        for path in MODELS_DIR.iterdir()
        if path.is_dir()
        and (path / "X_train.npy").exists()
    ]

    if not ticker_dirs:
        print(
            "Sequence data not found. "
            "Run src/sequences.py first."
        )
        return

    all_results = []

    for ticker_dir in sorted(ticker_dirs):
        results = train_ticker(ticker_dir)
        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    output_file = REPORT_DIR / "deep_learning_results.csv"
    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("DEEP LEARNING MODEL COMPARISON")
    print("=" * 60)

    display_columns = [
        "Ticker",
        "Model",
        "RMSE",
        "MAE",
        "R2",
        "Directional_Accuracy",
    ]

    print(results_df[display_columns].to_string(index=False))
    print(f"\nResults saved to: {output_file}")
    print("\nDeep learning training completed.")


if __name__ == "__main__":
    main()
