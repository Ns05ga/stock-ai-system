
"""
Create chronological train, validation, and test sequences for stock prediction.

- Loads engineered feature parquet files from data/processed/
- Uses next-day daily return (ret1) as the prediction target
- Selects numeric features only (excludes ticker/date/text columns)
- Splits data chronologically into 70% train, 15% validation, 15% test
- Fits input and target scalers only on training data
- Creates 60-day sequences independently within each split
- Saves arrays and scalers under models/<TICKER>/
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yaml

from sklearn.preprocessing import StandardScaler
import joblib


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
CONFIG_PATH = ROOT_DIR / "config.yaml"

TARGET_COL = "ret1"


def load_config():
    """Load project configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


# ---------------------------------------------------------
# Sequence creation
# ---------------------------------------------------------

def make_sequences(X, y, sequence_length):
    """
    Convert feature rows into rolling sequences.

    X[i : i + sequence_length] predicts y[i + sequence_length].

    Returns:
        X_seq: (number_of_sequences, sequence_length, number_of_features)
        y_seq: (number_of_sequences,)
    """

    X_sequences = []
    y_sequences = []

    if len(X) <= sequence_length:
        return (
            np.empty((0, sequence_length, X.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    for i in range(len(X) - sequence_length):
        X_sequences.append(X[i:i + sequence_length])
        y_sequences.append(y[i + sequence_length])

    return (
        np.asarray(X_sequences, dtype=np.float32),
        np.asarray(y_sequences, dtype=np.float32),
    )


# ---------------------------------------------------------
# Process one ticker
# ---------------------------------------------------------

def process_ticker(file_path, config):
    """Prepare and save sequences for one stock."""

    print(f"\nProcessing: {file_path.name}")

    df = pd.read_parquet(file_path)

    if df.empty:
        print(f"Skipping {file_path.name}: dataset is empty.")
        return

    # -----------------------------------------------------
    # Identify ticker
    # -----------------------------------------------------

    if "ticker" in df.columns:
        ticker = str(df["ticker"].iloc[0]).upper()
    else:
        ticker = file_path.name.replace("_features.parquet", "").upper()

    output_dir = MODELS_DIR / ticker
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Sort chronologically
    # -----------------------------------------------------

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date")

    elif isinstance(df.index, pd.DatetimeIndex):
        df = df.sort_index()

    df = df.reset_index(drop=True)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # -----------------------------------------------------
    # Validate target
    # -----------------------------------------------------

    if TARGET_COL not in df.columns:
        print(
            f"Skipping {ticker}: target column "
            f"'{TARGET_COL}' not found."
        )
        return

    # -----------------------------------------------------
    # Select numeric features only
    # -----------------------------------------------------

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # Remove target from features to prevent target leakage
    feature_cols = [
        col for col in numeric_cols
        if col != TARGET_COL
    ]

    # Remove any unwanted identifier columns if numeric
    excluded_cols = [
        "ticker",
        "symbol",
    ]

    feature_cols = [
        col for col in feature_cols
        if col.lower() not in excluded_cols
    ]

    if not feature_cols:
        print(f"Skipping {ticker}: no numeric feature columns found.")
        return

    # -----------------------------------------------------
    # Build X and y
    # -----------------------------------------------------

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    # Convert everything to numeric safely
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    # Replace infinity with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    y = y.replace([np.inf, -np.inf], np.nan)

    # Drop rows with missing values
    valid_rows = X.notna().all(axis=1) & y.notna()

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    if len(X) < 100:
        print(
            f"Skipping {ticker}: only {len(X)} valid rows remain."
        )
        return

    # -----------------------------------------------------
    # Chronological 70 / 15 / 15 split
    # -----------------------------------------------------

    train_ratio = config["split"]["train"]
    validation_ratio = config["split"]["validation"]
    test_ratio = config["split"]["test"]

    total_ratio = train_ratio + validation_ratio + test_ratio

    if not np.isclose(total_ratio, 1.0):
        raise ValueError(
            "Train, validation, and test ratios must sum to 1.0."
        )

    total_rows = len(X)

    train_end = int(total_rows * train_ratio)
    validation_end = int(
        total_rows * (train_ratio + validation_ratio)
    )

    X_train_raw = X.iloc[:train_end].to_numpy(dtype=np.float64)
    y_train_raw = y.iloc[:train_end].to_numpy(dtype=np.float64)

    X_val_raw = X.iloc[train_end:validation_end].to_numpy(
        dtype=np.float64
    )
    y_val_raw = y.iloc[train_end:validation_end].to_numpy(
        dtype=np.float64
    )

    X_test_raw = X.iloc[validation_end:].to_numpy(dtype=np.float64)
    y_test_raw = y.iloc[validation_end:].to_numpy(dtype=np.float64)

    # -----------------------------------------------------
    # Scale features using training data only
    # -----------------------------------------------------

    x_scaler = StandardScaler()

    X_train = x_scaler.fit_transform(X_train_raw)

    X_val = x_scaler.transform(X_val_raw)

    X_test = x_scaler.transform(X_test_raw)

    # -----------------------------------------------------
    # Scale target using training data only
    # -----------------------------------------------------

    y_scaler = StandardScaler()

    y_train = y_scaler.fit_transform(
        y_train_raw.reshape(-1, 1)
    ).flatten()

    y_val = y_scaler.transform(
        y_val_raw.reshape(-1, 1)
    ).flatten()

    y_test = y_scaler.transform(
        y_test_raw.reshape(-1, 1)
    ).flatten()

    # -----------------------------------------------------
    # Create sequences
    # -----------------------------------------------------

    sequence_length = config["features"]["sequence_length"]

    X_train_seq, y_train_seq = make_sequences(
        X_train,
        y_train,
        sequence_length
    )

    X_val_seq, y_val_seq = make_sequences(
        X_val,
        y_val,
        sequence_length
    )

    X_test_seq, y_test_seq = make_sequences(
        X_test,
        y_test,
        sequence_length
    )

    # -----------------------------------------------------
    # Validate outputs
    # -----------------------------------------------------

    if len(X_train_seq) == 0:
        print(f"Skipping {ticker}: insufficient training sequences.")
        return

    if len(X_val_seq) == 0:
        print(f"Skipping {ticker}: insufficient validation sequences.")
        return

    if len(X_test_seq) == 0:
        print(f"Skipping {ticker}: insufficient test sequences.")
        return

    # -----------------------------------------------------
    # Save arrays
    # -----------------------------------------------------

    np.save(output_dir / "X_train.npy", X_train_seq)
    np.save(output_dir / "y_train.npy", y_train_seq)

    np.save(output_dir / "X_val.npy", X_val_seq)
    np.save(output_dir / "y_val.npy", y_val_seq)

    np.save(output_dir / "X_test.npy", X_test_seq)
    np.save(output_dir / "y_test.npy", y_test_seq)

    # -----------------------------------------------------
    # Save scalers
    # -----------------------------------------------------

    joblib.dump(
        x_scaler,
        output_dir / "x_scaler.pkl"
    )

    joblib.dump(
        y_scaler,
        output_dir / "y_scaler.pkl"
    )

    # -----------------------------------------------------
    # Save feature names
    # -----------------------------------------------------

    pd.DataFrame({
        "feature_name": feature_cols
    }).to_csv(
        output_dir / "feature_names.csv",
        index=False
    )

    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print(f"Ticker: {ticker}")
    print(f"Original valid rows: {total_rows}")
    print(f"Features: {len(feature_cols)}")
    print(f"Sequence length: {sequence_length}")

    print(f"Train sequences: {X_train_seq.shape}")
    print(f"Validation sequences: {X_val_seq.shape}")
    print(f"Test sequences: {X_test_seq.shape}")

    print(f"Saved to: {output_dir}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    config = load_config()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feature_files = list(
        PROCESSED_DIR.glob("*_features.parquet")
    )

    if not feature_files:
        print(
            "No feature files found in data/processed/. "
            "Run src/features.py first."
        )
        return

    print("=" * 60)
    print("STOCK MARKET TIME-SERIES SEQUENCE GENERATION")
    print("=" * 60)

    for file_path in sorted(feature_files):
        try:
            process_ticker(file_path, config)

        except Exception as error:
            warnings.warn(
                f"Failed to process {file_path.name}: {error}"
            )
            raise

    print("\nSequence generation completed.")


if __name__ == "__main__":
    main()
