"""
src/data/loaders.py
─────────────────────────────────────────────────────────────────────────────
Raw dataset loaders for FGI-XAD.

Loaders return a single ``pd.DataFrame`` with the raw CSV content merged and
minimally sanitised (column-name stripping only — no numeric transformations,
so the preprocessing module can operate on clean but untouched data).

Classes
-------
CICIDSLoader
    Loads and merges all CICIDS-2017 weekly CSV files from a directory.

SWaTLoader
    Loads the SWaT dataset CSV.

WADILoader
    Loads the WADI dataset CSV (skips the multi-row header).

SyntheticLoader
    Generates a reproducible synthetic dataset for smoke-testing when real
    data is absent.  The synthetic data has the same column structure as
    CICIDS-2017 and contains both normal and simulated attack traffic.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── CICIDS-2017 ────────────────────────────────────────────────────────────────

# Canonical column names after stripping.  Used to verify that all weekly CSVs
# share the same schema before merging.
_CICIDS_REQUIRED_COLS = {
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Label",
}


class CICIDSLoader:
    """Load and merge the CICIDS-2017 weekly CSV files.

    The CICIDS-2017 dataset is distributed as ~7 individual CSV files
    (Monday–Friday, some days split across two files).  This loader:

    1. Globs for all ``*.csv`` files in ``raw_dir``.
    2. Reads each file, strips leading/trailing whitespace from column names.
    3. Concatenates all frames into one.
    4. Returns the merged DataFrame **without any numeric transformations**.

    Parameters
    ----------
    raw_dir:
        Directory containing the CICIDS-2017 CSV files.
    label_column:
        Name of the label column *after* stripping whitespace.
        Default matches the actual CICIDS-2017 column name.
    """

    def __init__(
        self,
        raw_dir: str | Path,
        label_column: str = "Label",
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.label_column = label_column
        self.loaded_files: list[Path] = []

    def load(self) -> pd.DataFrame:
        """Merge all CSV files in ``raw_dir`` into one DataFrame.

        Returns
        -------
        pd.DataFrame
            Merged raw data.  Column names are whitespace-stripped.

        Raises
        ------
        FileNotFoundError
            If ``raw_dir`` does not exist or contains no CSV files.
        ValueError
            If any CSV file has a schema incompatible with the others.
        """
        if not self.raw_dir.exists():
            self.raw_dir.mkdir(parents=True, exist_ok=True)

        zip_files = sorted(self.raw_dir.glob("*.zip"))
        if zip_files:
            import zipfile
            for zp in zip_files:
                log.info(f"Extracting {zp.name} to {self.raw_dir}...")
                with zipfile.ZipFile(zp, 'r') as zip_ref:
                    zip_ref.extractall(self.raw_dir)

        csv_files = sorted(self.raw_dir.glob("*.csv")) + sorted(self.raw_dir.glob("**/*.csv"))
        # Remove duplicates while preserving order
        seen = set()
        unique_csvs = []
        for cf in csv_files:
            if cf not in seen:
                seen.add(cf)
                unique_csvs.append(cf)
        csv_files = unique_csvs

        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {self.raw_dir}. "
                "Ensure MachineLearningCSV.zip or the 8 CICIDS-2017 CSV files are placed in that directory."
            )

        log.info("Loading CICIDS-2017", extra={"num_files": len(csv_files)})

        frames: list[pd.DataFrame] = []
        reference_cols: list[str] | None = None

        for csv_path in csv_files:
            log.debug("Reading CSV", extra={"file": csv_path.name})
            df = pd.read_csv(csv_path, low_memory=False)
            # Strip whitespace from column names (common CICIDS issue)
            df.columns = [c.strip() for c in df.columns]
            # Retain provenance until the split manifest has been persisted.
            # These columns are explicitly excluded from model features later.
            df["__source_file"] = csv_path.name
            df["__source_day"] = csv_path.stem
            df["__original_row_id"] = np.arange(len(df), dtype=np.int64)

            if reference_cols is None:
                reference_cols = list(df.columns)
            else:
                if list(df.columns) != reference_cols:
                    raise ValueError(
                        f"Column mismatch in {csv_path.name}. "
                        "All CICIDS CSV files must have identical schemas."
                    )

            log.info(
                "Loaded CSV",
                extra={"file": csv_path.name, "rows": len(df), "cols": len(df.columns)},
            )
            frames.append(df)

        self.loaded_files = csv_files

        merged = pd.concat(frames, ignore_index=True)
        log.info(
            "CICIDS-2017 merge complete",
            extra={
                "total_rows": len(merged),
                "columns": len(merged.columns),
                "label_distribution": merged[self.label_column].value_counts().to_dict()
                if self.label_column in merged.columns
                else "label_column_not_found",
            },
        )
        return merged


# ── SWaT ──────────────────────────────────────────────────────────────────────


class SWaTLoader:
    """Load the SWaT (Secure Water Treatment) dataset.

    SWaT is distributed as an Excel or CSV file from iTrust, SUTD.
    This loader expects a single CSV with sensor readings and a label column.

    Parameters
    ----------
    raw_dir:
        Directory containing the SWaT CSV file.
    file_pattern:
        Glob pattern to find the CSV.
    label_column:
        Label column name after stripping.
    """

    def __init__(
        self,
        raw_dir: str | Path,
        file_pattern: str = "*.csv",
        label_column: str = "Normal/Attack",
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.file_pattern = file_pattern
        self.label_column = label_column

    def load(self) -> pd.DataFrame:
        """Load SWaT dataset.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        FileNotFoundError
        """
        csv_files = sorted(self.raw_dir.glob(self.file_pattern))
        if not csv_files:
            raise FileNotFoundError(
                f"No SWaT CSV found in {self.raw_dir}. "
                "Download from iTrust (https://itrust.sutd.edu.sg/itrust-labs_datasets/)."
            )
        df = pd.read_csv(csv_files[0], low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        log.info("SWaT loaded", extra={"rows": len(df), "cols": len(df.columns)})
        return df


# ── WADI ──────────────────────────────────────────────────────────────────────


class WADILoader:
    """Load the WADI (Water Distribution) dataset.

    WADI CSV files often have a multi-row preamble and non-numeric header rows.
    This loader skips ``header_rows`` rows before reading the actual data.

    Parameters
    ----------
    raw_dir:
        Directory containing the WADI CSV file.
    file_pattern:
        Glob pattern for the CSV.
    label_column:
        Label column name after stripping.
    header_rows:
        Number of rows to skip at the top of the file (default 3 for WADI).
    """

    def __init__(
        self,
        raw_dir: str | Path,
        file_pattern: str = "*.csv",
        label_column: str = "Attack LABLE (1:No Attack, -1:Attack)",
        header_rows: int = 3,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.file_pattern = file_pattern
        self.label_column = label_column
        self.header_rows = header_rows

    def load(self) -> pd.DataFrame:
        """Load WADI dataset.

        Returns
        -------
        pd.DataFrame
        """
        csv_files = sorted(self.raw_dir.glob(self.file_pattern))
        if not csv_files:
            raise FileNotFoundError(
                f"No WADI CSV found in {self.raw_dir}. "
                "Download from iTrust (https://itrust.sutd.edu.sg/itrust-labs_datasets/)."
            )
        df = pd.read_csv(csv_files[0], low_memory=False, skiprows=self.header_rows)
        df.columns = [c.strip() for c in df.columns]
        log.info("WADI loaded", extra={"rows": len(df), "cols": len(df.columns)})
        return df


# ── Synthetic (smoke-test fallback) ────────────────────────────────────────────


class SyntheticLoader:
    """Generate reproducible synthetic traffic data for smoke testing.

    The synthetic dataset mimics the general structure of CICIDS-2017:
    - 30 numeric features representing network flow statistics
    - A ``Label`` column with binary labels (``"BENIGN"`` or ``"DoS"``)
    - Controlled class imbalance (default 80 % normal, 20 % attack)

    Normal and attack distributions are generated from different Gaussian
    distributions so that a classifier has a genuine signal to learn.

    Parameters
    ----------
    n_samples:
        Total number of rows.
    n_features:
        Number of numeric feature columns.
    attack_fraction:
        Proportion of rows labelled as attacks.
    seed:
        Random seed for reproducibility.
    attack_labels:
        List of attack type strings.  Rows are assigned attack labels
        uniformly at random when ``attack_fraction > 0``.
    """

    FEATURE_NAMES = [
        "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets",
        "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
        "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
        "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
        "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
        "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
        "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
        "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags",
    ]

    def __init__(
        self,
        n_samples: int = 10_000,
        n_features: int = 30,
        attack_fraction: float = 0.20,
        seed: int = 42,
        attack_labels: list[str] | None = None,
    ) -> None:
        self.n_samples = n_samples
        self.n_features = n_features
        self.attack_fraction = attack_fraction
        self.seed = seed
        self.attack_labels = attack_labels or ["DoS", "PortScan", "BruteForce", "Web Attack", "Infiltration"]

    def load(self) -> pd.DataFrame:
        """Generate and return the synthetic DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: feature columns + ``"Label"``
        """
        rng = np.random.default_rng(self.seed)

        n_attack = int(self.n_samples * self.attack_fraction)
        n_normal = self.n_samples - n_attack

        feature_cols = self.FEATURE_NAMES[: self.n_features]

        # Normal traffic: centred near 0, low variance
        normal_data = rng.normal(loc=0.0, scale=1.0, size=(n_normal, self.n_features))
        # Attack traffic: shifted mean to create separation
        attack_data = rng.normal(loc=2.5, scale=1.5, size=(n_attack, self.n_features))

        # Clip to non-negative (flow stats are non-negative)
        normal_data = np.clip(normal_data, 0, None)
        attack_data = np.clip(attack_data, 0, None)

        all_data = np.vstack([normal_data, attack_data])
        df = pd.DataFrame(all_data, columns=feature_cols)

        # Labels
        normal_labels = ["BENIGN"] * n_normal
        attack_label_arr = rng.choice(self.attack_labels, size=n_attack).tolist()
        df["Label"] = normal_labels + attack_label_arr

        # Shuffle
        df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

        log.info(
            "Synthetic dataset generated",
            extra={
                "n_samples": len(df),
                "n_features": self.n_features,
                "attack_fraction": self.attack_fraction,
                "label_distribution": df["Label"].value_counts().to_dict(),
            },
        )
        return df
