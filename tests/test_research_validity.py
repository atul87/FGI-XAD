"""Regression tests for the Research Validity v1 protocol boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import CICIDSLoader
from src.data.preprocessing import Preprocessor
from src.data.research_validity import ResearchValidityError, validate_research_gate


@pytest.mark.unit
def test_cicids_loader_retains_per_row_provenance(tmp_path):
    for name in ("Monday.csv", "Tuesday.csv", "Wednesday.csv"):
        pd.DataFrame({
            " Flow Duration": [1, 2], " Total Fwd Packets": [3, 4],
            " Total Backward Packets": [5, 6], " Label": ["BENIGN", "DoS"],
        }).to_csv(tmp_path / name, index=False)
    frame = CICIDSLoader(tmp_path).load()
    assert {"__source_file", "__source_day", "__original_row_id"}.issubset(frame.columns)
    assert set(frame["__source_day"]) == {"Monday", "Tuesday", "Wednesday"}


@pytest.mark.unit
def test_group_held_out_split_has_no_group_overlap():
    rows = []
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        for row in range(10):
            rows.append({
                "f1": row, "f2": row + 1, "Label": "BENIGN" if row % 2 else "DoS",
                "__source_day": day, "__source_file": f"{day}.csv", "__original_row_id": row,
            })
    prep = Preprocessor()
    prep.fit_transform(pd.DataFrame(rows), split_protocol="group_held_out", seed=42)
    manifest = prep.last_split_manifest
    assert manifest["indices_disjoint"]
    assert manifest["groups_disjoint"]
    assert not set(manifest["train_groups"]) & set(manifest["server_test_groups"])


@pytest.mark.unit
def test_research_gate_rejects_synthetic_data():
    with pytest.raises(ResearchValidityError, match="synthetic"):
        validate_research_gate(
            dataset="synthetic",
            split_manifest={"groups_disjoint": True, "indices_disjoint": True},
            client_train_indices=[np.array([0, 1])],
        )
