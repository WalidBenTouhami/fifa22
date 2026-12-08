"""Atomic artifact serialization and SHA-256 verified loading for DS_LAB."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.ds_lab.io import read_verified_bytes, validate_schema


def save_artifact(
    model: Any,
    features: Sequence[str],
    target: str | None,
    artifact_path: Path | str,
    *,
    decision: dict[str, Any] | None = None,
    label_mapping: dict[int, int] | None = None,
) -> Path:
    """Persist a trained pipeline and its schema metadata."""
    write_verified_artifact(
        model,
        features,
        target,
        artifact_path,
        decision=decision,
        label_mapping=label_mapping,
    )
    return Path(artifact_path)


def write_verified_artifact(
    model: Any,
    features: Sequence[str],
    target: str | None,
    artifact_path: Path | str,
    *,
    decision: dict[str, Any] | None = None,
    label_mapping: dict[int, int] | None = None,
) -> str:
    """Write an artifact atomically and return the digest of the serialized bytes."""
    import joblib

    path = Path(artifact_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"pipeline": model, "features": list(features), "target": target}
    if decision is not None:
        artifact["decision"] = decision
    if label_mapping is not None:
        artifact["label_mapping"] = label_mapping
    with BytesIO() as buffer:
        joblib.dump(artifact, buffer)
        payload = buffer.getvalue()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        staging.write_bytes(payload)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def load_and_verify_artifact(
    artifact_path: Path | str,
    example_df: pd.DataFrame,
    reference_model: Any | None = None,
    *,
    expected_sha256: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Load the exact bytes whose digest came from a trusted release source."""
    import joblib

    payload = read_verified_bytes(artifact_path, expected_sha256)
    restored = joblib.load(BytesIO(payload))
    sample = validate_schema(example_df, restored["features"])
    pipeline = restored["pipeline"]
    decision = restored.get("decision")
    if decision is None:
        prediction = pipeline.predict(sample)
    else:
        classes = np.asarray(pipeline.classes_)
        positive = decision["positive_class"]
        if len(classes) != 2 or not 0 <= decision["threshold"] <= 1:
            raise ValueError("A decision threshold requires a binary classifier and a threshold in [0, 1].")
        positive_index = classes.tolist().index(positive)
        negative = classes[1 - positive_index]
        scores = pipeline.predict_proba(sample)[:, positive_index]
        prediction = np.where(scores >= decision["threshold"], positive, negative)
    mapping = restored.get("label_mapping")
    if mapping is not None:
        prediction = np.array([mapping[int(label)] for label in prediction])
    if reference_model is not None:
        np.testing.assert_allclose(prediction, reference_model.predict(sample))
    return restored, prediction
