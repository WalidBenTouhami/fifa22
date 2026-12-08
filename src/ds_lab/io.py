"""Schema validation and SHA-256 verified dataset loading for DS_LAB."""

import hashlib
import hmac
import json
from io import BytesIO
from pathlib import Path
from typing import Sequence

import pandas as pd


def validate_schema(df: pd.DataFrame, required_columns: Sequence[str]) -> pd.DataFrame:
    """Validate that `df` is non-empty and contains all `required_columns`."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if not df.columns.is_unique or len(set(required_columns)) != len(required_columns):
        raise ValueError("Column names must be unique.")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[list(required_columns)]


def read_verified_bytes(path: Path | str, expected_sha256: str) -> bytes:
    """Read a file and verify its SHA-256 digest before parsing or deserialization."""
    payload = Path(path).read_bytes()
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected_sha256.lower()):
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}.")
    return payload


def read_source_csv(path: Path | str, registry: Path | str = "data_sources.json") -> pd.DataFrame:
    """Read only the approved CSV snapshot identified in the source registry."""
    sources = json.loads(Path(registry).read_text(encoding="utf-8"))
    digest = sources[Path(path).name]["sha256"]
    return pd.read_csv(BytesIO(read_verified_bytes(path, digest)))
