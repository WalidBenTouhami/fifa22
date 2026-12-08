"""Backward-compatible facade re-exporting DS_LAB pipeline utilities.

New code can import directly from `src.ds_lab` or its cohesive submodules:
`io`, `preprocessing`, `metrics`, `artifacts`, and `projects`.
"""

from src.ds_lab.artifacts import (
    load_and_verify_artifact,
    save_artifact,
    write_verified_artifact,
)
from src.ds_lab.io import (
    read_source_csv,
    read_verified_bytes,
    validate_schema,
)
from src.ds_lab.metrics import (
    evaluate_classifier,
    evaluate_clustering,
    evaluate_regressor,
    kmeans_from_scratch,
)
from src.ds_lab.preprocessing import (
    CategoryMedianRegressor,
    build_preprocessing,
    normalize_categorical,
)
from src.ds_lab.projects import (
    SUB_PROJECTS,
    SubProject,
    get_sub_project,
)

__all__ = [
    "CategoryMedianRegressor",
    "SUB_PROJECTS",
    "SubProject",
    "build_preprocessing",
    "evaluate_classifier",
    "evaluate_clustering",
    "evaluate_regressor",
    "get_sub_project",
    "kmeans_from_scratch",
    "load_and_verify_artifact",
    "normalize_categorical",
    "read_source_csv",
    "read_verified_bytes",
    "save_artifact",
    "validate_schema",
    "write_verified_artifact",
]
