"""Simple schema validator and 8-row synthetic fixture for R33-T001."""

from .fixture import (
    DATASET_METADATA,
    FIXED_SEED,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
    build_stratified_split,
)
from .validator import (
    ALLOWED_LABELS,
    REQUIRED_FIELDS,
    validate_records,
    validate_tensor_batch,
)

__all__ = [
    "ALLOWED_LABELS",
    "DATASET_METADATA",
    "FIXED_SEED",
    "FIXED_STRATIFIED_SPLIT",
    "REQUIRED_FIELDS",
    "SYNTHETIC_FIXTURE",
    "build_stratified_split",
    "validate_records",
    "validate_tensor_batch",
]
