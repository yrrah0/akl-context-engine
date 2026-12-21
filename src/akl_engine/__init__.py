"""AKL Context Engine — Tokenizer-aligned inter-agent knowledge language & folder subengines.

Zero external runtime dependencies (Python 3.10+ stdlib).
"""

from akl_engine.codec import (
    AKL_PROMPT_CHEATSHEET,
    AKLValidationError,
    apply_patch,
    decode_akl,
    encode_akl,
    validate_akl,
)
from akl_engine.gateway import discover_subengines, dispatch
from akl_engine.store import AKLStoreError, AKLStoreV2, make_hash_id, merge_concurrent_stores

__version__ = "0.3.0"

__all__ = [
    "AKL_PROMPT_CHEATSHEET",
    "AKLStoreError",
    "AKLStoreV2",
    "AKLValidationError",
    "apply_patch",
    "decode_akl",
    "discover_subengines",
    "dispatch",
    "encode_akl",
    "make_hash_id",
    "merge_concurrent_stores",
    "validate_akl",
]
