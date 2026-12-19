# SPDX-License-Identifier: MIT
# Copyright (c) 2026 hfgong
"""Haitsma-Kalker style audio fingerprinting: tell re-encodes of the same audio from different mixes."""
from .fingerprint import (
    Fingerprint,
    bit_error_rate,
    fingerprint_file,
    fingerprint_samples,
    group_by_audio,
    load_audio,
    same_audio,
)

__all__ = [
    "Fingerprint",
    "bit_error_rate",
    "fingerprint_file",
    "fingerprint_samples",
    "group_by_audio",
    "load_audio",
    "same_audio",
]
__version__ = "0.1.0"
