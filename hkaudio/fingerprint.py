# SPDX-License-Identifier: MIT
# Copyright (c) 2026 hfgong
"""Haitsma-Kalker style audio fingerprint.

Reference: J. Haitsma and T. Kalker, "A Highly Robust Audio Fingerprinting System", ISMIR 2002.

Every frame of audio becomes 32 bits. For each frame the spectrum between 300 and 2000 Hz
is split into 33 logarithmically spaced bands, and bit m is

    F(n, m) = 1  if  (E(n, m) - E(n, m+1)) - (E(n-1, m) - E(n-1, m+1)) > 0  else 0

where E(n, m) is the energy of band m in frame n. The sign of this time/frequency energy
difference survives re-encoding, resampling, volume changes and mild EQ, but differs
between different recordings or mixes.

Two fingerprints are compared by bit error rate (BER): the fraction of differing bits,
at the best alignment within a small time offset. Identical audio gives BER 0, re-encodes
of the same audio give a low BER, and unrelated audio gives about 0.5.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 5512          # Hz; the band range 300-2000 Hz fits below Nyquist
FRAME = 2048                # samples, ~0.37 s as in the paper
HOP = 256                   # samples, ~46 ms (the paper uses 1/32 overlap; this is 1/8 for speed)
N_BANDS = 33                # 33 bands -> 32 bits per frame
F_LO, F_HI = 300.0, 2000.0

# precomputed: band edges (log spaced), FFT bin indices per band, analysis window, 8-bit popcount table
_EDGES = np.geomspace(F_LO, F_HI, N_BANDS + 1)
_BINS = np.fft.rfftfreq(FRAME, 1 / SAMPLE_RATE)
_BAND_IDX = [np.nonzero((_BINS >= lo) & (_BINS < hi))[0] for lo, hi in zip(_EDGES[:-1], _EDGES[1:])]
_WINDOW = np.hanning(FRAME).astype(np.float32)
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class Fingerprint:
    """Packed fingerprint: one row of 4 bytes (32 bits) per frame.

    Bits are packed MSB first, so bit 0 of a frame (the lowest band pair) is the top bit of byte 0.
    hex() / from_hex() store the rows back to back.
    """

    frames: np.ndarray  # shape (n_frames, 4), dtype uint8

    @property
    def seconds_per_frame(self) -> float:
        """Time step between consecutive frames (the STFT hop)."""
        return HOP / SAMPLE_RATE

    def __len__(self) -> int:
        return len(self.frames)

    def hex(self) -> str:
        return self.frames.tobytes().hex()

    @classmethod
    def from_hex(cls, s: str) -> "Fingerprint":
        return cls(np.frombuffer(bytes.fromhex(s), np.uint8).reshape(-1, 4).copy())


def load_audio(path: str, timeout: float = 900) -> np.ndarray:
    """Decode any file ffmpeg understands to mono float32 samples at SAMPLE_RATE.

    Samples stay in int16 scale (-32768..32767). A file without an audio stream, or one ffmpeg cannot
    read, gives an empty array (ffmpeg's exit status is deliberately not checked).
    """
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False,
    ).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)


def fingerprint_samples(x: np.ndarray, silence: float = 50.0) -> Fingerprint | None:
    """Fingerprint mono samples at SAMPLE_RATE (int16 scale). None if too short or silent.

    `silence` is a peak level in int16 units: audio whose peak stays below it counts as no audio.
    The result has one frame fewer than the STFT, because each bit compares a frame with the previous one.
    """
    x = np.asarray(x, dtype=np.float32)
    if len(x) < FRAME * 4 or np.abs(x).max() < silence:
        return None
    n = 1 + (len(x) - FRAME) // HOP
    energy = np.empty((n, N_BANDS), np.float32)
    for start in range(0, n, 4096):  # chunked STFT keeps memory bounded for long files
        # sample indices of each frame in this chunk: shape (frames, FRAME)
        idx = np.arange(start, min(n, start + 4096))[:, None] * HOP + np.arange(FRAME)
        power = np.abs(np.fft.rfft(x[idx] * _WINDOW, axis=1)) ** 2
        energy[start:start + len(idx)] = np.stack([power[:, b].sum(1) for b in _BAND_IDX], 1)
    d = energy[:, :-1] - energy[:, 1:]          # difference between neighbouring bands
    bits = (d[1:] - d[:-1]) > 0                 # ... and its change from the previous frame
    return Fingerprint(np.packbits(bits, axis=1))


def fingerprint_file(path: str) -> Fingerprint | None:
    """Fingerprint the audio track of an audio or video file. None if it has no audible audio."""
    return fingerprint_samples(load_audio(path))


def bit_error_rate(a: Fingerprint, b: Fingerprint, max_offset_s: float = 2.0, min_overlap: int = 100) -> float:
    """Lowest BER over all alignments of a and b within +-max_offset_s. 1.0 if they never overlap enough.

    A positive offset skips that many frames at the start of `a` (a has extra audio before b begins);
    a negative one skips frames at the start of `b`.
    Only the overlapping part is compared, and it must span at least `min_overlap` frames (~4.6 s by default),
    so a short clip that matches the start of a long file still scores low.
    """
    A, B = a.frames, b.frames
    max_off = int(round(max_offset_s * SAMPLE_RATE / HOP))
    best = 1.0
    for off in range(-max_off, max_off + 1):
        a2, b2 = (A[off:], B) if off >= 0 else (A, B[-off:])
        m = min(len(a2), len(b2))
        if m < min_overlap:
            continue
        best = min(best, _POPCOUNT[a2[:m] ^ b2[:m]].sum() / (m * 32))   # differing bits / compared bits
    return float(best)


def same_audio(a: Fingerprint, b: Fingerprint, threshold: float = 0.15, **kw) -> bool:
    """True if the best-alignment BER is at most `threshold`; extra arguments go to bit_error_rate."""
    return bit_error_rate(a, b, **kw) <= threshold


def group_by_audio(fps: list[Fingerprint | None], threshold: float = 0.15, **kw) -> list[list[int]]:
    """Complete-linkage grouping: an item joins a group only if it matches every member.

    Items without audio (None) only group with each other. Returns lists of indices into `fps`, in input
    order; the result can depend on that order when matches are not transitive (A~B, B~C, but A!~C).
    """
    groups: list[list[int]] = []
    cache: dict[tuple[int, int], bool] = {}

    def match(i: int, j: int) -> bool:
        if (i, j) not in cache:
            fa, fb = fps[i], fps[j]
            if fa is None or fb is None:
                cache[i, j] = fa is None and fb is None
            else:
                cache[i, j] = bit_error_rate(fa, fb, **kw) <= threshold
        return cache[i, j]

    for i in range(len(fps)):
        for g in groups:
            if all(match(k, i) for k in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups
