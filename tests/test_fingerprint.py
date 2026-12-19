# SPDX-License-Identifier: MIT
# Copyright (c) 2026 hfgong
"""Tests on synthetic audio; one test also round-trips through ffmpeg (WAV -> MP3)."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from hkaudio import Fingerprint, bit_error_rate, fingerprint_file, fingerprint_samples, group_by_audio
from hkaudio.fingerprint import HOP, SAMPLE_RATE


def music(seed: int, seconds: float = 20.0, notes: int = 6) -> np.ndarray:
    """A deterministic 'song': a random chord every 0.25 s, in int16 scale.

    Chords keep energy in most of the 33 bands, like real music. A single sine leaves
    bands nearly empty, and their bits then flip on the slightest noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = np.zeros_like(t)
    for start in np.arange(0, seconds, 0.25):
        env = np.exp(-6 * np.clip(t - start, 0, None)) * (t >= start)
        for f in rng.uniform(250, 2200, notes):
            x += env * np.sin(2 * np.pi * f * t)
    return (x / np.abs(x).max() * 12000).astype(np.float32)


def test_identical_is_zero():
    fp = fingerprint_samples(music(1))
    assert bit_error_rate(fp, fp) == 0.0


def test_volume_change_is_ignored():
    x = music(1)
    assert bit_error_rate(fingerprint_samples(x), fingerprint_samples(0.5 * x)) == 0.0


def test_added_noise_stays_low():
    x = music(1)
    noisy = 0.5 * x + np.random.default_rng(9).normal(0, 100, len(x)).astype(np.float32)
    assert bit_error_rate(fingerprint_samples(x), fingerprint_samples(noisy)) < 0.15


def test_different_audio_is_near_half():
    ber = bit_error_rate(fingerprint_samples(music(1)), fingerprint_samples(music(2)))
    assert 0.35 < ber < 0.65


def test_offset_is_found():
    x = music(1)
    shift = 10 * HOP  # ~0.46 s, a whole number of frames
    a, b = fingerprint_samples(x[shift:]), fingerprint_samples(x)
    assert bit_error_rate(a, b) == 0.0
    assert bit_error_rate(a, b, max_offset_s=0.0) > 0.3


def test_silence_has_no_fingerprint():
    assert fingerprint_samples(np.zeros(SAMPLE_RATE * 10, np.float32)) is None
    assert fingerprint_samples(np.ones(100, np.float32) * 1000) is None


def test_hex_roundtrip():
    fp = fingerprint_samples(music(3))
    assert np.array_equal(Fingerprint.from_hex(fp.hex()).frames, fp.frames)


def test_group_by_audio_is_complete_linkage():
    x1, x2 = music(1), music(2)
    fps = [fingerprint_samples(x1), fingerprint_samples(x2), fingerprint_samples(0.7 * x1), None, None]
    assert group_by_audio(fps) == [[0, 2], [1], [3, 4]]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_reencoded_file_matches(tmp_path):
    x = music(4).astype(np.int16)
    raw = tmp_path / "a.raw"; raw.write_bytes(x.tobytes())
    wav, mp3 = str(tmp_path / "a.wav"), str(tmp_path / "a.mp3")
    common = ["ffmpeg", "-nostdin", "-v", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", str(raw)]
    subprocess.run(common + [wav], check=True)
    subprocess.run(common + ["-ar", "44100", "-b:a", "96k", mp3], check=True)
    assert os.path.getsize(mp3) > 0
    assert bit_error_rate(fingerprint_file(wav), fingerprint_file(mp3)) < 0.15
