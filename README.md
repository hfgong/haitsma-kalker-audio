# haitsma-kalker-audio

A small audio fingerprint in the style of Haitsma & Kalker
(["A Highly Robust Audio Fingerprinting System"](https://ismir2002.ismir.net/proceedings/02-FP04-2.pdf), ISMIR 2002).
It tells **re-encodes of the same audio** apart from **different recordings or mixes**,
for example when deduplicating video exports that look identical but may carry a different soundtrack.

Needs Python 3.10+, NumPy, and `ffmpeg` on the `PATH` for reading files.

## How it works

1. Decode the audio to mono at 5512 Hz.
2. Cut it into frames of 2048 samples (~0.37 s), every 256 samples (~46 ms).
3. Split each frame's spectrum between 300 and 2000 Hz into 33 logarithmically spaced bands.
4. Each frame gives 32 bits, one per pair of neighbouring bands:

   `bit(n, m) = 1  if  (E(n,m) − E(n,m+1)) − (E(n−1,m) − E(n−1,m+1)) > 0`

   where `E(n, m)` is the energy of band `m` in frame `n`.
5. Two fingerprints are compared by **bit error rate (BER)**, the share of bits that differ,
   at the best alignment within ±2 s.

Because only the *sign* of an energy difference is kept, the bits survive volume changes,
re-encoding, resampling and mild EQ. Typical values:

| Pair | BER |
|---|---|
| Same audio, or only the volume changed | 0 |
| Same audio re-encoded (e.g. WAV vs 96 kbit/s MP3), or with light noise added | low, below 0.15 |
| Unrelated audio | about 0.5 |

The default "same audio" threshold is **0.15**. For borderline values, such as a
re-compressed copy versus a slightly different mix, prefer a lower threshold so that
doubtful pairs count as different.

Differences from the paper: the hop is 1/8 of a frame instead of 1/32 (faster, and plenty for
comparing whole files), and there is no lookup index, since this is meant for comparing a few
candidate files rather than searching a large database.

## Usage

```python
from hkaudio import fingerprint_file, bit_error_rate, group_by_audio

a = fingerprint_file("song.mp4")          # None if the file has no audible audio
b = fingerprint_file("song_upscaled.mp4")
print(bit_error_rate(a, b))               # 0 = identical audio, ~0.5 = unrelated

# complete linkage: a file joins a group only if it matches every member
groups = group_by_audio([a, b, fingerprint_file("song_new_mix.mp4")], threshold=0.15)
```

Fingerprints can be stored as hex with `fp.hex()` and restored with `Fingerprint.from_hex(s)`.

Command line:

```
pip install .
hkaudio compare a.mp4 b.mp4             # prints the BER
hkaudio group *.mp4 --threshold 0.15    # prints "group<TAB>file" lines
hkaudio fingerprint a.mp4               # prints the fingerprint as hex
```

## Tests

```
pip install pytest
pytest
```

The tests use synthetic chords, plus one round-trip through `ffmpeg` (WAV to MP3), which is skipped if `ffmpeg` is missing.

## License

MIT; see [LICENSE](LICENSE).
