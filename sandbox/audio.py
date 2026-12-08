"""Deterministic formant speech synthesis and 16-bit PCM WAV I/O.

The sandbox has no TTS dependency, so every "recording" is a seeded
formant-synthesized utterance: a sawtooth glottal source plus three
cascaded band-pass formant resonators.  Vowels are distinguished by
their F1/F2/F3 targets, which the feature extractor can recover.
"""

from __future__ import annotations

import math
import struct
import wave
from typing import Sequence

from .config import SAMPLE_RATE

# Formant targets (Hz) for the five practiced vowels: (F1, F2, F3, BW1, BW2, BW3)
FORMANTS = {
    "a": (730.0, 1090.0, 2440.0, 90.0, 130.0, 220.0),
    "o": (570.0, 840.0, 2410.0, 80.0, 110.0, 200.0),
    "e": (530.0, 1840.0, 2480.0, 80.0, 140.0, 220.0),
    "i": (270.0, 2290.0, 3010.0, 70.0, 150.0, 260.0),
    "u": (300.0, 870.0, 2240.0, 70.0, 100.0, 200.0),
}

# Neutral schwa-like target for unstressed context syllables.
SCHWA = (500.0, 1500.0, 2500.0, 90.0, 140.0, 220.0)


class Lcg:
    """Small deterministic integer RNG (Numerical Recipes constants)."""

    __slots__ = ("state",)

    def __init__(self, seed: int):
        self.state = int(seed) & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * (self.next_u32() / 0x100000000)


def write_wav(path: str, samples: Sequence[float], sr: int = SAMPLE_RATE) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for s in samples:
            v = int(max(-1.0, min(1.0, s)) * 32767.0)
            frames += struct.pack("<h", v)
        wf.writeframes(bytes(frames))


def read_wav(path: str) -> tuple[int, list[float]]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
        width = wf.getsampwidth()
        ch = wf.getnchannels()
    if width == 2:
        vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
        if ch == 2:
            vals = vals[::2]
        return sr, [v / 32768.0 for v in vals]
    if width == 1:
        vals = list(raw)
        return sr, [(v - 128) / 128.0 for v in vals]
    raise ValueError(f"unsupported sample width {width}")


def _resonator_coeffs(freq: float, bw: float, sr: int) -> tuple[float, float]:
    r = math.exp(-math.pi * bw / sr)
    theta = 2.0 * math.pi * freq / sr
    return 2.0 * r * math.cos(theta), -(r * r)


def render_syllable(
    vowel: str | None,
    duration: float,
    f0_start: float,
    f0_end: float,
    gain: float,
    rng: Lcg,
    sr: int = SAMPLE_RATE,
) -> list[float]:
    """Render one syllable; vowel=None uses the neutral schwa target."""
    f1, f2, f3, b1, b2, b3 = FORMANTS[vowel] if vowel is not None else SCHWA
    # Per-utterance formant/f0 jitter keeps variants acoustically distinct.
    j1 = rng.uniform(0.96, 1.04)
    j2 = rng.uniform(0.97, 1.03)
    j3 = rng.uniform(0.98, 1.02)
    c1a, c1b = _resonator_coeffs(f1 * j1, b1, sr)
    c2a, c2b = _resonator_coeffs(f2 * j2, b2, sr)
    c3a, c3b = _resonator_coeffs(f3 * j3, b3, sr)
    asp = rng.uniform(0.01, 0.04)

    n = max(16, int(duration * sr))
    attack = max(1, int(0.025 * sr))
    release = max(1, int(0.05 * sr))
    out = [0.0] * n
    ph = 0.0
    y1p1 = y1p2 = y2p1 = y2p2 = y3p1 = y3p2 = 0.0
    noise_state = rng.next_u32()
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        f0 = f0_start + (f0_end - f0_start) * t
        ph += f0 / sr
        if ph >= 1.0:
            ph -= 1.0
        source = 2.0 * ph - 1.0  # sawtooth glottal source
        noise_state = (1664525 * noise_state + 1013904223) & 0xFFFFFFFF
        noise = (noise_state / 0x100000000) * 2.0 - 1.0
        env = 1.0
        if i < attack:
            env = i / attack
        elif i > n - release:
            env = max(0.0, (n - i) / release)
        x = (source + asp * noise) * env * gain

        y1 = x + c1a * y1p1 + c1b * y1p2
        y1p2, y1p1 = y1p1, y1
        y2 = y1 + c2a * y2p1 + c2b * y2p2
        y2p2, y2p1 = y2p1, y2
        y3 = y2 + c3a * y3p1 + c3b * y3p2
        y3p2, y3p1 = y3p1, y3
        out[i] = y3
    return out


def render_sentence(
    syllables: Sequence[tuple[str | None, float, float]],
    seed: int,
    sr: int = SAMPLE_RATE,
) -> list[float]:
    """Render a sentence from syllable events.

    Each event is ``(vowel_key_or_None, duration_sec, stress_gain)``.
    The caller places the practiced target vowel as the longest/loudest
    stressed syllable.  A short leading/trailing silence is added.
    """
    rng = Lcg(seed)
    speaker_f0 = rng.uniform(108.0, 150.0)
    parts: list[list[float]] = []
    gap = int(0.045 * sr)
    for idx, (vowel, dur, stress) in enumerate(syllables):
        f0_lo = speaker_f0 * rng.uniform(0.94, 1.02) + stress * 18.0
        f0_hi = speaker_f0 * rng.uniform(0.90, 1.0) + stress * 10.0
        seg = render_syllable(vowel, dur, f0_lo, f0_hi, 0.55 + 0.55 * stress, rng, sr)
        parts.append(seg)
        if idx < len(syllables) - 1:
            parts.append([0.0] * gap)
    lead = [0.0] * int(0.08 * sr)
    tail = [0.0] * int(0.12 * sr)
    samples = lead
    for p in parts:
        samples.extend(p)
    samples.extend(tail)

    # Peak-normalize so every recording has a consistent level.
    peak = 0.0
    for s in samples:
        a = abs(s)
        if a > peak:
            peak = a
    if peak > 1e-9:
        scale = 0.85 / peak
        samples = [math.tanh(s * scale * 1.2) for s in samples]
    return samples
