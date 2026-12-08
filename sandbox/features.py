"""Acoustic feature extraction: exactly FEATURE_DIM (195) floats per recording.

Blocks (fixed order):
  0..119   40 mel log-energy bands: mean / std / second-half delta
  120..167 24 coarse spectral bands: mean / std
  168..179 12 formant descriptors (F1/F2/F3, logs, ratios, prominence)
  180..194 15 prosody / waveform descriptors
"""

from __future__ import annotations

import math
from typing import Sequence

from .config import (
    FEATURE_DIM,
    FFT_SIZE,
    FRAME_HOP,
    FRAME_LEN,
    N_COARSE_BANDS,
    N_MEL_BANDS,
    SAMPLE_RATE,
)

_BIN_HZ = SAMPLE_RATE / FFT_SIZE
_N_BINS = FFT_SIZE // 2 + 1  # 129


def _hz_to_mel(f: float) -> float:
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _build_mel_weights() -> list[list[float]]:
    f_min, f_max = 80.0, SAMPLE_RATE / 2.0
    m_min, m_max = _hz_to_mel(f_min), _hz_to_mel(f_max)
    centers_m = [m_min + (m_max - m_min) * i / (N_MEL_BANDS + 1)
                 for i in range(1, N_MEL_BANDS + 1)]
    centers_hz = [_mel_to_hz(m) for m in centers_m]
    bin_of = [c / _BIN_HZ for c in centers_hz]
    weights = [[0.0] * _N_BINS for _ in range(N_MEL_BANDS)]
    for b in range(N_MEL_BANDS):
        left = bin_of[b - 1] if b > 0 else 0.0
        center = bin_of[b]
        right = bin_of[b + 1] if b + 1 < N_MEL_BANDS else float(_N_BINS - 1)
        for k in range(_N_BINS):
            if left <= k <= center and center > left:
                weights[b][k] = (k - left) / (center - left)
            elif center < k <= right and right > center:
                weights[b][k] = (right - k) / (right - center)
    return weights


_MEL_WEIGHTS = _build_mel_weights()

# Contiguous coarse band groupings over FFT bins 1..128.
_COARSE_GROUPS: list[tuple[int, int]] = []
for _b in range(N_COARSE_BANDS):
    lo = 1 + int(round(_b * 128 / N_COARSE_BANDS))
    hi = 1 + int(round((_b + 1) * 128 / N_COARSE_BANDS))
    _COARSE_GROUPS.append((lo, max(lo + 1, hi)))


def _fft_magnitudes(frame: Sequence[float]) -> list[float]:
    """In-place iterative radix-2 FFT; return magnitudes for bins 0..N/2."""
    n = FFT_SIZE
    re = [0.0] * n
    im = [0.0] * n
    for i, v in enumerate(frame):
        re[i] = v
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wr, wi = math.cos(ang), math.sin(ang)
        half = length >> 1
        for start in range(0, n, length):
            cwr, cwi = 1.0, 0.0
            end = start + half
            for k in range(start, end):
                b = k + half
                tr = re[b] * cwr - im[b] * cwi
                ti = re[b] * cwi + im[b] * cwr
                re[b] = re[k] - tr
                im[b] = im[k] - ti
                re[k] += tr
                im[k] += ti
                nwr = cwr * wr - cwi * wi
                cwi = cwr * wi + cwi * wr
                cwr = nwr
        length <<= 1
    return [math.hypot(re[k], im[k]) for k in range(_N_BINS)]


def _frame_iter(samples: Sequence[float]):
    n = len(samples)
    window = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (FRAME_LEN - 1))
              for i in range(FRAME_LEN)]
    # Pre-emphasis state.
    prev = 0.0
    start = 0
    while start + FRAME_LEN <= n:
        frame = [0.0] * FRAME_LEN
        zcr = 0.0
        rms_acc = 0.0
        for i in range(FRAME_LEN):
            x = samples[start + i]
            xe = x - 0.97 * prev
            prev = x
            wv = xe * window[i]
            frame[i] = wv
            rms_acc += xe * xe
            if i > 0 and ((xe >= 0) != (frame[i - 1] >= 0)):
                zcr += 1.0
        yield frame, math.sqrt(rms_acc / FRAME_LEN), zcr / FRAME_LEN
        start += FRAME_HOP


def _smooth(values: Sequence[float], radius: int = 1) -> list[float]:
    out = [0.0] * len(values)
    for i in range(len(values)):
        lo = max(0, i - radius)
        hi = min(len(values), i + radius + 1)
        out[i] = sum(values[lo:hi]) / (hi - lo)
    return out


def _peak_formants(avg_log_spec: Sequence[float]) -> tuple[list[float], list[float]]:
    spec = _smooth(avg_log_spec, 1)

    def refine(best: int) -> float:
        if 0 < best < _N_BINS - 1:
            y0, y1, y2 = spec[best - 1], spec[best], spec[best + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-1.0, min(1.0, delta))
            return (best + delta) * _BIN_HZ
        return best * _BIN_HZ

    def pick(lo_hz: float, hi_hz: float, fallback: float) -> tuple[float, float]:
        lo_b = max(1, int(lo_hz / _BIN_HZ))
        hi_b = min(_N_BINS - 1, int(hi_hz / _BIN_HZ))
        best = lo_b
        best_v = -1e18
        for k in range(lo_b, hi_b + 1):
            # Prefer local maxima; a flat slope can never win over a peak.
            is_peak = (k == lo_b or spec[k] >= spec[k - 1]) and (
                k == hi_b or spec[k] >= spec[k + 1]
            )
            if is_peak and spec[k] > best_v:
                best_v = spec[k]
                best = k
        if best_v < -1e17:  # no local peak found: plain argmax
            for k in range(lo_b, hi_b + 1):
                if spec[k] > spec[best]:
                    best = k
        freq = refine(best)
        band_mean = sum(spec[lo_b:hi_b + 1]) / (hi_b - lo_b + 1)
        prominence = max(0.0, spec[best] - band_mean)
        if freq <= 0:
            freq = fallback
        return freq, prominence

    f1, p1 = pick(180.0, 1100.0, 700.0)
    f2_lo = max(700.0, f1 * 1.15)
    f2, p2 = pick(f2_lo, 2800.0, 1500.0)
    f3_lo = max(1800.0, f2 * 1.10)
    f3, p3 = pick(f3_lo, 3700.0, 2500.0)
    return [f1, f2, f3], [p1, p2, p3]


def extract_features(samples: Sequence[float], sr: int = SAMPLE_RATE) -> list[float]:
    if sr != SAMPLE_RATE:
        raise ValueError(f"only {SAMPLE_RATE} Hz supported, got {sr}")
    if len(samples) < FRAME_LEN:
        samples = list(samples) + [0.0] * (FRAME_LEN - len(samples))

    mel_frames: list[list[float]] = []
    coarse_frames: list[list[float]] = []
    rms_list: list[float] = []
    zcr_list: list[float] = []
    centroid_list: list[float] = []
    rolloff_list: list[float] = []
    log_spec_sum = [0.0] * _N_BINS

    peak_sample = max((abs(s) for s in samples), default=0.0)
    sq_sum = sum(s * s for s in samples)
    rms_global = math.sqrt(sq_sum / max(1, len(samples)))
    crest = peak_sample / (rms_global + 1e-9)

    for frame, rms, zcr in _frame_iter(samples):
        mag = _fft_magnitudes(frame)
        rms_list.append(rms)
        zcr_list.append(zcr)

        mel = [0.0] * N_MEL_BANDS
        for b, wrow in enumerate(_MEL_WEIGHTS):
            e = 0.0
            for k in range(_N_BINS):
                if wrow[k]:
                    e += wrow[k] * mag[k]
            mel[b] = math.log1p(12.0 * e)
        mel_frames.append(mel)

        coarse = [0.0] * N_COARSE_BANDS
        for c, (lo, hi) in enumerate(_COARSE_GROUPS):
            e = 0.0
            for k in range(lo, hi):
                e += mag[k] * mag[k]
            coarse[c] = math.log1p(4.0 * e / max(1, hi - lo))
        coarse_frames.append(coarse)

        num = 0.0
        den = 0.0
        total_e = 0.0
        cum = 0.0
        rolloff_bin = _N_BINS - 1
        for k in range(_N_BINS):
            e = mag[k] * mag[k]
            num += k * _BIN_HZ * e
            den += e
            total_e += e
        if den > 1e-12:
            centroid_list.append(num / den)
            target = 0.85 * total_e
            acc = 0.0
            for k in range(_N_BINS):
                acc += mag[k] * mag[k]
                if acc >= target:
                    rolloff_bin = k
                    break
        else:
            centroid_list.append(0.0)
        rolloff_list.append(rolloff_bin * _BIN_HZ)

        for k in range(_N_BINS):
            log_spec_sum[k] += math.log1p(6.0 * mag[k])

    nf = len(mel_frames)
    if nf == 0:
        raise ValueError("audio too short to extract frames")

    def mean_std(values: Sequence[float]) -> tuple[float, float]:
        m = sum(values) / len(values)
        var = sum((v - m) ** 2 for v in values) / len(values)
        return m, math.sqrt(var)

    feat: list[float] = []

    # Block A: mel mean / std / delta.
    for b in range(N_MEL_BANDS):
        col = [mel_frames[t][b] for t in range(nf)]
        m, sd = mean_std(col)
        feat.append(m)
    for b in range(N_MEL_BANDS):
        col = [mel_frames[t][b] for t in range(nf)]
        _, sd = mean_std(col)
        feat.append(sd)
    half = nf // 2
    for b in range(N_MEL_BANDS):
        first = sum(mel_frames[t][b] for t in range(half)) / max(1, half)
        second = sum(mel_frames[t][b] for t in range(half, nf)) / max(1, nf - half)
        feat.append(second - first)

    # Block B: coarse mean / std.
    for c in range(N_COARSE_BANDS):
        col = [coarse_frames[t][c] for t in range(nf)]
        m, _ = mean_std(col)
        feat.append(m)
    for c in range(N_COARSE_BANDS):
        col = [coarse_frames[t][c] for t in range(nf)]
        _, sd = mean_std(col)
        feat.append(sd)

    # Block C: formants.
    avg_log_spec = [v / nf for v in log_spec_sum]
    forms, proms = _peak_formants(avg_log_spec)
    f1, f2, f3 = forms
    log_norm = math.log1p(SAMPLE_RATE / 2.0)
    feat.extend([
        f1 / 4000.0, f2 / 4000.0, f3 / 4000.0,
        math.log1p(f1) / log_norm, math.log1p(f2) / log_norm, math.log1p(f3) / log_norm,
        f1 / max(f2, 1.0), f2 / max(f3, 1.0), f1 / max(f3, 1.0),
        proms[0], proms[1], proms[2],
    ])

    # Block D: prosody / waveform descriptors (15).
    rms_m, rms_sd = mean_std(rms_list)
    zcr_m, zcr_sd = mean_std(zcr_list)
    cen_m, cen_sd = mean_std(centroid_list)
    rol_m, _ = mean_std(rolloff_list)
    flux = 0.0
    for t in range(1, nf):
        d = 0.0
        for b in range(N_MEL_BANDS):
            d += abs(mel_frames[t][b] - mel_frames[t - 1][b])
        flux += d / N_MEL_BANDS
    flux /= max(1, nf - 1)
    rms_max = max(rms_list) if rms_list else 1.0
    pause_ratio = sum(1 for r in rms_list if r < 0.08 * rms_max) / nf
    q = max(1, nf // 7)
    energy = [r * r for r in rms_list]
    total_energy = sum(energy) + 1e-12
    attack_ratio = sum(energy[:q]) / total_energy
    tail_ratio = sum(energy[-q:]) / total_energy
    duration = len(samples) / sr
    feat.extend([
        duration / 3.0,
        min(nf, 200) / 200.0,
        rms_m,
        rms_sd,
        rms_sd / (rms_m + 1e-6),
        zcr_m,
        zcr_sd,
        cen_m / 4000.0,
        cen_sd / 4000.0,
        rol_m / 4000.0,
        flux,
        pause_ratio,
        attack_ratio,
        tail_ratio,
        crest,
    ])

    if len(feat) != FEATURE_DIM:
        raise RuntimeError(f"feature dim mismatch: {len(feat)} != {FEATURE_DIM}")
    return feat


def standardize(feat: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> list[float]:
    return [(feat[i] - mean[i]) / max(std[i], 1e-6) for i in range(FEATURE_DIM)]
