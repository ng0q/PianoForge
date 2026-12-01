"""Where false-positive pitches sit relative to notes that are already sounding.

A false positive is an estimated note that misses the onset match. For each
semitone offset k from -36 to +48, the bar is the share of those false
positives that have at least one reference note sounding at the false
positive's onset and k semitones below it. One false positive can raise
several bars. Offsets equal to a rounded harmonic (12 * log2 of the harmonic
number) are drawn apart from the other intervals.

The dashed line is the same share if each false-positive pitch were uniform
on the piano, from A0 to C8, while the sounding notes stayed put.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from amt_benchmark.metrics import (
    OFFSET_MIN_TOLERANCE_S,
    OFFSET_RATIO,
    ONSET_TOLERANCE_S,
    PITCH_TOLERANCE_CENTS,
    clean_notes,
    midi_to_hz,
)

LOW_SEMITONE = -36
HIGH_SEMITONE = 48
PIANO_LOW = 21
PIANO_HIGH = 108
_N_KEYS = PIANO_HIGH - PIANO_LOW + 1

_BG = "#181818"
_FG = "#f2f2f2"
_HARMONIC = "#e0a23a"
_OTHER = "#6aa4e8"
_BASELINE = "#d5d5d5"


def harmonic_intervals(low: int = LOW_SEMITONE, high: int = HIGH_SEMITONE) -> dict[int, int]:
    """Semitone offsets of harmonics H2 and up, within [low, high].

    The value is the harmonic number. Both directions are included: +12 is
    the octave above a sounding note, -12 is the octave below it. Unison is
    not a harmonic error.
    """
    found: dict[int, int] = {}
    number = 2
    while True:
        semi = int(round(12.0 * math.log2(number)))
        if semi > max(abs(low), abs(high)):
            break
        for sign in (1, -1):
            offset = sign * semi
            if low <= offset <= high and offset not in found:
                found[offset] = number
        number += 1
    return found


@dataclass(frozen=True)
class HarmonicFp:
    low: int
    high: int
    hits: np.ndarray
    n_fp: int
    baseline_mass: np.ndarray

    @property
    def intervals(self) -> np.ndarray:
        return np.arange(self.low, self.high + 1)

    @property
    def rate(self) -> np.ndarray:
        if self.n_fp == 0:
            return np.zeros(self.hits.shape, dtype=np.float64)
        return self.hits / self.n_fp

    @property
    def baseline(self) -> np.ndarray:
        if self.n_fp == 0:
            return np.zeros(self.baseline_mass.shape, dtype=np.float64)
        return self.baseline_mass / self.n_fp


def _empty(low: int, high: int) -> HarmonicFp:
    width = high - low + 1
    return HarmonicFp(
        low=low,
        high=high,
        hits=np.zeros(width, dtype=np.int64),
        n_fp=0,
        baseline_mass=np.zeros(width, dtype=np.float64),
    )


def combine_harmonic_fp(parts) -> HarmonicFp:
    """Add per-recording counts. Rates then use every false positive once."""
    parts = list(parts)
    if not parts:
        raise ValueError("combine_harmonic_fp needs at least one distribution")
    low, high = parts[0].low, parts[0].high
    hits = np.zeros(high - low + 1, dtype=np.int64)
    baseline = np.zeros(high - low + 1, dtype=np.float64)
    n_fp = 0
    for part in parts:
        if part.low != low or part.high != high:
            raise ValueError("harmonic distributions must share the same semitone range")
        hits = hits + part.hits
        baseline = baseline + part.baseline_mass
        n_fp += part.n_fp
    return HarmonicFp(low=low, high=high, hits=hits, n_fp=n_fp, baseline_mass=baseline)


def _false_positive_notes(reference, estimated, with_offset: bool):
    if not estimated:
        return []
    if not reference:
        return list(estimated)
    import mir_eval.transcription

    ref_intervals = np.array([[onset, offset] for _, onset, offset in reference], dtype=np.float64)
    est_intervals = np.array([[onset, offset] for _, onset, offset in estimated], dtype=np.float64)
    ref_pitches = np.array([midi_to_hz(pitch) for pitch, _, _ in reference], dtype=np.float64)
    est_pitches = np.array([midi_to_hz(pitch) for pitch, _, _ in estimated], dtype=np.float64)
    pairs = mir_eval.transcription.match_notes(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=ONSET_TOLERANCE_S,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=OFFSET_RATIO if with_offset else None,
        offset_min_tolerance=OFFSET_MIN_TOLERANCE_S,
    )
    matched = {int(est_index) for _, est_index in pairs}
    return [note for index, note in enumerate(estimated) if index not in matched]


def harmonic_fp_distribution(reference, estimated, *, low=LOW_SEMITONE, high=HIGH_SEMITONE, with_offset=False) -> HarmonicFp:
    """Count false positives that land on each semitone offset from a sounding note.

    `with_offset` also requires the sounding end to match before an estimate
    stops being a false positive. The chart uses onset-only errors.
    """
    reference = clean_notes(reference)
    estimated = clean_notes(estimated)
    false_positives = _false_positive_notes(reference, estimated, with_offset)
    if not false_positives:
        return _empty(low, high)

    ref_onsets = np.array([onset for _, onset, _ in reference], dtype=np.float64) if reference else np.zeros(0)
    ref_offsets = np.array([offset for _, _, offset in reference], dtype=np.float64) if reference else np.zeros(0)
    ref_pitches = np.array([pitch for pitch, _, _ in reference], dtype=np.int64) if reference else np.zeros(0, dtype=np.int64)

    width = high - low + 1
    hits = np.zeros(width, dtype=np.int64)
    baseline = np.zeros(width, dtype=np.float64)
    for pitch, onset, _offset in false_positives:
        if reference:
            sounding = ref_pitches[(ref_onsets <= onset) & (onset < ref_offsets)]
            sounding = set(int(item) for item in sounding)
        else:
            sounding = set()
        seen = set()
        for ground in sounding:
            interval = int(pitch) - ground
            if low <= interval <= high:
                seen.add(interval)
        for interval in seen:
            hits[interval - low] += 1
        for index, interval in enumerate(range(low, high + 1)):
            inside = sum(1 for ground in sounding if PIANO_LOW <= ground + interval <= PIANO_HIGH)
            baseline[index] += inside / _N_KEYS
    return HarmonicFp(low=low, high=high, hits=hits, n_fp=len(false_positives), baseline_mass=baseline)


def plot_harmonic_fp(distribution, *, title="Harmonic False Positive Distribution", subtitle=None, ax=None):
    """Draw the semitone histogram and return the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(14.8, 6.2), dpi=140)
    else:
        fig = ax.figure
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)

    intervals = distribution.intervals
    rate = distribution.rate * 100.0
    baseline = distribution.baseline * 100.0
    harmonics = harmonic_intervals(distribution.low, distribution.high)
    colors = [_HARMONIC if int(interval) in harmonics else _OTHER for interval in intervals]
    ax.bar(intervals, rate, width=0.72, color=colors, zorder=2)
    ax.plot(intervals, baseline, color=_BASELINE, linestyle=(0, (1.5, 2.2)), linewidth=1.15, zorder=3)

    peak = float(max(rate.max(initial=0.0), baseline.max(initial=0.0), 10.0))
    ax.set_ylim(0, peak * 1.28)
    ax.set_xlim(distribution.low - 0.8, distribution.high + 0.8)
    label_y = peak * 1.16
    for interval, number in harmonics.items():
        if number > 8:
            continue
        ax.text(interval, label_y, f"H{number}", ha="center", va="bottom", color=_HARMONIC, fontsize=9)

    tick_step = 12
    ticks = list(range(int(math.ceil(distribution.low / tick_step) * tick_step), distribution.high + 1, tick_step))
    ax.set_xticks(ticks)
    ax.set_yticks([step for step in range(0, int(peak) + 1, 10)])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"{int(value)}%"))
    ax.yaxis.grid(True, color="#2e2e2e", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8d8d8d")
    ax.tick_params(colors="#d0d0d0", labelsize=10)
    ax.set_xlabel("FP pitch − GT pitch (semitones)", color=_FG, fontsize=12, labelpad=8)
    ax.text(0.0, 1.14, title, transform=ax.transAxes, ha="left", va="bottom", color="white", fontsize=18, fontweight="bold", clip_on=False)
    if subtitle:
        ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, ha="left", va="bottom", color="#c8c8c8", fontsize=12, clip_on=False)

    legend = ax.legend(
        handles=[
            Patch(facecolor=_HARMONIC, edgecolor="none", label="Гармонические интервалы"),
            Patch(facecolor=_OTHER, edgecolor="none", label="Остальные интервалы"),
            Line2D([0], [0], color=_BASELINE, linestyle=(0, (1.5, 2.2)), linewidth=1.4, label="Random baseline"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=_FG,
    )
    for text in legend.get_texts():
        text.set_color(_FG)
    fig.tight_layout()
    fig.subplots_adjust(top=0.78, bottom=0.20)
    return fig


def self_check() -> dict:
    """One octave false positive, one step false positive, and a note that has already ended."""
    reference = [(60, 0.0, 1.0), (67, 0.0, 1.0), (64, 0.0, 0.5)]
    estimated = [
        (60, 0.01, 1.0),
        (72, 0.02, 0.4),
        (61, 0.03, 0.4),
        (76, 0.5, 0.8),
    ]
    distribution = harmonic_fp_distribution(reference, estimated)
    assert distribution.n_fp == 3, distribution.n_fp
    # C5 is an octave above C4 and a fourth above G4. C#4 is one step above C4.
    # E4 has already ended, so the later E5 does not add a second octave hit.
    assert distribution.hits[12 - distribution.low] == 1
    assert distribution.hits[5 - distribution.low] == 1
    assert distribution.hits[1 - distribution.low] == 1
    assert 12 in harmonic_intervals()
    assert 19 in harmonic_intervals()
    assert 0 not in harmonic_intervals()
    assert -12 in harmonic_intervals()
    combined = combine_harmonic_fp([distribution, distribution])
    assert combined.n_fp == 6
    assert int(combined.hits.sum()) == 2 * int(distribution.hits.sum())
    return {"passed": True, "case": "harmonic_fp_three_false_positives", "n_fp": distribution.n_fp}
