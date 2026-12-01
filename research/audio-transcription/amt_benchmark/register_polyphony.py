"""Onset recall by piano register and polyphony.

Each reference note lands in one cell. The row is its MIDI register, high
to low. The column is how many reference notes are sounding at its onset,
including itself. A note sounds on the half-open interval [onset, offset).
Recall is an onset match: 50 ms and 50 cents, the same tolerances as the
rest of the benchmark. Offset agreement is not required.

The chart is a dark grid of rounded cells. Empty cells stay blank because
a zero there would mean every note was missed.
"""

from __future__ import annotations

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

# High register on the top row. Pitches below A0 join the bottom row and
# pitches above C8 join the top row, so the totals add up to every note.
REGISTERS = (
    ("C7–C8", 96, 127),
    ("C6–B6", 84, 95),
    ("C5–B5", 72, 83),
    ("C4–B4", 60, 71),
    ("C3–B3", 48, 59),
    ("C2–B2", 36, 47),
    ("A0–B1", 0, 35),
)

POLYPHONY_BINS = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3–4", 3, 4),
    ("5–6", 5, 6),
    ("7–8", 7, 8),
    ("9+", 9, 10**9),
)

_BG = "#181818"
_FG = "#f2f2f2"
_EMPTY = "#2c2c2c"
_EMPTY_TEXT = "#8d8d8d"
# Sampled from the reference chart: green holds through the 80s, then
# yellow-green, gold, brown, red. White percent labels stay readable.
_RECALL_STOPS = (
    (0.00, "#8d2f2c"),
    (0.31, "#a63f3a"),
    (0.46, "#a5703a"),
    (0.55, "#a78e3a"),
    (0.62, "#a6a539"),
    (0.74, "#7fa63b"),
    (0.85, "#49882f"),
    (0.92, "#358830"),
    (1.00, "#31873c"),
)

_CELL_W = 1.30
_CELL_H = 0.63
_GAP = 0.06
_PAD_LEFT = 1.22
_PAD_RIGHT = 0.16
_PAD_BOTTOM = 1.12


@dataclass(frozen=True)
class RecallGrid:
    registers: tuple[str, ...]
    bins: tuple[str, ...]
    matched: np.ndarray
    total: np.ndarray

    @property
    def recall(self) -> np.ndarray:
        values = np.full(self.total.shape, np.nan, dtype=np.float64)
        mask = self.total > 0
        values[mask] = self.matched[mask] / self.total[mask]
        return values


def polyphony_at_onsets(notes) -> np.ndarray:
    """How many notes are sounding at each onset, including that note.

    A note sounds on [onset, offset). Every note ends after it starts, so the
    count at time t is the number of onsets at or before t minus the number of
    offsets at or before t.
    """
    notes = clean_notes(notes)
    if not notes:
        return np.zeros(0, dtype=np.int64)
    onsets = np.array([onset for _, onset, _ in notes], dtype=np.float64)
    offsets = np.array([offset for _, _, offset in notes], dtype=np.float64)
    started = np.searchsorted(np.sort(onsets), onsets, side="right")
    ended = np.searchsorted(np.sort(offsets), onsets, side="right")
    return started - ended


def _register_index(pitch: int) -> int:
    if pitch >= 96:
        return 0
    if pitch >= 84:
        return 1
    if pitch >= 72:
        return 2
    if pitch >= 60:
        return 3
    if pitch >= 48:
        return 4
    if pitch >= 36:
        return 5
    return 6


def _bin_index(count: int) -> int:
    if count <= 1:
        return 0
    if count == 2:
        return 1
    if count <= 4:
        return 2
    if count <= 6:
        return 3
    if count <= 8:
        return 4
    return 5


def _matched_reference(reference, estimated, with_offset: bool) -> np.ndarray:
    matched = np.zeros(len(reference), dtype=bool)
    if not reference or not estimated:
        return matched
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
    for ref_index, _est_index in pairs:
        matched[int(ref_index)] = True
    return matched


def recall_by_register(reference, estimated, *, with_offset: bool = False) -> RecallGrid:
    """Count onset hits for each register and polyphony bin.

    `with_offset` also requires the sounding end to match. The chart uses
    onset-only recall, because polyphony and register describe whether the
    attack was found.
    """
    reference = clean_notes(reference)
    estimated = clean_notes(estimated)
    matched = _matched_reference(reference, estimated, with_offset)
    counts = polyphony_at_onsets(reference)
    n_rows = len(REGISTERS)
    n_cols = len(POLYPHONY_BINS)
    hits = np.zeros((n_rows, n_cols), dtype=np.int64)
    total = np.zeros((n_rows, n_cols), dtype=np.int64)
    for index, (pitch, _onset, _offset) in enumerate(reference):
        row = _register_index(pitch)
        column = _bin_index(int(counts[index]))
        total[row, column] += 1
        hits[row, column] += int(matched[index])
    return RecallGrid(
        registers=tuple(label for label, _low, _high in REGISTERS),
        bins=tuple(label for label, _low, _high in POLYPHONY_BINS),
        matched=hits,
        total=total,
    )


def combine_grids(grids) -> RecallGrid:
    """Add per-piece grids. Recall is total hits over total reference notes."""
    grids = list(grids)
    if not grids:
        raise ValueError("combine_grids needs at least one grid")
    matched = np.zeros_like(grids[0].matched)
    total = np.zeros_like(grids[0].total)
    for grid in grids:
        matched = matched + grid.matched
        total = total + grid.total
    return RecallGrid(grids[0].registers, grids[0].bins, matched, total)


def _recall_color(value: float):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("register_recall", list(_RECALL_STOPS))
    return cmap(float(np.clip(value, 0.0, 1.0)))


def plot_recall_grid(reference=None, estimated=None, *, grid=None, title="Recall: регистр × полифония", subtitle=None, with_offset=False, ax=None):
    """Draw the register × polyphony recall grid and return the figure.

    Pass `reference` and `estimated`, or a ready `grid` from `combine_grids`.
    The small number under a percent is how many reference notes fell in
    that cell. A dash means the cell is empty.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    if grid is None:
        grid = recall_by_register(reference, estimated, with_offset=with_offset)
    n_rows = len(grid.registers)
    n_cols = len(grid.bins)
    grid_w = n_cols * _CELL_W + (n_cols - 1) * _GAP
    grid_h = n_rows * _CELL_H + (n_rows - 1) * _GAP
    pad_top = 0.86 if subtitle else 0.62
    x0 = -_PAD_LEFT
    x1 = grid_w + _PAD_RIGHT
    y0 = -_PAD_BOTTOM
    y1 = grid_h + pad_top
    x_lim = (x0 - 0.18, x1 + 0.08)
    y_lim = (y0 - 0.16, y1 + 0.06)

    created = ax is None
    if created:
        width = 10.6
        height = width * (y_lim[1] - y_lim[0]) / (x_lim[1] - x_lim[0])
        fig, ax = plt.subplots(figsize=(width, height), dpi=140)
        fig.subplots_adjust(0, 0, 1, 1)
    else:
        fig = ax.figure
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)

    recall = grid.recall
    for row in range(n_rows):
        for column in range(n_cols):
            origin_x = column * (_CELL_W + _GAP)
            origin_y = (n_rows - 1 - row) * (_CELL_H + _GAP)
            value = recall[row, column]
            if np.isnan(value):
                color = _EMPTY
                label = "—"
                label_color = _EMPTY_TEXT
            else:
                color = _recall_color(value)
                label = f"{int(round(value * 100))}%"
                label_color = "#ffffff"
            ax.add_patch(
                FancyBboxPatch(
                    (origin_x, origin_y),
                    _CELL_W,
                    _CELL_H,
                    boxstyle="round,pad=0,rounding_size=0.10",
                    facecolor=color,
                    edgecolor="none",
                    linewidth=0,
                    mutation_aspect=1,
                )
            )
            has_notes = not np.isnan(value)
            ax.text(
                origin_x + _CELL_W / 2,
                origin_y + (_CELL_H * 0.62 if has_notes else _CELL_H / 2),
                label,
                ha="center",
                va="center",
                color=label_color,
                fontsize=15,
                fontweight="bold",
            )
            if has_notes:
                ax.text(
                    origin_x + _CELL_W / 2,
                    origin_y + _CELL_H * 0.26,
                    str(int(grid.total[row, column])),
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=9,
                )

    for row, name in enumerate(grid.registers):
        center_y = (n_rows - 1 - row) * (_CELL_H + _GAP) + _CELL_H / 2
        ax.text(-0.16, center_y, name, ha="right", va="center", color=_FG, fontsize=13)
    for column, name in enumerate(grid.bins):
        center_x = column * (_CELL_W + _GAP) + _CELL_W / 2
        ax.text(center_x, -0.24, name, ha="center", va="top", color=_FG, fontsize=13)
    ax.text(
        grid_w / 2,
        -0.78,
        "Количество одновременно звучащих нот",
        ha="center",
        va="top",
        color="#ffffff",
        fontsize=16,
        fontweight="bold",
    )
    ax.text(x0 + 0.04, grid_h + pad_top - 0.08, title, ha="left", va="top", color=_FG, fontsize=13)
    if subtitle:
        ax.text(x0 + 0.04, grid_h + pad_top - 0.40, subtitle, ha="left", va="top", color="#d0d0d0", fontsize=12)

    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def self_check() -> dict:
    """A known pair: one hit alone, one hit and one miss in a dyad, one miss low."""
    reference = [
        (60, 0.0, 0.4),
        (60, 1.0, 1.5),
        (64, 1.0, 1.4),
        (21, 2.0, 2.4),
    ]
    estimated = [
        (60, 0.01, 0.4),
        (60, 1.01, 1.5),
        (64, 1.20, 1.4),
    ]
    # A note that ends on the next onset is no longer sounding.
    counts = polyphony_at_onsets([(60, 0.0, 1.0), (62, 1.0, 1.5)])
    assert list(counts) == [1, 1], counts

    grid = recall_by_register(reference, estimated)
    assert int(grid.total.sum()) == len(clean_notes(reference))
    # C4 and E4 share C4–B4. The lone C4 is bin "1"; the dyad is bin "2".
    c4_row = 3
    assert grid.total[c4_row, 0] == 1
    assert grid.matched[c4_row, 0] == 1
    assert grid.recall[c4_row, 0] == 1.0
    assert grid.total[c4_row, 1] == 2
    assert grid.matched[c4_row, 1] == 1
    assert grid.recall[c4_row, 1] == 0.5
    # A0 is the bottom row, missed. The top row has no notes.
    assert grid.total[6, 0] == 1
    assert grid.matched[6, 0] == 0
    assert grid.recall[6, 0] == 0.0
    assert np.isnan(grid.recall[0, 0])
    combined = combine_grids([grid, grid])
    assert int(combined.total.sum()) == 2 * int(grid.total.sum())
    assert int(combined.matched.sum()) == 2 * int(grid.matched.sum())
    return {"passed": True, "case": "register_polyphony_four_notes"}
