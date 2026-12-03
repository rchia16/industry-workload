"""Discover and read UNIVE PPG archive members."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


_MEMBER_PATTERN = re.compile(
    r"^UNIVERSE/(?P<subject>UN_\d+)/(?P<context>Wild|Lab1|Lab2)/"
    r"Labeled/(?P<segment>[^/]+)/e4_BVP\.pickle$"
)
_WILD_LEVEL_PATTERN = re.compile(r"(?:^|_)(vlw|low|nor|hig|vhg)_mw(?:_|$)")
_WILD_LEVEL_NAMES = {
    "vlw": "very_low",
    "low": "low",
    "nor": "normal",
    "hig": "high",
    "vhg": "very_high",
}
_LAB_CONDITIONS = {
    "arithmetix_easy": ("arithmetic", "arithmetic_easy"),
    "arithmetix_hard": ("arithmetic", "arithmetic_hard"),
    "n_back_easy": ("n_back", "n_back_easy"),
    "n_back_hard": ("n_back", "n_back_hard"),
    "stroop_easy": ("stroop", "stroop_easy"),
    "stroop_hard": ("stroop", "stroop_hard"),
    "sudoku_easy": ("sudoku", "sudoku_easy"),
    "sudoku_hard": ("sudoku", "sudoku_hard"),
}


@dataclass(frozen=True)
class UNIVESegment:
    archive_path: Path
    member: str
    subject: str
    context: str
    source_condition: str
    task: str
    condition: str


def _segment_labels(context: str, segment: str) -> tuple[str, str] | None:
    """Return the experiment task and canonical condition for one segment."""
    if context == "Wild":
        if segment.startswith("eye-closing_"):
            return "rest", "rest"
        match = _WILD_LEVEL_PATTERN.search(segment)
        if match:
            return "wild", _WILD_LEVEL_NAMES[match.group(1)]
        return None

    if segment == "relaxation_video":
        return "rest", "rest"
    return _LAB_CONDITIONS.get(segment)


def discover_unive_segments(
    input_dir: str | Path,
    subjects: Iterable[str] | None = None,
) -> list[UNIVESegment]:
    """Discover selected BVP segments without extracting the UNIVE archives."""
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"UNIVE input directory not found: {root}")
    archives = sorted(root.glob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"No ZIP archives found in: {root}")

    selected = None if subjects is None else {str(value) for value in subjects}
    segments: list[UNIVESegment] = []
    seen: set[tuple[str, str, str]] = set()
    for archive_path in archives:
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.namelist():
                match = _MEMBER_PATTERN.match(member)
                if match is None:
                    continue
                values = match.groupdict()
                if selected is not None and values["subject"] not in selected:
                    continue
                labels = _segment_labels(values["context"], values["segment"])
                if labels is None:
                    continue
                key = (values["subject"], values["context"], values["segment"])
                if key in seen:
                    raise ValueError(f"Duplicate UNIVE BVP segment: {'/'.join(key)}")
                seen.add(key)
                task, condition = labels
                segments.append(
                    UNIVESegment(
                        archive_path=archive_path,
                        member=member,
                        subject=values["subject"],
                        context=values["context"],
                        source_condition=values["segment"],
                        task=task,
                        condition=condition,
                    )
                )

    if selected is not None:
        missing = sorted(selected - {segment.subject for segment in segments})
        if missing:
            raise ValueError(f"No selected PPG segments found for: {', '.join(missing)}")
    if not segments:
        raise ValueError("No supported UNIVE E4 BVP segments were found")
    return sorted(
        segments,
        key=lambda value: (value.subject, value.context, value.source_condition),
    )


def read_unive_bvp(segment: UNIVESegment) -> np.ndarray:
    """Read one trusted pandas Series from its archive member."""
    with zipfile.ZipFile(segment.archive_path) as archive:
        payload = archive.read(segment.member)
    series = pd.read_pickle(io.BytesIO(payload))
    values = np.asarray(series, dtype=np.float64).squeeze()
    if values.ndim != 1:
        raise ValueError(f"Expected one BVP channel in {segment.member}, got {values.shape}")
    if len(values) == 0:
        raise ValueError(f"Empty BVP segment: {segment.member}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite BVP samples in: {segment.member}")
    return values


