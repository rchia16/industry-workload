"""HAL XDF infrared PPG and marker-contained n-back blocks.

Only PPG and task marker streams are loaded. No EEG, IMU, responses or
participant identifiers become predictor columns.
"""

from pathlib import Path
import re

import numpy as np



TASKS = {"nBack": "n_back", "SpatialnBack": "spatial_n_back"}


def participant_id(name):
    match = re.fullmatch(r"P0*(\d+)", name, re.I)
    if match:
        return f"P{int(match[1]):02d}"
    # One pilot filename omits the final 't' in Subject.
    match = re.fullmatch(r"Subjec[t]?Test0*(\d+)", name, re.I)
    return f"SubjectTest{int(match[1]):02d}" if match else None


def recording_identity(path):
    """Validate the filename against its participant and task directories."""
    path = Path(path)
    match = re.fullmatch(r"(P\d+|Subjec[t]?Test\d+)_level([012])", path.stem, re.I)
    if not match or path.parent.name != "xdf" or path.parent.parent.name not in TASKS:
        raise ValueError(f"Unrecognized HAL task filename: {path}")
    subject = participant_id(match[1])
    if subject != participant_id(path.parents[2].name):
        raise ValueError(f"HAL filename/participant directory mismatch: {path}")
    return subject, TASKS[path.parent.parent.name], f"level{match[2]}"


def task_intervals(times, texts):
    """Pair block markers; conservatively censor an unfinished block.

    Some acquisitions stop before writing End Block. Their last task event is
    an observed lower bound on the block end; never extend to the XDF file end.
    Inter-block pauses are excluded. Test boundaries are a fallback only when
    there are no block starts.
    """
    events = sorted(
        (float(t), str(text)) for t, text in zip(times, texts) if np.isfinite(t)
    )
    block = re.compile(r"\b(Start|End|Stop|Finish)\s+Block\s*(\d+)", re.I)
    test = re.compile(r"\b(Start|End|Stop|Finish)\s+(?:Test|Task)\b", re.I)
    use_blocks = any(
        (m := block.search(text)) and m[1].lower() == "start"
        for _, text in events
    )
    pattern = block if use_blocks else test
    intervals, pending = [], None
    for time, text in events:
        match = pattern.search(text)
        if not match:
            # A test end can close a block whose explicit end was omitted.
            end = test.search(text) if use_blocks else None
            if pending and end and end[1].lower() != "start":
                intervals.append((pending[0], time, "test_end"))
                pending = None
            continue
        identifier = match[2] if use_blocks else "test"
        if match[1].lower() == "start":
            if pending is not None:
                raise ValueError("Overlapping/unclosed HAL block starts")
            pending = (time, identifier)
        elif pending is not None:
            if pending[1] != identifier:
                raise ValueError("HAL block start/end identifiers differ")
            intervals.append((pending[0], time, "explicit_end"))
            pending = None
    if pending and events[-1][0] > pending[0]:
        intervals.append((pending[0], events[-1][0], "last_task_marker_censored"))
    return [(a, b, status) for a, b, status in intervals if b > a]


