"""Windows-only DAVIS frame-ID adapter; official metric code remains unchanged."""
from __future__ import annotations

import os
from pathlib import Path

_MARKER = "_v3_windows_frame_id_adapter"


def install_windows_frame_id_adapter() -> dict:
    """Fix only upstream ``split('/')`` frame IDs on Windows.

    The original method still loads every annotation/image. This wrapper replaces
    only the returned identifiers with ``Path(path).stem``. No masks, metrics,
    evaluation order or official source bytes are changed.
    """
    if os.name != "nt":
        return {"installed": False, "reason": "Not Windows; upstream path parsing is unchanged"}
    from davis2017.davis import DAVIS
    if getattr(DAVIS, _MARKER, False):
        return {"installed": True, "already_installed": True}
    original = DAVIS._get_all_elements

    def wrapped(self, sequence, obj_type):
        all_elements, _ = original(self, sequence, obj_type)
        source_paths = self.sequences[sequence][obj_type]
        frame_ids = [Path(path).stem for path in source_paths]
        if len(frame_ids) != len(source_paths) or len(set(frame_ids)) != len(frame_ids):
            raise RuntimeError(f"Invalid or duplicate frame IDs for {sequence}/{obj_type}")
        return all_elements, frame_ids

    DAVIS._get_all_elements = wrapped
    setattr(DAVIS, _MARKER, True)
    return {
        "installed": True,
        "scope": "DAVIS._get_all_elements returned frame IDs only",
        "official_metric_source_modified": False,
        "reason": "Upstream split('/') misparses Windows backslash paths and can read GT as predictions",
    }
