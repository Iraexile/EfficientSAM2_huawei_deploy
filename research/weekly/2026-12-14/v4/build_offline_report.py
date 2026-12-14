#!/usr/bin/env python3
"""Build a deterministic, self-contained HTML report from editable sources."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

PLACEHOLDERS = {
    "data": "/*__REPORT_DATA__*/",
    "echarts": ("/*__INLINE_ECHARTS__*/", "/*__ECHARTS__*/"),
    "assets": "/*__ASSET_SLOTS__*/",
    "app": "/*__APP_SCRIPT__*/",
}


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def source_record(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": sha256(raw)}


def replace_once(text: str, marker: str, value: str, label: str) -> str:
    count = text.count(marker)
    if count > 1:
        raise ValueError(f"{label} placeholder occurs {count} times: {marker}")
    return text.replace(marker, value)


def javascript_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def strip_source_mapping(source: str) -> str:
    return re.sub(r"(?m)^\s*//[#@]\s*sourceMappingURL=.*(?:\r?\n|$)", "", source)


def display_source_path(path: Path, manifest_path: Path) -> str:
    try:
        return path.resolve().relative_to(manifest_path.parent.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Editable HTML working source")
    parser.add_argument("--output", required=True, type=Path, help="Final standalone HTML")
    parser.add_argument("--data", type=Path, help="JSON injected as const REPORT_DATA")
    parser.add_argument("--echarts", type=Path, help="Locally obtained echarts.min.js")
    parser.add_argument("--app-script", type=Path, help="Project-specific application JavaScript")
    parser.add_argument("--media-manifest", type=Path, help="JSON array of {key,path,mime}")
    parser.add_argument("--manifest-output", type=Path, help="Write source and media hashes as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    document = read_text(source)
    sources: dict[str, Any] = {"html": source_record(source)}

    if args.data:
        data_path = args.data.resolve()
        data = json.loads(read_text(data_path))
        if not isinstance(data, dict):
            raise ValueError("Report data must be a JSON object")
        data_code = "const REPORT_DATA=" + javascript_json(data) + ";"
        sources["data"] = source_record(data_path)
    else:
        data_code = "const REPORT_DATA={};"
    document = replace_once(document, PLACEHOLDERS["data"], data_code, "report data")

    echarts_markers = [m for m in PLACEHOLDERS["echarts"] if m in document]
    if len(echarts_markers) > 1:
        raise ValueError("Use only one ECharts placeholder")
    if args.echarts:
        echarts_path = args.echarts.resolve()
        echarts_code = strip_source_mapping(read_text(echarts_path))
        sources["echarts"] = source_record(echarts_path)
    else:
        echarts_code = ""
    for marker in PLACEHOLDERS["echarts"]:
        document = replace_once(document, marker, echarts_code, "ECharts")

    embedded_assets = []
    if args.media_manifest:
        media_manifest_path = args.media_manifest.resolve()
        media = json.loads(read_text(media_manifest_path))
        if not isinstance(media, list):
            raise ValueError("Media manifest must be a JSON array")
        seen: set[str] = set()
        slots = []
        for index, item in enumerate(media):
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip() for k in ("key", "path", "mime")):
                raise ValueError(f"Media item {index} must contain non-empty string key/path/mime")
            key, mime = item["key"], item["mime"]
            if key in seen:
                raise ValueError(f"Duplicate media key: {key}")
            if any(ord(c) < 32 for c in key + mime) or "\n" in mime or "\r" in mime:
                raise ValueError(f"Unsafe media key or MIME: {key}")
            seen.add(key)
            media_path = Path(item["path"])
            if not media_path.is_absolute():
                media_path = media_manifest_path.parent / media_path
            media_path = media_path.resolve()
            raw = media_path.read_bytes()
            if not raw:
                raise ValueError(f"Empty media file: {media_path}")
            encoded = base64.b64encode(raw).decode("ascii")
            slots.append(
                f'<script type="application/octet-stream" data-asset="{html.escape(key, quote=True)}" '
                f'data-mime="{html.escape(mime, quote=True)}">{encoded}</script>'
            )
            embedded_assets.append({
                "key": key,
                "source_file": item["path"],
                "mime": mime,
                "bytes": len(raw),
                "sha256": sha256(raw),
            })
            sources.setdefault("media", []).append(source_record(media_path))
        asset_code = "\n".join(slots)
        sources["media_manifest"] = source_record(media_manifest_path)
    else:
        asset_code = ""
    document = replace_once(document, PLACEHOLDERS["assets"], asset_code, "asset slots")

    if args.app_script:
        app_path = args.app_script.resolve()
        app_code = read_text(app_path)
        sources["app_script"] = source_record(app_path)
    else:
        app_code = ""
    document = replace_once(document, PLACEHOLDERS["app"], app_code, "application script")

    leftovers = [m for group in PLACEHOLDERS.values() for m in (group if isinstance(group, tuple) else (group,)) if m in document]
    if leftovers:
        raise ValueError(f"Unreplaced placeholders: {leftovers}")
    if re.search(r"</script", app_code, re.I) or re.search(r"</script", echarts_code, re.I):
        raise ValueError("Inline JavaScript must not contain a literal </script sequence")

    output.parent.mkdir(parents=True, exist_ok=True)
    raw_output = document.encode("utf-8")
    output.write_bytes(raw_output)

    manifest_path = args.manifest_output.resolve() if args.manifest_output else None
    if manifest_path:
        manifest = {
            "schema": "researchgroup-report/source-manifest-v1",
            "report": output.name,
            "generated_offline_self_contained": True,
            "report_bytes": len(raw_output),
            "report_sha256": sha256(raw_output),
            "sources": sources,
            "embedded_assets": embedded_assets,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "output": str(output),
        "bytes": len(raw_output),
        "sha256": sha256(raw_output),
        "embedded_assets": len(embedded_assets),
        "manifest": str(manifest_path) if manifest_path else None,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
