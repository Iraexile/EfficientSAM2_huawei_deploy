#!/usr/bin/env python3
"""Statically audit a self-contained research report without false-positive URL scans."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"/\*__(?:REPORT_DATA|INLINE_ECHARTS|ECHARTS|ASSET_SLOTS|APP_SCRIPT)__\*/")
LOCAL_RESOURCE_RE = re.compile(r"(?:src|href|poster)\s*=\s*['\"]\s*(?:file:|[A-Za-z]:[\\/]|\\\\)", re.I)
CSS_URL_RE = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.I)
RESOURCE_ATTRS = ("src", "poster", "data")
RESOURCE_TAGS = {"script", "img", "video", "audio", "source", "track", "iframe", "object", "embed", "input"}


class ReportParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.slides: list[str | None] = []
        self.asset_order: list[str] = []
        self.assets: dict[str, dict[str, Any]] = {}
        self.external: list[dict[str, str]] = []
        self.prohibited: list[str] = []
        self.css_external: list[dict[str, str]] = []
        self._asset: str | None = None
        self._chunks: list[str] = []
        self._style = False
        self._style_chunks: list[str] = []

    def resource(self, tag: str, attr: str, value: str) -> None:
        value = value.strip()
        if not value or value.startswith(("#", "data:", "about:")):
            return
        self.external.append({"tag": tag, "attribute": attr, "value": value[:500]})

    def css(self, value: str, where: str) -> None:
        for match in CSS_URL_RE.finditer(value):
            target = match.group(2).strip()
            if target and not target.startswith(("#", "data:", "about:")):
                self.css_external.append({"location": where, "value": target[:500]})

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"] or "")
        classes = (a.get("class") or "").split()
        if "slide" in classes:
            self.slides.append(a.get("id"))
        if tag in {"iframe", "object", "embed"}:
            self.prohibited.append(tag)
        if tag == "script" and a.get("data-asset") is not None:
            key = a.get("data-asset") or ""
            self.asset_order.append(key)
            self.assets[key] = {"mime": a.get("data-mime") or "", "base64": ""}
            self._asset = key
            self._chunks = []
        if tag == "link" and a.get("href"):
            self.resource(tag, "href", a["href"] or "")
        if tag in RESOURCE_TAGS:
            for attr in RESOURCE_ATTRS:
                if a.get(attr):
                    self.resource(tag, attr, a[attr] or "")
            if a.get("srcset"):
                for candidate in (a["srcset"] or "").split(","):
                    self.resource(tag, "srcset", candidate.strip().split()[0] if candidate.strip() else "")
        if a.get("style"):
            self.css(a["style"] or "", f"{tag}[style]")
        if tag == "style":
            self._style = True
            self._style_chunks = []

    def handle_data(self, data: str) -> None:
        if self._asset is not None:
            self._chunks.append(data)
        if self._style:
            self._style_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._asset is not None:
            self.assets[self._asset]["base64"] = "".join(self._chunks).strip()
            self._asset = None
            self._chunks = []
        if tag == "style" and self._style:
            self.css("".join(self._style_chunks), "style")
            self._style = False
            self._style_chunks = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = args.report.resolve()
    raw_report = report.read_bytes()
    text = raw_report.decode("utf-8-sig")
    parser = ReportParser()
    parser.feed(text)
    parser.close()
    errors: list[str] = []

    duplicate_ids = sorted(k for k, v in Counter(parser.ids).items() if v > 1)
    duplicate_assets = sorted(k for k, v in Counter(parser.asset_order).items() if v > 1)
    placeholders = sorted(set(PLACEHOLDER_RE.findall(text)))
    imports = re.findall(r"@import\s", "\n".join(parser._style_chunks), re.I)
    local_paths = sorted(set(LOCAL_RESOURCE_RE.findall(text)))
    if not parser.slides:
        errors.append("No .slide elements found")
    if any(not slide for slide in parser.slides):
        errors.append("Every .slide must have an id")
    if duplicate_ids:
        errors.append(f"Duplicate HTML IDs: {duplicate_ids}")
    if duplicate_assets:
        errors.append(f"Duplicate asset keys: {duplicate_assets}")
    if placeholders:
        errors.append(f"Build placeholders remain: {placeholders}")
    if parser.external:
        errors.append(f"External or relative resource references: {len(parser.external)}")
    if parser.css_external:
        errors.append(f"External CSS resource references: {len(parser.css_external)}")
    if parser.prohibited:
        errors.append(f"Prohibited embedded browsing elements: {sorted(set(parser.prohibited))}")
    if re.search(r"@import\s", text, re.I):
        errors.append("CSS @import is not allowed")
    if local_paths:
        errors.append("Local absolute resource paths found")

    media_checks = []
    for key in parser.asset_order:
        item = parser.assets[key]
        entry: dict[str, Any] = {"key": key, "mime": item["mime"]}
        try:
            if not item["base64"]:
                raise ValueError("empty asset slot")
            if not item["mime"]:
                raise ValueError("missing data-mime")
            decoded = base64.b64decode(item["base64"], validate=True)
            if not decoded:
                raise ValueError("decoded asset is empty")
            entry.update({"bytes": len(decoded), "sha256": hashlib.sha256(decoded).hexdigest(), "valid_base64": True})
        except (ValueError, binascii.Error) as exc:
            entry.update({"valid_base64": False, "error": str(exc)})
            errors.append(f"Invalid asset {key}: {exc}")
        media_checks.append(entry)

    manifest_summary: dict[str, Any] = {"provided": bool(args.manifest)}
    if args.manifest:
        manifest_path = args.manifest.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        expected_list = manifest.get("embedded_assets", [])
        if not isinstance(expected_list, list):
            raise ValueError("manifest.embedded_assets must be an array")
        expected = {item["key"]: item for item in expected_list}
        if len(expected) != len(expected_list):
            errors.append("Manifest contains duplicate asset keys")
        actual_by_key = {item["key"]: item for item in media_checks}
        missing = sorted(set(expected) - set(parser.assets))
        unexpected = sorted(set(parser.assets) - set(expected))
        if missing or unexpected:
            errors.append(f"Asset/manifest mismatch; missing={missing}, unexpected={unexpected}")
        verified = 0
        for key, source in expected.items():
            actual = actual_by_key.get(key)
            if not actual or not actual.get("valid_base64"):
                continue
            matches = (
                actual["sha256"] == source.get("sha256")
                and actual["bytes"] == source.get("bytes")
                and actual["mime"] == source.get("mime")
            )
            actual["manifest_match"] = matches
            if matches:
                verified += 1
            else:
                errors.append(f"Embedded bytes/MIME do not match manifest: {key}")
        manifest_summary.update({
            "path": str(manifest_path),
            "expected_assets": len(expected),
            "verified_assets": verified,
            "missing": missing,
            "unexpected": unexpected,
        })
        if manifest.get("report_sha256") and manifest["report_sha256"] != hashlib.sha256(raw_report).hexdigest():
            errors.append("Report SHA-256 differs from manifest")
        if manifest.get("report_bytes") is not None and manifest["report_bytes"] != len(raw_report):
            errors.append("Report byte count differs from manifest")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "report": str(report),
        "report_bytes": len(raw_report),
        "report_sha256": hashlib.sha256(raw_report).hexdigest(),
        "slides": len(parser.slides),
        "slide_ids": parser.slides,
        "unique_html_ids": len(set(parser.ids)),
        "duplicate_html_ids": duplicate_ids,
        "embedded_assets": len(parser.asset_order),
        "image_assets": sum(item["mime"].startswith("image/") for item in parser.assets.values()),
        "video_assets": sum(item["mime"].startswith("video/") for item in parser.assets.values()),
        "external_resource_dependencies": parser.external,
        "external_css_dependencies": parser.css_external,
        "prohibited_elements": sorted(set(parser.prohibited)),
        "placeholders_remaining": placeholders,
        "local_absolute_resource_paths": local_paths,
        "manifest": manifest_summary,
        "media_checks": media_checks,
        "errors": errors,
    }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"media_checks", "slide_ids"}}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
