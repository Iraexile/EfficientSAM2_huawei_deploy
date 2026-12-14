#!/usr/bin/env python3
"""Extract per-slide speaker notes from data-notes and the first h1."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path


class NotesParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.slides: list[dict[str, str]] = []
        self._slide: dict[str, str] | None = None
        self._depth = 0
        self._slide_tag: str | None = None
        self._h1 = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if self._slide is None and "slide" in (a.get("class") or "").split():
            self._slide = {
                "id": a.get("id") or f"slide-{len(self.slides) + 1:02d}",
                "nav": a.get("data-nav") or "",
                "source": a.get("data-source") or "",
                "notes": a.get("data-notes") or "",
                "title": "",
            }
            self._slide_tag = tag
            self._depth = 1
        elif self._slide is not None:
            if tag == self._slide_tag:
                self._depth += 1
            if tag == "h1" and not self._title_parts:
                self._h1 = True

    def handle_endtag(self, tag: str) -> None:
        if self._slide is None:
            return
        if tag == "h1":
            self._h1 = False
        if tag == self._slide_tag:
            self._depth -= 1
        if self._depth == 0:
            self._slide["title"] = " ".join("".join(self._title_parts).split())
            self.slides.append(self._slide)
            self._slide = None
            self._slide_tag = None
            self._title_parts = []

    def handle_data(self, data: str) -> None:
        if self._h1:
            self._title_parts.append(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.report.resolve()
    output = args.output.resolve()
    html_parser = NotesParser()
    html_parser.feed(source.read_text(encoding="utf-8-sig"))
    html_parser.close()
    if not html_parser.slides:
        raise ValueError("No .slide elements found")
    lines = ["# 科研报告逐页讲述稿", "", f"来源：`{source.name}`", ""]
    missing = []
    for index, slide in enumerate(html_parser.slides, 1):
        title = slide["title"] or slide["nav"] or slide["id"]
        lines.extend([f"## {index:02d}｜{title}", ""])
        if slide["source"]:
            lines.extend([f"**证据来源：** {slide['source']}", ""])
        notes = slide["notes"].strip()
        if not notes:
            missing.append(slide["id"])
            notes = "（本页未填写讲述稿。）"
        lines.extend([notes, ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print({"output": str(output), "slides": len(html_parser.slides), "missing_notes": missing})


if __name__ == "__main__":
    main()
