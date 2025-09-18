#!/usr/bin/env python
"""Patch wikiextractor to be Python 3.11 compatible."""
from __future__ import annotations

import re
from pathlib import Path

import wikiextractor.extract as extract_mod

PATCH = {
    "pattern": re.compile(
        r"ExtLinkBracketedRegex = re\.compile\(\n\s*'\\\[\(\(\(\?i\)"),
    "replacement": (
        "ExtLinkBracketedRegex = re.compile(\n"
        "    r'\\\\[(((?:' + '|'.join(wgUrlProtocols) + ')' + EXT_LINK_URL_CLASS + r'+)\\\\s*([^\\\\]\\\\x00-\\\\x08\\\\x0a-\\\\x1F]*?)\\\\]',\n"
        "    re.S | re.U | re.I)\n"
    ),
}

IMAGE_PATCH = {
    "pattern": re.compile(
        r"EXT_IMAGE_REGEX = re\.compile\(\n\s*r\"\"\"\^\(http://\|https://\)"
        r"\([^\^\]\[<>\\\"\\\\x00-\\\\x20\\\\x7F\\\\s\]\+\)\n\s*/\"
        r"\(\[A-Za-z0-9_\.,~%\\\\-\+&;#\*\?!=\(\)@\\\\x80-\\\\xFF\]\+\)\\\."
        r"\(\(\?i\)gif\|png\|jpg\|jpeg\)\$\"\"\",\n\s*re\.X \| re\.S \| re\.U\)")
S,
    "replacement": (
        "EXT_IMAGE_REGEX = re.compile(\n"
        "    r\"\"\"^(http://|https://)([^][<>\\\"\\x00-\\x20\\x7F\\s]+)\n"
        "    /([A-Za-z0-9_.,~%\\-+&;#*?!=()@\\x80-\\xFF]+)\\.(gif|png|jpg|jpeg)$\"\"\",\n"
        "    re.X | re.S | re.U | re.I)\n"
    ),
}


def main() -> None:
    path = Path(extract_mod.__file__)
    text = path.read_text(encoding="utf-8")
    original = text
    text = PATCH["pattern"].sub(PATCH["replacement"], text)
    text = IMAGE_PATCH["pattern"].sub(IMAGE_PATCH["replacement"], text)
    if text == original:
        print("wikiextractor patch was already applied; nothing to do")
        return
    path.write_text(text, encoding="utf-8")
    print(f"Patched {path}")


if __name__ == "__main__":
    main()
