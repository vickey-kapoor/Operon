"""Print a PDF's text (KAN-397). ``ToolRunner`` runs this file as a child process with ``python -E -P``
(no ``PYTHON*`` variables, this folder off ``sys.path``, ``pip --user`` packages still found), so a slow or
hostile PDF can be killed. It imports only the standard library and pypdf, never Operon."""

from __future__ import annotations

import sys

from pypdf import PdfReader

# TEXT_LIMIT + _MASK_MARGIN + 1 of the tool runner: enough for it to cut and mask (a test keeps them equal).
MAX_CHARS = 120_001
EXIT_PASSWORD = 3
EXIT_NO_TEXT = 4
EXIT_UNREADABLE = 5


def extract(path: str) -> tuple[int, str]:
    """``(exit code, text)``; each page's text follows a ``[page N]`` line."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            try:
                opened = reader.decrypt("")  # many PDFs are encrypted with an empty password
            except Exception:  # an algorithm that needs a library we do not ship
                return EXIT_PASSWORD, ""
            if not opened:
                return EXIT_PASSWORD, ""
        parts: list[str] = []
        length = 0
        found = False
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            found = found or bool(text.strip())
            parts.append(f"[page {number}]\n{text}\n")
            length += len(parts[-1])
            if length >= MAX_CHARS:
                break
    except Exception:  # pypdf raises many kinds of error on a broken file
        return EXIT_UNREADABLE, ""
    if not found:
        return EXIT_NO_TEXT, ""
    return 0, "".join(parts)[:MAX_CHARS]


def main(argv: list[str]) -> int:
    code, text = extract(argv[1])
    sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
