"""Incremental reader for  {"evidence": [...], "answer": "..."}  arriving token by token."""
from __future__ import annotations
import json
import re

_ANSWER_KEY = re.compile(r'"answer"\s*:\s*"')
_ESC = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", "\\": "\\", '"': '"'}


def decode_json_string(raw: str) -> tuple[str, bool]:
    """Decode the start of a JSON string body. Returns (text, closed). A trailing partial
    escape sequence is held back until more input arrives."""
    out, i = [], 0
    while i < len(raw):
        ch = raw[i]
        if ch == '"':
            return "".join(out), True
        if ch == "\\":
            if i + 1 >= len(raw):
                break
            n = raw[i + 1]
            if n == "u":
                if i + 6 > len(raw):
                    break
                try:
                    out.append(chr(int(raw[i + 2:i + 6], 16)))
                except ValueError:
                    out.append("\ufffd")
                i += 6
                continue
            out.append(_ESC.get(n, n))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), False


class JsonAnswerStream:
    def __init__(self) -> None:
        self.buf = ""

    def feed(self, text: str) -> None:
        self.buf += text

    @property
    def order(self) -> str | None:
        """'evidence_first' once the answer key is seen after evidence, 'answer_first' if
        the model broke the requested order, None while still undecided."""
        m = _ANSWER_KEY.search(self.buf)
        if not m:
            return None
        return "answer_first" if self.buf[:m.start()].strip() in ("", "{") else "evidence_first"

    def evidence(self) -> list | None:
        """The evidence array (valid only once order == 'evidence_first'); None if malformed."""
        m = _ANSWER_KEY.search(self.buf)
        if not m:
            return None
        head = self.buf[:m.start()].strip().rstrip(",")
        try:
            ev = json.loads(head + "}").get("evidence", [])
        except (ValueError, AttributeError):
            return None
        return ev if isinstance(ev, list) else None

    def answer(self) -> tuple[str, bool]:
        m = _ANSWER_KEY.search(self.buf)
        if not m:
            return "", False
        return decode_json_string(self.buf[m.end():])
