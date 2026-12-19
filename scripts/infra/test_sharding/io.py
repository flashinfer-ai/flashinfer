from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# On Windows, os.replace can raise PermissionError while another writer replaces
# the same target, where POSIX lets the later rename win. Retry there for about
# a second so that concurrent writers end the same way on both.
_REPLACE_ATTEMPTS = 100 if sys.platform == "win32" else 1
_REPLACE_RETRY_SECONDS = 0.01


def _replace(source: Path, target: Path) -> None:
    for _ in range(_REPLACE_ATTEMPTS - 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(_REPLACE_RETRY_SECONDS)
    os.replace(source, target)


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, content: str) -> None:
    atomic_write_bytes(path, content.encode("utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path, json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    )


def atomic_write_xml(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    atomic_write_bytes(path, content + b"\n")
