"""A notebook of thoughts written while reviewing and coding papers.

data/notes.json: {"next_id": N, "notes": [{"id", "created", "text", "paper_id"}]}. `paper_id` is the
paper that was open when the note was written (or null). Ids are never reused.
"""

import json
import os
import tempfile
from datetime import datetime

from .config import Settings


def _path(settings: Settings):
    return settings.data_dir / "notes.json"


def _read(settings: Settings) -> dict:
    path = _path(settings)
    if not path.exists():
        return {"next_id": 1, "notes": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _write(settings: Settings, data: dict) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=settings.data_dir, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, _path(settings))


def load_notes(settings: Settings) -> list[dict]:
    """Oldest first."""
    return _read(settings)["notes"]


def add_note(settings: Settings, text: str, paper_id: str | None = None) -> int | None:
    """Id of the new note; None (nothing saved) for blank text."""
    text = text.strip()
    if not text:
        return None
    data = _read(settings)
    note_id = data.get("next_id", 1)
    data["notes"].append({"id": note_id, "created": datetime.now().isoformat(timespec="minutes"),
                          "text": text, "paper_id": paper_id})
    data["next_id"] = note_id + 1
    _write(settings, data)
    return note_id


def update_note(settings: Settings, note_id: int, text: str) -> None:
    """Blank text deletes the note."""
    if not text.strip():
        delete_note(settings, note_id)
        return
    data = _read(settings)
    for note in data["notes"]:
        if note["id"] == note_id:
            note["text"] = text.strip()
    _write(settings, data)


def delete_note(settings: Settings, note_id: int) -> None:
    data = _read(settings)
    data["notes"] = [n for n in data["notes"] if n["id"] != note_id]
    _write(settings, data)
