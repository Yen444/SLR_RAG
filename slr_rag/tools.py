"""Two hand-editable lists, independent of any coding: tools (data/tools.json) and related-paper groups
(data/paper_groups.json).

A tool with `originals` (included papers that introduce it) is listed in table 1, one without them in table 2
(external tools). While coding new papers, add what a paper says with `record` (or `python -m slr_rag.tools
record <json file>`): it only adds and fills empty cells, so hand edits are never overwritten.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

from .config import Settings

AVAILABILITY = ["available", "described but not available", "unknown"]
TOOL_DEFAULTS = {"name": "", "aliases": [], "originals": [], "main": "", "used_by": [], "link": "", "usage": "",
                 "availability": "unknown", "note": "",
                 "named": True}  # False: the authors give it no name of its own, so `name` is a descriptive label
GROUP_DEFAULTS = {"papers": [], "main": "", "note": ""}  # papers: [{"paper_id", "note"}], numbered in this order


def _load(path: Path, key: str, defaults: dict) -> dict:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"next_id": 1, key: []}
    data[key] = [json.loads(json.dumps(defaults)) | item for item in data[key]]
    return data


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _put(path: Path, key: str, defaults: dict, item: dict) -> int:
    """Add the item (no id) or replace the one with its id; ids are never reused."""
    data = _load(path, key, defaults)
    if not item.get("id"):
        item = item | {"id": data["next_id"]}
        data["next_id"] += 1
        data[key].append(item)
    else:
        data[key] = [item if x["id"] == item["id"] else x for x in data[key]]
    _write(path, data)
    return item["id"]


def _delete(path: Path, key: str, defaults: dict, item_id: int) -> None:
    data = _load(path, key, defaults)
    data[key] = [x for x in data[key] if x["id"] != item_id]
    _write(path, data)


# ---------- tools ----------

def _tools_path(settings: Settings) -> Path:
    return settings.data_dir / "tools.json"


def load_tools(settings: Settings) -> list[dict]:
    items = _load(_tools_path(settings), "tools", TOOL_DEFAULTS)["tools"]
    return sorted(items, key=lambda t: t["name"].casefold())


def find_tool(tools: list[dict], name: str) -> dict | None:
    key = name.strip().casefold()
    return next((t for t in tools if key in (x.casefold() for x in [t["name"], *t["aliases"]])), None)


def save_tool(settings: Settings, tool: dict) -> int:
    name = tool.get("name", "").strip()
    if not name:
        raise ValueError("A tool needs a name.")
    other = find_tool(load_tools(settings), name)
    if other and other["id"] != tool.get("id"):
        raise ValueError(f"“{other['name']}” is already listed.")
    originals = list(dict.fromkeys(tool.get("originals", [])))
    main = tool.get("main") if tool.get("main") in originals else (originals[0] if originals else "")
    used_by = [p for p in dict.fromkeys(tool.get("used_by", [])) if p not in originals]
    return _put(_tools_path(settings), "tools", TOOL_DEFAULTS,
                tool | {"name": name, "originals": originals, "main": main, "used_by": used_by})


def delete_tool(settings: Settings, tool_id: int) -> None:
    _delete(_tools_path(settings), "tools", TOOL_DEFAULTS, tool_id)


def record(settings: Settings, name: str, paper_id: str, role: str, link: str = "", usage: str = "",
           availability: str = "", note: str = "", named: bool = True) -> int:
    """What one coded paper says about a tool. role: "introduces" or "uses". Existing text is kept."""
    if role not in ("introduces", "uses"):
        raise ValueError("role must be 'introduces' or 'uses'")
    if availability and availability not in AVAILABILITY:
        raise ValueError(f"availability must be one of {AVAILABILITY}")
    tool = find_tool(load_tools(settings), name) or json.loads(json.dumps(TOOL_DEFAULTS)) | {"name": name, "named": named}
    key = "originals" if role == "introduces" else "used_by"
    if paper_id not in tool[key]:
        tool[key] = [*tool[key], paper_id]
    for field, value in [("link", link), ("usage", usage), ("note", note)]:
        tool[field] = tool[field] or value
    if availability and tool["availability"] == "unknown":
        tool["availability"] = availability
    return save_tool(settings, tool)


# ---------- groups of related papers ----------

def _groups_path(settings: Settings) -> Path:
    return settings.data_dir / "paper_groups.json"


def load_groups(settings: Settings) -> list[dict]:
    return _load(_groups_path(settings), "groups", GROUP_DEFAULTS)["groups"]


def save_group(settings: Settings, group: dict) -> int:
    papers = list({p["paper_id"]: p for p in group.get("papers", [])}.values())
    if len(papers) < 2:
        raise ValueError("A group needs at least two papers.")
    ids = [p["paper_id"] for p in papers]
    main = group.get("main") if group.get("main") in ids else ""
    return _put(_groups_path(settings), "groups", GROUP_DEFAULTS, group | {"papers": papers, "main": main})


def delete_group(settings: Settings, group_id: int) -> None:
    _delete(_groups_path(settings), "groups", GROUP_DEFAULTS, group_id)


def main() -> None:
    """`python -m slr_rag.tools record <file.json>`: a list of `record` arguments."""
    from .config import load_settings

    if len(sys.argv) != 3 or sys.argv[1] != "record":
        sys.exit("usage: python -m slr_rag.tools record <file.json>")
    settings = load_settings()
    for entry in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")):
        record(settings, **entry)
        print("recorded", entry["role"], entry["name"], entry["paper_id"])


if __name__ == "__main__":
    main()
