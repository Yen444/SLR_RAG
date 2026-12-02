"""Round 2: taxonomy dimensions whose values grow as tags while papers are re-coded.

Round-2 annotations live in data/new_annotations/ (`Settings.round2()`); data/annotations/ (round 1) is only read.
Dimensions are defined in config/dimensions.yaml (the app adds new ones there); a paper stores
`dims: {dimension name: [values]}`. Value definitions are in data/new_dimension_values.json
(`{dimension: {value: definition}}`), because they grow with the coding.
"""

import json
import os
import tempfile
from collections import Counter
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from . import coding, store
from .catalog import Paper
from .config import DimensionDef, ReviewConfig, Settings, TaxonomyConfig

# Round-1 keys a new round-2 annotation starts with, so links, notes and the pending mark carry over.
CARRIED_OVER = ("linked_papers", "linked_files", "relation_note", "pending", "pending_note")


def start_from_round1(old: dict, tax: TaxonomyConfig) -> dict:
    """What a round-2 annotation takes over from round 1: CARRIED_OVER, and the decision with its reasons and note
    if round 2 has that decision (e.g. include, exclude); otherwise (e.g. maybe) it stays at the default."""
    out = {k: old[k] for k in CARRIED_OVER if k in old}
    if old.get("decision") in tax.decisions:
        out["decision"] = old["decision"]
        out["decision_reasons"] = list(old.get("decision_reasons") or []) if old["decision"] in tax.reason_decisions else []
    if old.get("decision_note"):
        out["decision_note"] = old["decision_note"]
    return out


def get(paper: Paper, settings: Settings, tax: TaxonomyConfig, review: ReviewConfig) -> dict:
    """Round-2 annotation of a paper; the first time, seeded from round 1 (`start_from_round1`, not saved yet)."""
    s2 = settings.round2()
    if (s2.annotations_dir / f"{paper.paper_id}.json").exists():
        return store.get(paper, s2, tax)
    ann = store.default_annotation(paper, tax)
    old = store.get(paper, settings, review)
    ann |= start_from_round1(old, tax)
    return ann


# ---------- values ----------

def counts(saved: dict[str, dict], name: str) -> Counter:
    return Counter(v for ann in saved.values() for v in (ann.get("dims") or {}).get(name, []))


def vocabulary(saved: dict[str, dict], dim: DimensionDef) -> list[str]:
    """Values used in this dimension plus its seed values, sorted by name."""
    return sorted({*dim.seed, *counts(saved, dim.name)}, key=str.casefold)


def clean_values(values: list[str], vocab: list[str], multi: bool) -> list[str]:
    """Typed values written like an existing one that differs only by case or spaces; one value if not multi."""
    out = coding.canonical_list(values, vocab)
    return out if multi else out[-1:]


def _rewrite(settings: Settings, change) -> int:
    """Apply `change(dims) -> dims` to every round-2 annotation (settings = round-2 settings)."""
    n = 0
    for ann in store.load_all(settings).values():
        old = ann.get("dims") or {}
        new = change({k: list(v) for k, v in old.items()})
        new = {k: v for k, v in new.items() if v}
        if new != {k: v for k, v in old.items() if v}:
            ann["dims"] = new
            store.save(ann, settings)
            n += 1
    return n


def rename_value(settings: Settings, name: str, old: str, new: str) -> int:
    """Rename a value of one dimension on all papers; an existing value (ignoring case/spaces) is merged."""
    new = coding.canonical(new, [v for v in counts(store.load_all(settings), name) if v != old])

    def change(dims):
        if name in dims:
            dims[name] = coding._replace(dims[name], old, new)
        return dims

    n = _rewrite(settings, change)
    _move_definition(settings, name, old, name, new)
    return n


def remove_value(settings: Settings, name: str, value: str) -> int:
    def change(dims):
        if name in dims:
            dims[name] = [v for v in dims[name] if v != value]
        return dims

    return _rewrite(settings, change)


def move_value(settings: Settings, src: str, value: str, dst: str) -> int:
    """Move a value from dimension `src` to dimension `dst` on all papers (added to what they have there)."""
    if src == dst:
        return 0
    target = coding.canonical(value, list(counts(store.load_all(settings), dst)))

    def change(dims):
        if value in dims.get(src, []):
            dims[src] = [v for v in dims[src] if v != value]
            dims[dst] = list(dict.fromkeys([*dims.get(dst, []), target]))
        return dims

    n = _rewrite(settings, change)
    _move_definition(settings, src, value, dst, target)
    return n


def hierarchy_values(ann: dict, tax: TaxonomyConfig) -> set[str]:
    dims = ann.get("dims") or {}
    return {v for d in tax.hierarchy for v in dims.get(d.name, [])}


def applicable(dim: DimensionDef, ann: dict, tax: TaxonomyConfig) -> bool:
    """False if the paper has a hierarchy value listed in the dimension's `not_for` (e.g. no event data)."""
    return not (set(dim.not_for) & hierarchy_values(ann, tax))


def empty_dimensions(ann: dict, tax: TaxonomyConfig) -> list[DimensionDef]:
    """Hierarchy and taxonomy dimensions (not flexible ones) without a value, if they apply to this paper."""
    dims = ann.get("dims") or {}
    return [d for d in tax.dimensions if d.classifies and not dims.get(d.name) and applicable(d, ann, tax)]


def cell(ann: dict, tax: TaxonomyConfig) -> list[list[str]]:
    """The paper's values at each hierarchy level (a level may have several tags; [] where not coded yet)."""
    dims = ann.get("dims") or {}
    return [list(dims.get(d.name) or []) for d in tax.hierarchy]


def cell_paths(ann: dict, tax: TaxonomyConfig) -> list[tuple[str, ...]]:
    """Every path through the levels the paper belongs to (one per combination of its tags; '?' = not coded).
    Empty when no level is coded."""
    levels = cell(ann, tax)
    if not any(levels):
        return []
    return list(product(*[v or ["?"] for v in levels]))


def cell_label(ann: dict, tax: TaxonomyConfig) -> str:
    """'L1 value › L2 value + other value › …' ('?' for levels not coded yet; '' when nothing is coded)."""
    levels = cell(ann, tax)
    return " › ".join(" + ".join(v) or "?" for v in levels) if any(levels) else ""


def cells(saved: dict[str, dict], tax: TaxonomyConfig) -> pd.DataFrame:
    """One row per cell in use: the hierarchy values, the number of papers and their ids (sorted by the levels).
    A paper with several tags at a level is in several cells."""
    groups: dict[tuple, list[str]] = {}
    for pid, ann in saved.items():
        for path in cell_paths(ann, tax):
            groups.setdefault(path, []).append(pid)
    names = [d.label for d in tax.hierarchy]
    rows = [{**dict(zip(names, k)), "Papers": len(v), "paper_ids": v} for k, v in sorted(groups.items())]
    return pd.DataFrame(rows, columns=[*names, "Papers", "paper_ids"])


# ---------- definitions ----------

def _definitions_path(settings: Settings) -> Path:
    return settings.data_dir / "new_dimension_values.json"


def load_definitions(settings: Settings) -> dict[str, dict[str, str]]:
    path = _definitions_path(settings)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _save_definitions(settings: Settings, data: dict) -> None:
    data = {k: {v: t for v, t in sorted(vals.items(), key=lambda x: x[0].casefold()) if t}
            for k, vals in sorted(data.items())}
    _atomic_write(_definitions_path(settings), json.dumps({k: v for k, v in data.items() if v}, indent=2,
                                                          ensure_ascii=False))


def set_definition(settings: Settings, name: str, value: str, text: str) -> None:
    data = load_definitions(settings)
    data.setdefault(name, {})[value] = text.strip()
    _save_definitions(settings, data)


def _move_definition(settings: Settings, src: str, old: str, dst: str, new: str) -> None:
    data = load_definitions(settings)
    text = data.get(src, {}).pop(old, "")
    if text and not data.get(dst, {}).get(new):
        data.setdefault(dst, {})[new] = text
    _save_definitions(settings, data)


# ---------- dimensions (config/dimensions.yaml) ----------

HEADER = """# Taxonomy dimensions (round 2), from general to specific. Edited by hand or with "+ Dimension" in the app
# (which rewrites this file, so comments other than this header are lost).
#   name:     key in data/new_annotations and the export; keep it when you rename the label
#   label:    shown in the app
#   question: what the dimension answers (help text, and the instruction for the AI)
#   kind:     hierarchy (a level of the taxonomy tree: one value; the levels in file order give the paper's cell)
#             | taxonomy (facet or profile) | flexible (free columns: tools, formalisms, ...)
#   multi:    several values per paper (false = one value; always false for hierarchy levels)
#   seed:     starting values (the values grow as tags while coding; definitions are edited in the app)
#   not_for:  hierarchy values for which the dimension does not apply (left empty, skipped by the AI)
"""


def save_dimensions(path: Path, dims: list[DimensionDef]) -> None:
    items = []
    for d in dims:
        item = {"name": d.name, "label": d.label, "question": d.question, "kind": d.kind, "multi": d.multi}
        if d.seed:
            item["seed"] = d.seed
        if d.not_for:
            item["not_for"] = d.not_for
        items.append(item)
    body = yaml.safe_dump({"dimensions": items}, sort_keys=False, allow_unicode=True, width=110)
    _atomic_write(path, HEADER + "\n" + body)


def name_for(label: str, taken: list[str]) -> str:
    """'D8 Initial state!' -> 'd8_initial_state' (made unique)."""
    base = "".join(c if c.isalnum() else "_" for c in label.casefold()).strip("_")
    base = "_".join(p for p in base.split("_") if p) or "dimension"
    if base[0].isdigit():
        base = f"d_{base}"
    name, i = base, 2
    while name in taken:
        name, i = f"{base}_{i}", i + 1
    return name


def add_dimension(path: Path, tax: TaxonomyConfig, label: str, question: str = "", kind: str = "taxonomy",
                  multi: bool = False) -> DimensionDef:
    dim = DimensionDef(name=name_for(label, [d.name for d in tax.dimensions]), label=label.strip(),
                       question=question.strip(), kind=kind, multi=multi)
    save_dimensions(path, [*tax.dimensions, dim])
    return dim


def update_dimension(path: Path, tax: TaxonomyConfig, name: str, **changes) -> None:
    dims = [d.model_copy(update=changes) if d.name == name else d for d in tax.dimensions]
    save_dimensions(path, dims)


# ---------- values that no paper uses yet (seed values in config/dimensions.yaml) ----------

def add_value(path: Path, tax: TaxonomyConfig, saved: dict[str, dict], name: str, value: str) -> str:
    """Add a value to a dimension without a paper (as a seed value); an existing one (ignoring case/spaces)
    is returned as it is. Returns the value as stored."""
    dim = tax.dimension(name)
    value = coding.canonical(value, vocabulary(saved, dim))
    if value and value not in dim.seed:
        update_dimension(path, tax, name, seed=[*dim.seed, value])
    return value


def rename_seed(path: Path, tax: TaxonomyConfig, name: str, old: str, new: str) -> None:
    """Rename (or merge away) a seed value, so it doesn't come back under its old name."""
    dim = tax.dimension(name)
    if old in dim.seed:
        update_dimension(path, tax, name, seed=list(dict.fromkeys(new if v == old else v for v in dim.seed)))


def remove_seed(path: Path, tax: TaxonomyConfig, name: str, value: str) -> None:
    dim = tax.dimension(name)
    if value in dim.seed:
        update_dimension(path, tax, name, seed=[v for v in dim.seed if v != value])


def move_seed(path: Path, tax: TaxonomyConfig, src: str, value: str, dst: str) -> None:
    """Move a seed value to another dimension's seeds."""
    s, d = tax.dimension(src), tax.dimension(dst)
    if value not in s.seed or src == dst:
        return
    dims = [x.model_copy(update={"seed": [v for v in x.seed if v != value]}) if x.name == src else
            x.model_copy(update={"seed": list(dict.fromkeys([*x.seed, value]))}) if x.name == dst else x
            for x in tax.dimensions]
    save_dimensions(path, dims)


# ---------- analysis and export ----------

def cross(saved: dict[str, dict], a: str, b: str) -> pd.DataFrame:
    """Papers having value x of dimension a and value y of dimension b."""
    pairs = Counter((x, y) for ann in saved.values()
                    for x in (ann.get("dims") or {}).get(a, []) for y in (ann.get("dims") or {}).get(b, []))
    rows = sorted({x for x, _ in pairs}, key=str.casefold)
    cols = sorted({y for _, y in pairs}, key=str.casefold)
    return pd.DataFrame([[pairs[(x, y)] for y in cols] for x in rows], index=rows, columns=cols, dtype=int)


def old_vs_new(old: dict[str, dict], new: dict[str, dict], attr: str, name: str,
               row_names: dict | None = None) -> pd.DataFrame:
    """Round-1 tags or approaches (rows) against round-2 values of one dimension (columns)."""
    pairs = Counter((x, y) for pid, ann in new.items()
                    for x in old.get(pid, {}).get(attr, []) for y in (ann.get("dims") or {}).get(name, []))
    order = lambda v: v.casefold() if isinstance(v, str) else v  # noqa: E731
    rows = sorted({x for x, _ in pairs}, key=order)
    cols = sorted({y for _, y in pairs}, key=str.casefold)
    return pd.DataFrame([[pairs[(x, y)] for y in cols] for x in rows],
                        index=[(row_names or {}).get(x, x) for x in rows], columns=cols, dtype=int)


def agreement(saved: dict[str, dict], name: str) -> tuple[int, int]:
    """(papers with both an AI suggestion and your values for this dimension, of which identical)."""
    both = same = 0
    for ann in saved.values():
        mine = (ann.get("dims") or {}).get(name)
        ai = ((ann.get("ai_dims") or {}).get(name) or {}).get("values")
        if mine and ai is not None:
            both += 1
            same += {v.casefold() for v in mine} == {v.casefold() for v in ai}
    return both, same


def dimension_columns(ann: dict, tax: TaxonomyConfig) -> dict:
    dims = ann.get("dims") or {}
    return {f"dim_{d.name}": ";".join(dims.get(d.name, [])) for d in tax.dimensions}


def export_table(papers: list[Paper], settings: Settings, review: ReviewConfig, tax: TaxonomyConfig) -> pd.DataFrame:
    """One row per paper: round-1 decision, round-2 decision, new fields and one column per dimension."""
    old = store.load_all(settings)
    new = store.load_all(settings.round2())
    rows = []
    for paper in papers:
        o = old.get(paper.paper_id, {})
        ann = get(paper, settings, tax, review) | new.get(paper.paper_id, {})
        row = {
            "paper_id": paper.paper_id, "folder": paper.folder, "filename": paper.filename, "title": paper.title,
            "cell": cell_label(ann, tax),
            "r1_decision": o.get("decision", review.decisions[0]),
            "r1_approaches": coding.approach_names(o.get("approaches", []), coding.load_approaches(settings)),
            "r1_tags": ";".join(o.get("tags", [])),
            "status": ann["status"], "decision": ann["decision"],
            "decision_reasons": ";".join(ann.get("decision_reasons", [])),
            "decision_note": ann.get("decision_note", ""),
        }
        rows.append(row | dimension_columns(ann, tax) | store.field_columns(ann["fields"], tax))
    return pd.DataFrame(rows)


def hierarchy_tree(saved: dict[str, dict], tax: TaxonomyConfig) -> list[str]:
    """Markdown lines: the hierarchy as an indented list, each node with its number of (distinct) papers."""
    papers: dict[tuple, set] = {}
    for pid, ann in saved.items():
        for path in cell_paths(ann, tax):
            for i in range(len(path)):
                papers.setdefault(path[:i + 1], set()).add(pid)
    if not papers:
        return []
    lines = ["## Hierarchy", ""]
    for node in sorted(papers):
        lines.append(f"{'  ' * (len(node) - 1)}- **{node[-1]}** ({len(papers[node])})")
    return lines + [""]


def markdown(tax: TaxonomyConfig, saved: dict[str, dict], definitions: dict, only: set[str] | None = None) -> str:
    """The taxonomy as a document: per dimension its question and values with paper counts and definitions.
    `only` = paper ids to count (e.g. the included ones)."""
    pool = {p: a for p, a in saved.items() if only is None or p in only}
    lines = ["# Taxonomy", "", f"{len(pool)} paper(s) counted.", ""]
    lines += hierarchy_tree(pool, tax)
    for kind, title in (("hierarchy", "Hierarchy levels"), ("taxonomy", "Facets and profiles"),
                        ("flexible", "Further characteristics")):
        dims = [d for d in tax.dimensions if d.kind == kind]
        if not dims:
            continue
        lines += [f"## {title}", ""]
        for d in dims:
            c = counts(pool, d.name)
            lines += [f"### {d.label}", ""]
            if d.question:
                lines += [f"*{d.question}* ({'several values' if d.multi else 'one value'} per paper)", ""]
            for v in vocabulary(pool, d):
                text = definitions.get(d.name, {}).get(v, "")
                lines.append(f"- **{v}** ({c[v]})" + (f": {text}" if text else ""))
            lines.append("")
    fields = list_fields(tax)
    if fields:
        lines += ["## Facets, perspective profile and comparison (from the extraction)", ""]
        section = None
        for f in fields:
            if f.section != section:
                section = f.section
                lines += [f"### {section}", ""]
            c = field_counts(pool, f)
            lines.append(f"- **{f.label}**: " + " · ".join(f"{v} ({n})" for v, n in c.items()))
        lines.append("")
    return "\n".join(lines)


def list_fields(tax: TaxonomyConfig) -> list:
    """Extraction fields with options (select/multiselect): the facets, profiles and comparison items."""
    return [f for f in tax.fields if f.type in ("select", "multiselect")]


def field_counts(saved: dict[str, dict], field) -> Counter:
    """How many papers chose each value of a list field (options first, then typed-in values)."""
    c: Counter = Counter()
    for ann in saved.values():
        v = (ann.get("fields") or {}).get(field.name)
        c.update(v if isinstance(v, list) else [v] if v not in (None, "") else [])
    return Counter({o: c.get(o, 0) for o in field.options} | dict(c))
