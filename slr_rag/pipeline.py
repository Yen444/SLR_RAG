"""A paper's workflows as short lists of steps, drawn as Graphviz diagrams: annotation key `pipeline` = the whole
approach, `pipeline_core` = the main mechanism (how events are created or changed).

A step: {"inputs": [names], "action": str, "output": name, "phase": PHASES, "origin": ORIGINS}. Boxes with the
same name are one box; a name ending in "?" is a decision (diamond); " | " in a name starts a new line in its box (detail lines). The first input is the main one (its arrow carries the action); the others are side inputs.
"""

import textwrap

PHASES = ["build", "generate", "evaluate"]
ORIGINS = ["new", "adapted", "inherited", "not stated"]
COLORS = {"new": "#1d4ed8", "adapted": "#b45309", "inherited": "#6b7280", "not stated": "#111827"}
EVAL = "#9ca3af"


def clean(rows: list[dict]) -> list[dict]:
    """Editor rows -> steps. Inputs may be a "; " separated string. Empty rows are dropped, half-filled ones refused."""
    steps = []
    for number, row in enumerate(rows, 1):
        raw = row.get("inputs")
        raw = raw.split(";") if isinstance(raw, str) else (raw if isinstance(raw, list) else [])
        inputs = [x.strip() for x in raw if x and x.strip()]
        action, output = (str(row.get(k) or "").strip() if isinstance(row.get(k), str) else ""
                          for k in ("action", "output"))
        if not (inputs or action or output):
            continue
        if not inputs or not output:
            raise ValueError(f"Step {number} needs at least one input and an output.")
        phase = row.get("phase") if row.get("phase") in PHASES else "build"
        origin = row.get("origin") if row.get("origin") in ORIGINS else "not stated"
        steps.append({"inputs": inputs, "action": action, "output": output, "phase": phase, "origin": origin})
    return steps


def _quote(text: str, width: int) -> str:
    lines = [line for part in text.split(" | ") for line in textwrap.wrap(part, width)] or [""]
    return '"' + "\\n".join(line.replace("\\", "\\\\").replace('"', '\\"') for line in lines) + '"'


def node_kinds(steps: list[dict]) -> dict[str, str]:
    """name -> "input" (supplied: no step produces it) | "built" | "result" (the generated data) | "evaluation"."""
    produced = {s["output"]: s["phase"] for s in steps}
    results = {s["output"] for s in steps if s["phase"] == "generate"}
    used = {i for s in steps if s["phase"] == "generate" for i in s["inputs"]}
    kinds = {}
    for step in steps:
        for name in [*step["inputs"], step["output"]]:
            if name not in produced:
                kinds[name] = "input"
            elif produced[name] == "evaluate":
                kinds[name] = "evaluation"
            elif name in results and name not in used:  # an intermediate of a later generation step is "built"
                kinds[name] = "result"
            else:
                kinds[name] = "built"
    return kinds


NODE_STYLE = {
    "input": 'shape=box, style="rounded,filled", fillcolor="#f3f4f6", color="#6b7280"',
    "built": 'shape=box, style="filled", fillcolor="#ffffff", color="#111827"',
    "result": 'shape=box, style="filled,bold", fillcolor="#dbeafe", color="#1d4ed8", peripheries=2',
    "evaluation": f'shape=box, style="dashed", color="{EVAL}", fontcolor="#4b5563"',
}


DECISION_STYLE = 'shape=diamond, style="filled", fillcolor="#fef9c3", color="#111827", margin="0.02,0.02"'


def to_dot(steps: list[dict]) -> str:
    ids: dict[str, str] = {}
    lines = ["digraph pipeline {", 'rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.35;',
             'node [fontname="Helvetica", fontsize=11, margin="0.15,0.07"];',
             'edge [fontname="Helvetica", fontsize=10, arrowsize=0.7];']
    for name, kind in node_kinds(steps).items():
        ids[name] = f"n{len(ids)}"
        decision = name.endswith("?")
        style = DECISION_STYLE if decision else NODE_STYLE[kind]
        lines.append(f"{ids[name]} [label={_quote(name, 22 if decision else 34)}, {style}];")
    for step in steps:
        evaluation = step["phase"] == "evaluate"
        color = EVAL if evaluation else COLORS[step["origin"]]
        dashed = ', style="dashed"' if evaluation else ""
        for position, name in enumerate(step["inputs"]):
            if position == 0 and step["action"]:  # a plain connector (no action) has no label
                extra = f", label={_quote(step['action'], 30)}, fontcolor=\"{color}\", penwidth=1.6"
            else:
                extra = ", penwidth=1.6" if position == 0 else ", arrowhead=vee, penwidth=0.8"
            lines.append(f'{ids[name]} -> {ids[step["output"]]} [color="{color}"{dashed}{extra}];')
    return "\n".join([*lines, "}"])
