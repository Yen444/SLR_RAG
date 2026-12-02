import pytest

from slr_rag import pipeline

ROWS = [
    {"inputs": "parameters", "action": "random generation", "output": "model", "phase": "build", "origin": "inherited"},
    {"inputs": "model; number of cases", "action": 'play "out"', "output": "log", "phase": "generate", "origin": "new"},
    {"inputs": "log", "action": "compare", "output": "scores", "phase": "evaluate", "origin": None},
    {"inputs": None, "action": "", "output": float("nan")},
]


def test_clean_and_draw():
    steps = pipeline.clean(ROWS)
    assert len(steps) == 3 and steps[1]["inputs"] == ["model", "number of cases"] and steps[2]["origin"] == "not stated"
    assert pipeline.clean(steps) == steps  # saved steps stay as they are
    assert pipeline.node_kinds(steps) == {"parameters": "input", "model": "built", "number of cases": "input",
                                          "log": "result", "scores": "evaluation"}
    dot = pipeline.to_dot(steps)
    assert 'play \\"out\\"' in dot and dot.count("->") == 4 and 'style="dashed"' in dot


def test_question_is_drawn_as_decision():
    steps = pipeline.clean([{"inputs": "x", "action": "check", "output": "Applies?", "phase": "generate"},
                            {"inputs": "Applies?", "action": "yes", "output": "view", "phase": "generate"}])
    assert pipeline.to_dot(steps).count("shape=diamond") == 1


def test_detail_lines_and_unlabelled_connector():
    dot = pipeline.to_dot(pipeline.clean([{"inputs": "Log | activities only", "action": "", "output": "out"}]))
    assert 'label="Log' + chr(92) + 'nactivities only"' in dot and "[not stated]" not in dot  # chr(92) + n: DOT line break


def test_half_filled_step_is_refused():
    with pytest.raises(ValueError, match="Step 1"):
        pipeline.clean([{"inputs": "a", "action": "x", "output": ""}])
