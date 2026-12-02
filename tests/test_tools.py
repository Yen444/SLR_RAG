from types import SimpleNamespace

import pytest

from slr_rag import tools


def test_record_fills_gaps_only_and_moves_tools_between_tables(tmp_path):
    s = SimpleNamespace(data_dir=tmp_path)
    tools.record(s, "Simod", "p1", "uses", usage="baseline")
    (t,) = tools.load_tools(s)
    assert t["originals"] == [] and t["used_by"] == ["p1"]  # external so far
    tools.record(s, "simod", "p2", "introduces", link="https://x.org", usage="other", availability="available")
    (t,) = tools.load_tools(s)
    assert t["originals"] == ["p2"] and t["main"] == "p2" and t["usage"] == "baseline"  # kept
    assert t["link"] == "https://x.org" and t["availability"] == "available"
    tools.record(s, "Simod", "p1", "introduces")  # an original paper is not also listed as a user
    assert tools.load_tools(s)[0]["used_by"] == []
    with pytest.raises(ValueError):
        tools.save_tool(s, {"name": "SIMOD"})


def test_group_ids_are_not_reused(tmp_path):
    s = SimpleNamespace(data_dir=tmp_path)
    papers = [{"paper_id": "a", "note": "original"}, {"paper_id": "b", "note": "extends 1"}]
    first = tools.save_group(s, {"papers": papers, "main": "b"})
    tools.delete_group(s, first)
    assert tools.save_group(s, {"papers": papers, "main": "zz"}) != first
    assert tools.load_groups(s)[0]["main"] == ""
