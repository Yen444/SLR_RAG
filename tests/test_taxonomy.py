"""Round 2: taxonomy config, dimension values, rewrites, export and AI suggestions (fake model)."""

import json

import pytest
import yaml

from slr_rag import assist, store, taxonomy
from slr_rag.catalog import scan_papers
from slr_rag.config import DimensionDef, TaxonomyConfig, load_taxonomy

from .conftest import make_pdf


@pytest.fixture
def tax():
    return TaxonomyConfig(
        statuses=["todo", "done"], decisions=["undecided", "include", "exclude"], exclusion_reasons=["off topic"],
        sections=[{"title": "N1", "fields": [{"name": "workflow", "type": "longtext"}]}],
        dimensions=[{"name": "source", "seed": ["data-driven", "knowledge-driven"]},
                    {"name": "mech", "multi": True}, {"name": "tools", "kind": "flexible", "multi": True}],
    )


@pytest.fixture
def two_papers(settings):
    make_pdf(settings.papers_dir / "a.pdf", ["about simulation"], title="Paper A")
    make_pdf(settings.papers_dir / "b.pdf", ["about deep learning"], title="Paper B")
    return scan_papers(settings)


def _save2(settings, paper, tax, **changes):
    store.save(store.default_annotation(paper, tax) | changes, settings.round2())


def test_load_taxonomy_defaults_and_dimensions(tmp_path, monkeypatch, review):
    tax_file, dim_file = tmp_path / "taxonomy.yaml", tmp_path / "dimensions.yaml"
    tax_file.write_text(yaml.safe_dump({"sections": [{"title": "N", "fields": [{"name": "x"}]}]}))
    dim_file.write_text(yaml.safe_dump({"dimensions": [{"name": "d1", "label": "D1 Source"}]}))
    monkeypatch.setenv("SLR_TAXONOMY", str(tax_file))
    monkeypatch.setenv("SLR_DIMENSIONS", str(dim_file))
    t = load_taxonomy(review)
    assert t.decisions == ["undecided", "include", "exclude"] and t.exclusion_reasons == ["off topic"]
    assert [f.section for f in t.fields] == ["N"] and t.dimension("d1").label == "D1 Source"
    assert t.dimension("d1").kind == "taxonomy" and not t.dimension("d1").multi


def test_shipped_round2_config_loads(review):
    t = load_taxonomy(review)
    assert t.fields and t.dimensions and t.decisions[0] == "undecided"


def test_round2_is_a_separate_folder_seeded_from_round1(settings, review, tax, two_papers):
    a, b = two_papers
    old = store.get(a, settings, review) | {"linked_papers": [b.paper_id], "linked_files": ["b"],
                                            "relation_note": "same tool", "tags": ["DES"], "pending": True}
    store.save(old, settings)
    ann = taxonomy.get(a, settings, tax, review)
    assert ann["linked_papers"] == [b.paper_id] and ann["relation_note"] == "same tool" and ann["pending"]
    assert ann["tags"] == [] and ann["dims"] == {} and ann["decision"] == "undecided"  # tags are not carried over
    assert not settings.round2().annotations_dir.exists()  # nothing written until something is saved
    ann["decision"] = "include"
    store.save(ann, settings.round2())
    assert (settings.data_dir / "new_annotations" / f"{a.paper_id}.json").exists()
    assert store.get(a, settings, review)["decision"] == review.decisions[0]  # round 1 unchanged
    assert taxonomy.get(a, settings, tax, review)["decision"] == "include"


def test_vocabulary_and_clean_values(settings, tax, two_papers):
    a, b = two_papers
    _save2(settings, a, tax, dims={"mech": ["DES", "Token game"]})
    saved = store.load_all(settings.round2())
    assert taxonomy.vocabulary(saved, tax.dimension("source")) == ["data-driven", "knowledge-driven"]
    assert taxonomy.vocabulary(saved, tax.dimension("mech")) == ["DES", "Token game"]
    assert taxonomy.clean_values(["des", " token  game", "LSTM"], ["DES", "Token game"], True) == \
        ["DES", "Token game", "LSTM"]
    assert taxonomy.clean_values(["data-driven", "Knowledge-Driven"], ["knowledge-driven"], False) == \
        ["knowledge-driven"]  # one value: the last chosen


def test_rename_move_remove_and_definitions(settings, tax, two_papers):
    a, b = two_papers
    s2 = settings.round2()
    _save2(settings, a, tax, dims={"mech": ["DES", "SIMOD"]})
    _save2(settings, b, tax, dims={"mech": ["discrete-event"], "tools": ["Prosimos"]})
    taxonomy.set_definition(settings, "mech", "DES", "Discrete-event simulation")
    assert taxonomy.rename_value(s2, "mech", "DES", "discrete-event") == 1  # merged into the existing value
    assert taxonomy.counts(store.load_all(s2), "mech")["discrete-event"] == 2
    assert taxonomy.load_definitions(settings) == {"mech": {"discrete-event": "Discrete-event simulation"}}
    assert taxonomy.move_value(s2, "mech", "SIMOD", "tools") == 1
    saved = store.load_all(s2)
    assert saved[a.paper_id]["dims"] == {"mech": ["discrete-event"], "tools": ["SIMOD"]}
    assert taxonomy.remove_value(s2, "tools", "Prosimos") == 1
    assert "tools" not in store.load_all(s2)[b.paper_id]["dims"]  # empty dimensions are dropped
    assert not (settings.data_dir / "annotations").exists()  # round 1 never touched


def test_add_and_update_dimension_writes_yaml(tmp_path, tax):
    path = tmp_path / "dimensions.yaml"
    dim = taxonomy.add_dimension(path, tax, "D8 Simulation horizon!", "Short or long term?", "taxonomy", False)
    assert dim.name == "d8_simulation_horizon"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Taxonomy dimensions")
    dims = [DimensionDef(**d) for d in yaml.safe_load(text)["dimensions"]]
    assert [d.name for d in dims] == ["source", "mech", "tools", "d8_simulation_horizon"]
    assert dims[0].seed == ["data-driven", "knowledge-driven"]
    t2 = tax.model_copy(update={"dimensions": dims})
    taxonomy.update_dimension(path, t2, "mech", label="D4 Mechanism", multi=False)
    d = next(DimensionDef(**x) for x in yaml.safe_load(path.read_text(encoding="utf-8"))["dimensions"]
             if x["name"] == "mech")
    assert d.label == "D4 Mechanism" and not d.multi
    assert taxonomy.name_for("D8 Simulation horizon", ["d8_simulation_horizon"]) == "d8_simulation_horizon_2"


def test_tables_agreement_export_markdown(settings, review, tax, two_papers):
    a, b = two_papers
    store.save(store.get(a, settings, review) | {"approaches": [3], "tags": ["DES"]}, settings)
    _save2(settings, a, tax, decision="include", dims={"source": ["data-driven"], "mech": ["DES"]},
           ai_dims={"source": {"values": ["data-driven"]}, "mech": {"values": ["DES", "LSTM"]}},
           fields={"workflow": "discover then simulate"})
    _save2(settings, b, tax, decision="exclude", decision_reasons=["off topic"])
    saved = store.load_all(settings.round2())
    assert taxonomy.cross(saved, "source", "mech").loc["data-driven", "DES"] == 1
    assert taxonomy.old_vs_new(store.load_all(settings), saved, "approaches", "mech").loc[3, "DES"] == 1
    assert taxonomy.agreement(saved, "source") == (1, 1) and taxonomy.agreement(saved, "mech") == (1, 0)
    assert [d.name for d in taxonomy.empty_dimensions(saved[b.paper_id], tax)] == ["source", "mech"]  # not flexible
    table = taxonomy.export_table(two_papers, settings, review, tax).set_index("filename")
    assert table.loc["a.pdf", "dim_source"] == "data-driven" and table.loc["a.pdf", "workflow"] == "discover then simulate"
    assert table.loc["a.pdf", "r1_tags"] == "DES" and table.loc["b.pdf", "decision"] == "exclude"
    md = taxonomy.markdown(tax, saved, {"source": {"data-driven": "from an event log"}}, only={a.paper_id})
    assert "- **data-driven** (1): from an event log" in md and "- **knowledge-driven** (0)" in md
    assert "## Further characteristics" in md


class FakeStructured:
    def __init__(self, answer):
        self.answer, self.messages = answer, None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.messages = messages
        return self.schema(**self.answer)


def test_suggest_decision_and_dimensions(settings, review, tax, two_papers, monkeypatch):
    a, _ = two_papers
    fake = FakeStructured({"decision": "Exclude", "reasons": ["OFF topic"], "rationale": "not about logs",
                           "evidence": "about simulation", "page": 1})
    monkeypatch.setattr(assist.llm, "chat_model", lambda s, name=None: fake)
    out = assist.suggest_decision(a, settings, tax, context="Round-1 decision: maybe")
    assert out["decision"] == "exclude" and out["reasons"] == ["off topic"]
    system = fake.messages[0].content
    assert "include | exclude" in system and "undecided" not in system and "Round-1 decision: maybe" in system

    answer = {"values": [], "reason": None, "evidence": None, "page": None}
    fake = FakeStructured({"source": answer | {"values": ["Data-Driven", "hybrid"], "reason": "uses a log", "page": 1},
                           "mech": answer | {"values": ["des", "LSTM"]}, "tools": answer})
    monkeypatch.setattr(assist.llm, "chat_model", lambda s, name=None: fake)
    vocab = {"source": ["data-driven", "knowledge-driven"], "mech": ["DES"]}
    out = assist.suggest_dimensions(a, settings, tax, vocab, {"mech": {"DES": "discrete-event"}})
    assert out["source"]["values"] == ["data-driven"] and out["source"]["new"] == []  # one value, canonical
    assert out["mech"] == {"values": ["DES", "LSTM"], "new": ["LSTM"], "reason": None, "evidence": None, "page": None}
    assert "DES (discrete-event)" in fake.messages[0].content
    only = assist.suggest_dimensions(a, settings, tax, vocab, {}, names=["tools"])
    assert list(only) == ["tools"]


def test_context_text(review, tax):
    old = {"decision": "maybe", "tags": ["DES"], "approaches": [8],
           "fields": {review.fields[0].name: review.fields[0].options[0] if review.fields[0].options else "x"}}
    text = assist.context_text(old, review, {"fields": {"workflow": "simulate"}}, tax,
                               [{"number": 8, "name": "data-driven BPS", "description": ""}])
    assert "Round-1 decision: maybe" in text and "8. data-driven BPS" in text and "Round-2 extraction:" in text
    assert json.dumps(text)  # plain text


@pytest.fixture
def htax():
    return TaxonomyConfig(
        statuses=["todo", "done"], decisions=["undecided", "include", "exclude"],
        dimensions=[{"name": "aim", "kind": "hierarchy", "multi": True, "seed": ["generation", "no event data"]},
                    {"name": "source", "kind": "hierarchy", "multi": True},
                    {"name": "time", "not_for": ["no event data"]}, {"name": "tools", "kind": "flexible"}])


def test_hierarchy_cells_applicability_and_tree(htax):
    assert [d.name for d in htax.hierarchy] == ["aim", "source"] and htax.dimension("aim").multi
    saved = {"p1": {"dims": {"aim": ["generation"], "source": ["log"]}},
             "p2": {"dims": {"aim": ["generation"]}},
             "p3": {"dims": {"aim": ["no event data"], "source": ["log"]}}, "p4": {"dims": {}},
             "p5": {"dims": {"aim": ["generation"], "source": ["log", "model"]}}}
    assert taxonomy.cell(saved["p2"], htax) == [["generation"], []]
    assert taxonomy.cell_label(saved["p2"], htax) == "generation › ?" and taxonomy.cell_label(saved["p4"], htax) == ""
    assert taxonomy.cell_label(saved["p5"], htax) == "generation › log + model"
    assert taxonomy.cell_paths(saved["p5"], htax) == [("generation", "log"), ("generation", "model")]
    assert not taxonomy.applicable(htax.dimension("time"), saved["p3"], htax)
    assert [d.name for d in taxonomy.empty_dimensions(saved["p3"], htax)] == []  # time does not apply, tools is free
    assert [d.name for d in taxonomy.empty_dimensions(saved["p1"], htax)] == ["time"]
    table = taxonomy.cells(saved, htax)  # p5 is in two cells
    assert table[["Aim", "Source", "Papers"]].values.tolist() == [["generation", "?", 1], ["generation", "log", 2],
                                                                 ["generation", "model", 1], ["no event data", "log", 1]]
    assert taxonomy.hierarchy_tree(saved, htax)[2:-1] == ["- **generation** (3)", "  - **?** (1)", "  - **log** (2)",
                                                          "  - **model** (1)", "- **no event data** (1)",
                                                          "  - **log** (1)"]  # distinct papers per node


def test_save_dimensions_keeps_kind_and_not_for(tmp_path, htax):
    path = tmp_path / "dimensions.yaml"
    taxonomy.save_dimensions(path, htax.dimensions)
    back = [DimensionDef(**d) for d in yaml.safe_load(path.read_text(encoding="utf-8"))["dimensions"]]
    assert [(d.name, d.kind, d.not_for) for d in back] == [(d.name, d.kind, d.not_for) for d in htax.dimensions]
    taxonomy.save_dimensions(path, [DimensionDef(name="x", seed=["a (b, c)", "d"])])
    assert DimensionDef(**yaml.safe_load(path.read_text(encoding="utf-8"))["dimensions"][0]).seed == ["a (b, c)", "d"]


def test_suggest_dimensions_hierarchy_first_then_facets(settings, htax, two_papers, monkeypatch):
    a, _ = two_papers
    answer = {"values": [], "reason": None, "evidence": None, "page": None}
    calls = []

    class Fake(FakeStructured):
        def invoke(self, messages):
            calls.append((sorted(self.schema.model_fields), messages[0].content))
            names = set(self.schema.model_fields)
            vals = {"aim": ["no event data"], "source": ["log"], "time": ["x"], "tools": ["T"]}
            return self.schema(**{n: answer | {"values": vals[n]} for n in names})

    monkeypatch.setattr(assist.llm, "chat_model", lambda s, name=None: Fake({}))
    out = assist.suggest_dimensions(a, settings, htax, {}, {})
    assert [c[0] for c in calls] == [["aim", "source"], ["tools"]]  # time skipped: no event data
    assert "levels of a hierarchy" in calls[0][1] and "Aim: no event data > Source: log" in calls[1][1]
    assert set(out) == {"aim", "source", "tools"}
    calls.clear()  # facets only: the saved cell decides what applies
    assist.suggest_dimensions(a, settings, htax, {}, {}, names=["time", "tools"], cell={"aim": ["generation"]})
    assert [c[0] for c in calls] == [["time", "tools"]] and "Aim: generation" in calls[0][1]


def test_values_without_papers_add_rename_move_remove(tmp_path, settings, htax, two_papers):
    a, _ = two_papers
    path = tmp_path / "dimensions.yaml"
    taxonomy.save_dimensions(path, htax.dimensions)

    def reload():
        return htax.model_copy(update={"dimensions": [DimensionDef(**d) for d in
                                                      yaml.safe_load(path.read_text(encoding="utf-8"))["dimensions"]]})

    assert taxonomy.add_value(path, htax, {}, "aim", "  Data  augmentation ") == "Data augmentation"
    t = reload()
    assert t.dimension("aim").seed == ["generation", "no event data", "Data augmentation"]
    assert taxonomy.add_value(path, t, {}, "aim", "GENERATION") == "generation"  # existing one, not added twice
    assert reload().dimension("aim").seed == t.dimension("aim").seed
    taxonomy.rename_seed(path, t, "aim", "generation", "data generation")
    t = reload()
    assert t.dimension("aim").seed == ["data generation", "no event data", "Data augmentation"]
    taxonomy.move_seed(path, t, "aim", "Data augmentation", "source")
    t = reload()
    assert "Data augmentation" not in t.dimension("aim").seed and t.dimension("source").seed == ["Data augmentation"]
    taxonomy.remove_seed(path, t, "source", "Data augmentation")
    assert reload().dimension("source").seed == []
    # a value typed on a paper is in the vocabulary (and so in the overview) without being a seed
    saved = {a.paper_id: {"dims": {"source": ["event log"]}}}
    assert taxonomy.vocabulary(saved, reload().dimension("source")) == ["event log"]



def test_list_fields_counts_and_markdown(tax):
    t = tax.model_copy(update={"fields": [*tax.fields, *TaxonomyConfig(
        statuses=["todo"], decisions=["u"], sections=[{"title": "R3", "fields": [
            {"name": "technique", "type": "multiselect", "options": ["DES", "ASP"], "open": True},
            {"name": "state", "type": "select", "options": ["empty", "current"]}]}]).fields]})
    assert [f.name for f in taxonomy.list_fields(t)] == ["technique", "state"]
    saved = {"a": {"fields": {"technique": ["DES", "LSTM"], "state": "empty"}}, "b": {"fields": {"technique": ["DES"]}}}
    assert dict(taxonomy.field_counts(saved, t.fields[1])) == {"DES": 2, "ASP": 0, "LSTM": 1}
    md = taxonomy.markdown(t, saved, {})
    assert "## Facets, perspective profile and comparison (from the extraction)" in md
    assert "- **Technique**: DES (2) · ASP (0) · LSTM (1)" in md and "empty (1) · current (0)" in md


def test_normalize_maps_options_without_their_brackets():
    from slr_rag.config import FieldDef
    from slr_rag.extraction import _normalize

    f = FieldDef(name="t", type="multiselect", options=["resource-constrained (queues, calendars)", "order only"])
    assert _normalize(f, ["Resource-constrained", "order  only", "LSTM"]) == \
        ["resource-constrained (queues, calendars)", "order only", "LSTM"]


def test_start_from_round1_copies_decisions(tax):
    ex = taxonomy.start_from_round1({"decision": "exclude", "decision_reasons": ["off topic"], "decision_note": "n",
                                     "pending": True}, tax)
    assert ex == {"decision": "exclude", "decision_reasons": ["off topic"], "decision_note": "n", "pending": True}
    inc = taxonomy.start_from_round1({"decision": "include", "decision_reasons": ["stale"]}, tax)
    assert inc == {"decision": "include", "decision_reasons": []}  # reasons only for exclude
    maybe = taxonomy.start_from_round1({"decision": "maybe", "decision_reasons": ["unclear"], "decision_note": "?"}, tax)
    assert maybe == {"decision_note": "?"}  # not a round-2 decision: stays undecided
