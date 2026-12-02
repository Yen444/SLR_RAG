"""Smoke test of the Streamlit UI (no OpenAI/Gemini calls, no PDF.js download)."""

import json

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from slr_rag import viewer
from slr_rag.config import ROOT, load_review

from .conftest import MODELS, make_pdf


@pytest.fixture(autouse=True)
def _isolate_viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(viewer, "ensure_pdfjs", lambda: None)
    monkeypatch.setattr(viewer, "PDF_DIR", tmp_path / "static_pdf")


def _app(tmp_path, monkeypatch, files=("p0.pdf", "p1.pdf"), csvs=None, review_round=1):
    """csvs: {"science_direct/results.csv": [row dicts]}, written inside the papers folder."""
    papers = tmp_path / "papers"
    for i, name in enumerate(files):
        (papers / name).parent.mkdir(parents=True, exist_ok=True)
        make_pdf(papers / name, [f"content of paper {i}", "second page"], title=f"Paper number {i} about things")
    papers.mkdir(exist_ok=True)
    settings_file = tmp_path / "settings.yaml"
    for rel, rows in (csvs or {}).items():
        pd.DataFrame(rows).to_csv(papers / rel, index=False, encoding="utf-8-sig")
    settings_file.write_text(yaml.safe_dump({"papers_dir": str(papers), "data_dir": str(tmp_path / "data"),
                                             "review_round": review_round, **MODELS}))
    monkeypatch.setenv("SLR_SETTINGS", str(settings_file))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _annotations(tmp_path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "data" / "annotations").glob("*.json")]


def _header(at, slot=1) -> tuple[str, str]:
    """(title, file name) shown in the header bar above the PDF."""
    import re

    value = next(h.proto.body for h in at.html if 'class="paper-head"' in h.proto.body)
    title, file = re.search(r'<b title="[^"]*">(.*?)</b><span>(.*?)</span>', value).groups()
    return title, file


def _header_title(at, slot=1) -> str:
    return f"**{_header(at, slot)[0]}**"


def test_app_renders_and_saves_status(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(s for s in at.selectbox if s.label == "Status").set_value("done").run()
    assert not at.exception
    assert _annotations(tmp_path)[0]["status"] == "done"


def test_decision_reason_fields_save(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    reasons = next(m for m in at.multiselect if m.label == "Exclusion reasons")
    assert reasons.disabled  # only for the exclude and unsure decisions
    next(s for s in at.selectbox if s.label == "Decision").set_value("exclude").run()
    first, second = load_review().exclusion_reasons[:2]  # the shipped config/review.yaml
    next(m for m in at.multiselect if m.label == "Exclusion reasons").set_value([second, first]).run()
    next(t for t in at.text_input if t.label == "Decision note").set_value("same data as another paper").run()
    assert not any(t.label == "Reason (optional)" for t in at.text_input)
    assert not at.exception
    (ann,) = _annotations(tmp_path)
    assert ann["decision"] == "exclude" and ann["decision_reasons"] == [second, first]  # order kept
    assert ann["decision_note"] == "same data as another paper"
    next(s for s in at.selectbox if s.label == "Decision").set_value("maybe").run()  # unsure: same reasons
    reasons = next(m for m in at.multiselect if m.label == "Unsure reasons")
    assert not reasons.disabled and reasons.value == [second, first]
    next(s for s in at.selectbox if s.label == "Decision").set_value("include").run()  # changed back: saved again
    (ann,) = _annotations(tmp_path)
    assert ann["decision"] == "include" and ann["decision_reasons"] == []


def test_related_paper_from_another_database(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("gs/a.pdf", "sd/b.pdf", "sd/c.pdf"))
    assert any(c.value == "**Related papers (0)**" for c in at.caption)  # the list is shown even when empty
    assert any(c.value == "None yet." for c in at.caption)
    assert not any(s.label == "Paper" for s in at.selectbox)  # pickers only after "Add related paper"
    next(b for b in at.button if b.label == "Add related paper").click().run()
    paper = next(s for s in at.selectbox if s.label == "Paper")
    assert paper.disabled  # choose the database first
    next(s for s in at.selectbox if s.label == "Database").set_value("sd").run()
    paper = next(s for s in at.selectbox if s.label == "Paper")
    assert not paper.disabled and len(paper.options) == 2
    paper.set_value(paper.options[0]).run()  # the option is the paper's title
    assert not at.exception
    links = {a["filename"]: a["linked_papers"] for a in _annotations(tmp_path)}
    assert len(links["gs/a.pdf"]) == 1 and len(links["sd/b.pdf"]) == 1  # both directions
    assert any(c.value == "**Related papers (1)**" for c in at.caption)  # the chosen paper appears in the list
    assert not any(c.value == "None yet." for c in at.caption)
    assert not any(s.label == "Paper" for s in at.selectbox)  # pickers closed again
    assert any(c.value in ("b", "c") for c in at.caption)  # the file name, next to the title
    next(b for b in at.button if b.label == "Add related paper").click().run()
    next(s for s in at.selectbox if s.label == "Database").set_value("sd").run()
    assert len(next(s for s in at.selectbox if s.label == "Paper").options) == 1  # linked one is not offered again
    assert not any(t.label == "Relation note" for t in at.text_input)  # box only after the button
    next(b for b in at.button if b.label == "Add relation note").click().run()
    next(t for t in at.text_input if t.label == "Relation note").set_value("extends the same simulator").run()
    ann = next(a for a in _annotations(tmp_path) if a["filename"] == "gs/a.pdf")
    assert ann["relation_note"] == "extends the same simulator"
    assert not any(t.label == "Relation note" for t in at.text_input)  # closed after saving
    assert any(c.value == "extends the same simulator" for c in at.caption)  # shown as text
    assert any(b.label == "Edit relation note" for b in at.button)


def test_extraction_form_saves(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    labels = [e.label for e in at.expander]
    assert any(l.startswith("**A. General information** · 0/5") for l in labels)
    sections = [l.split("**")[1] for l in labels if l.startswith("**")]
    assert sections[:5] == ["A. General information", "B. Input", "C. Output", "D. Methodology", "E. Configurability"]
    next(s for s in at.selectbox if s.label == "A1. Application domain").set_value("Domain-specific")
    next(t for t in at.text_input if t.label == "Domain (if domain-specific)").set_value("healthcare")
    next(m for m in at.multiselect if m.label == "A3. Target application").set_value(["Process discovery"])
    next(t for t in at.text_area if t.label == "D1. Core mechanism").set_value("Discrete-event simulation.")
    next(b for b in at.button if b.label == "💾 Save").click().run()
    assert not at.exception
    fields = _annotations(tmp_path)[0]["fields"]
    assert fields["application_domain"] == "Domain-specific" and fields["application_domain_specify"] == "healthcare"
    assert fields["target_application"] == ["Process discovery"]
    assert fields["core_mechanism"] == "Discrete-event simulation."
    assert any(l.startswith("**A. General information** · 2/5") for l in (e.label for e in at.expander))


def _list_rows(at) -> list:
    return [b for b in at.button if (b.key or "").startswith("list_")]


def _list_titles(at) -> list[str]:
    return [b.label.split(". ", 1)[1] for b in _list_rows(at)]


def _open_db(at, db="_top"):
    """Click a database row ("_top" = PDFs directly in papers/)."""
    at.button(key=f"db_{db}").click().run()
    return at


def _db_rows(at) -> list[str]:
    return [b.label for b in at.button if (b.key or "").startswith("db_")]


def test_databases_listed_and_opened_on_click(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("sd/a.pdf", "gs/b.pdf", "gs/c.pdf"))
    assert _db_rows(at) == ["gs · 2", "sd · 1"] and not _list_rows(at)
    assert _header_title(at)  # a paper is open anyway
    _open_db(at, "gs")
    assert len(_list_rows(at)) == 2
    assert at.segmented_control(key="status_view").options[0] == "All · 2"  # counts for the open database
    _open_db(at, "gs")  # click again: closed
    assert not _list_rows(at)
    at.text_input(key="list_query").set_value("number").run()  # search with no database open: all databases
    assert len(_list_rows(at)) == 3


def test_paper_list_and_prev_next(tmp_path, monkeypatch):
    at = _open_db(_app(tmp_path, monkeypatch, files=("a.pdf", "b.pdf", "c.pdf")))
    assert _list_titles(at) == [f"Paper number {i} about things" for i in range(3)]
    assert _header_title(at) == "**Paper number 0 about things**"
    _list_rows(at)[2].click().run()
    assert _header_title(at) == "**Paper number 2 about things**"
    assert [b.proto.type for b in _list_rows(at)] == ["tertiary", "tertiary", "primary"]  # open paper highlighted
    at.button(key="next_1").click().run()  # wraps around
    assert _header_title(at) == "**Paper number 0 about things**"
    at.button(key="prev_1").click().run()
    assert _header_title(at) == "**Paper number 2 about things**"


def test_subfolders_belong_to_their_database(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("top.pdf", "sd/x.pdf", "sd/pdfs/y.pdf"))
    assert _db_rows(at) == ["(top level) · 1", "sd · 2"]
    _open_db(at, "sd")
    assert [c.value for c in at.caption if c.value.startswith("📁")] == ["📁 sd", "📁 sd/pdfs"]
    assert not at.exception


def test_status_counts_filter_list(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("a.pdf", "b.pdf", "c.pdf"))
    view = at.segmented_control(key="status_view")
    assert view.value == "todo"  # every session starts on the todo papers
    assert view.options == ["All · 3", "Todo · 3", "In progress · 0", "Done · 0", "Pending · 0"]
    assert at.segmented_control(key="decision_view").options == ["Include · 3", "Exclude · 0", "Maybe · 0"]
    next(s for s in at.selectbox if s.label == "Status").set_value("done").run()
    view = at.segmented_control(key="status_view")
    assert view.options == ["All · 3", "Todo · 2", "In progress · 0", "Done · 1", "Pending · 0"]
    _open_db(at)
    assert _list_titles(at) == ["Paper number 1 about things", "Paper number 2 about things"]  # done one left
    at.segmented_control(key="status_view").set_value("done").run()
    assert _db_rows(at) == ["(top level) · 1"]
    assert _list_titles(at) == ["Paper number 0 about things"]
    at.segmented_control(key="status_view").set_value("in_progress").run()
    assert not _list_rows(at) and any("No papers match" in c.value for c in at.caption)

    # decisions don't hide papers from the status lists; the two rows combine
    next(s for s in at.selectbox if s.label == "Decision").set_value("maybe").run()  # paper 0, still done
    at.segmented_control(key="status_view").set_value("done").run()
    assert _list_titles(at) == ["Paper number 0 about things · maybe"]
    assert at.segmented_control(key="decision_view").options == ["Include · 0", "Exclude · 0", "Maybe · 1"]
    at.segmented_control(key="decision_view").set_value("include").run()
    assert not _list_rows(at)
    assert at.segmented_control(key="status_view").options == ["All · 2", "Todo · 2", "In progress · 0",
                                                               "Done · 0", "Pending · 0"]  # includes only
    at.segmented_control(key="status_view").set_value("__all__").run()  # All + Include: every included paper
    assert len(_list_rows(at)) == 2
    at.segmented_control(key="decision_view").set_value(None).run()
    assert len(_list_rows(at)) == 3


def test_new_session_opens_first_todo_paper(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("a.pdf", "b.pdf"))
    next(s for s in at.selectbox if s.label == "Status").set_value("done").run()  # paper 0 done
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)  # a new session, like a refresh
    at.run()
    assert not at.exception
    assert at.segmented_control(key="status_view").value == "todo"
    assert _header_title(at) == "**Paper number 1 about things**"


def test_pending_mark_note_and_list(tmp_path, monkeypatch):
    at = _open_db(_app(tmp_path, monkeypatch, files=("a.pdf", "b.pdf", "c.pdf")))
    _list_rows(at)[1].click().run()
    assert not any(t.label == "🕓 Pending note" for t in at.text_input)  # only for pending papers
    next(b for b in at.button if (b.key or "").startswith("pending_1_")).click().run()
    (ann,) = _annotations(tmp_path)
    assert ann["pending"] is True
    next(t for t in at.text_input if t.label == "🕓 Pending note").set_value("read section 4").run()
    assert _annotations(tmp_path)[0]["pending_note"] == "read section 4"
    view = at.segmented_control(key="status_view")
    assert view.options == ["All · 3", "Todo · 2", "In progress · 0", "Done · 0", "Pending · 1"]
    assert _list_titles(at) == ["Paper number 0 about things", "Paper number 2 about things"]  # out of todo
    view.set_value(None).run()
    assert "🕓 Todo · Paper number 1 about things" in _list_titles(at)  # still under All, with its status
    at.segmented_control(key="status_view").set_value("__pending__").run()
    assert _list_titles(at) == ["🕓 Todo · Paper number 1 about things"]
    assert _list_rows(at)[0].help == "read section 4"  # the note as tooltip
    next(s for s in at.selectbox if s.label == "Status").set_value("in_progress").run()
    at.segmented_control(key="status_view").set_value("in_progress").run()
    assert _list_titles(at) == ["🕓 In progress · Paper number 1 about things"]  # only todo leaves out pending
    next(b for b in at.button if (b.key or "").startswith("pending_1_")).click().run()  # unmark
    (ann,) = _annotations(tmp_path)
    assert ann["pending"] is False and ann["pending_note"] == "read section 4"  # note kept
    assert _list_titles(at) == ["Paper number 1 about things"]
    next(s for s in at.selectbox if s.label == "Status").set_value("todo").run()
    at.segmented_control(key="status_view").set_value("todo").run()
    assert len(_list_rows(at)) == 3  # back in todo


def test_compare_mode(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    at.toggle(key="compare").set_value(True).run()
    assert not at.exception
    assert at.button(key="prev_2")
    before = (at.session_state["slot1"], at.session_state["slot2"])
    assert before[0] != before[1]
    at.button(key="swap").click().run()
    assert (at.session_state["slot1"], at.session_state["slot2"]) == before[::-1]


def test_model_picker_and_key_warning(tmp_path, monkeypatch):
    for env in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr("slr_rag.config.load_dotenv", lambda *a, **k: None)  # ignore the real .env
    at = _app(tmp_path, monkeypatch)
    picker = at.selectbox(key="chat_model_name")
    assert picker.value == "gem" and picker.options == ["gem (gemini-2.5-flash)", "gpt (gpt-5-mini)"]
    assert [w.value for w in at.warning] == ["`GOOGLE_API_KEY` is not set. Add it to `.env` to use AI features."]
    picker.set_value("gpt").run()
    assert len(at.warning) == 2  # OpenAI for chat + Google for embeddings


def test_empty_folder(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=())
    assert any("No PDFs found" in i.value for i in at.info)


def test_viewer_url(settings):
    make_pdf(settings.papers_dir / "a.pdf", ["x"])
    from slr_rag.catalog import scan_papers

    (paper,) = scan_papers(settings)
    url = viewer.viewer_url(paper)
    assert url == f"/app/static/pdfjs/web/viewer.html?v=nolabels&file=%2Fapp%2Fstatic%2Fpdf%2F{paper.paper_id}.pdf"
    assert (viewer.PDF_DIR / f"{paper.paper_id}.pdf").exists()
    jump = viewer.viewer_url(paper, page=3, search="randomised trial", nonce=7)
    assert jump.endswith("#page=3&search=randomised%20trial&phrase=true&n=7")


def test_pdfjs_shows_physical_page_numbers(tmp_path, monkeypatch):
    web = tmp_path / "pdfjs" / "web"
    web.mkdir(parents=True)
    (web / "viewer.html").write_text('<script src="viewer.mjs" type="module"></script>')
    (web / "viewer.mjs").write_text("  disablePageLabels: {\n    value: false,\n  },\n    disablePageLabels: false,\n")
    monkeypatch.setattr(viewer, "PDFJS_DIR", tmp_path / "pdfjs")
    viewer._disable_page_labels()  # ensure_pdfjs itself is stubbed in this module
    js = (web / "viewer.mjs").read_text()
    assert "false" not in js and js.count("true") == 2
    assert 'src="viewer.mjs?v=nolabels"' in (web / "viewer.html").read_text()  # bypass the browser cache


def test_related_papers_list_their_authors(tmp_path, monkeypatch):
    rows = [{"item_id": "sd_1", "title": "First", "author": "Nai, Roberto and Sulis, Emilio", "pdf_filename": "sd_1.pdf"},
            {"item_id": "sd_2", "title": "Second", "author": "Lee, Sam", "pdf_filename": "sd_2.pdf"},
            {"item_id": "sd_3", "title": "Third", "author": "", "pdf_filename": "sd_3.pdf"}]
    at = _app(tmp_path, monkeypatch, csvs={"sd/results.csv": rows}, files=("sd/sd_1.pdf", "sd/sd_2.pdf", "sd/sd_3.pdf"))
    _open_db(at, "sd")
    _list_rows(at)[1].click().run()
    assert _header(at)[0] == "Second"
    for title in ("First", "Third"):
        next(b for b in at.button if b.label == "Add related paper").click().run()
        next(s for s in at.selectbox if s.label == "Database").set_value("sd").run()
        next(s for s in at.selectbox if s.label == "Paper").set_value(title).run()
    assert not at.exception, at.exception
    rows = [m.value for m in at.markdown if m.value.startswith("🔗")]
    assert rows == ["🔗 First (Nai, Roberto; Sulis, Emilio)", "🔗 Third"]  # no brackets without authors


def test_author_tab_finds_other_papers_across_databases(tmp_path, monkeypatch):
    sd = [{"item_id": "sd_1", "title": "Zebra", "author": "Wil M.P. {van der Aalst} and Sam Lee", "pdf_filename": "sd_1.pdf"},
          {"item_id": "sd_2", "title": "Other", "author": "Sam Lee", "pdf_filename": "sd_2.pdf"}]
    gs = [{"item_id": "gs_1", "title": "Apple", "author": "G Li, WMP van der Aalst", "pdf_filename": "gs_1.pdf"},
          {"item_id": "gs_2", "title": "Current", "author": "W van der Aalst", "pdf_filename": "gs_2.pdf"}]
    at = _app(tmp_path, monkeypatch, csvs={"sd/results.csv": sd, "gs/results.csv": gs},
              files=("sd/sd_1.pdf", "sd/sd_2.pdf", "gs/gs_1.pdf", "gs/gs_2.pdf"))
    _open_db(at, "gs")
    _list_rows(at)[1].click().run()
    assert _header(at)[0] == "Current"
    author = next(t for t in at.text_input if t.label == "Author")
    author.set_value("Wil Aalst").run()  # not in any author column as written
    assert any(c.value.startswith("0 other papers") for c in at.caption)
    next(t for t in at.text_input if t.label == "Author").set_value("VAN DER aalst").run()
    assert not at.exception, at.exception
    rows = [m.value for m in at.markdown if "Aalst" in m.value and not m.value.startswith("<")]
    assert rows == ["Apple (G Li; WMP van der Aalst)", "Zebra (Wil M.P. {van der Aalst}; Sam Lee)"]  # not itself
    assert any(c.value.startswith("2 other papers") for c in at.caption)
    next(b for b in at.button if "link_author" in b.key).click().run()
    assert not at.exception, at.exception


def test_csv_mode_lists_only_screened_papers_and_excluded_view(tmp_path, monkeypatch):
    sd = [
        {"item_id": "sd_1", "title": "Screened paper one", "author": "Nai, Roberto", "year": "2025",
         "doi": "10.1/x", "pdf_filename": "sd_1_included.pdf", "note": "check method"},
        {"item_id": "sd_2", "title": "Screened paper two", "author": "", "year": "", "doi": "",
         "pdf_filename": "", "note": ""},
        {"item_id": "sd_9", "title": "Not downloaded", "author": "", "year": "", "doi": "",
         "pdf_filename": "sd_9_included.pdf", "note": ""},
    ]
    gs = [{"item_id": "gs_1", "title": "Scholar paper", "pdf_filename": "gs_1_included.pdf"}]
    at = _app(tmp_path, monkeypatch, csvs={"sd/results.csv": sd, "gs/results.csv": gs},
              files=("sd/sd_1_included.pdf", "sd/sd_2.pdf", "sd/unrelated.pdf", "gs/gs_1_included.pdf"))
    assert _db_rows(at) == ["gs · 1", "sd · 2"]  # unrelated.pdf is not in the CSV
    _open_db(at, "sd")
    assert _list_titles(at) == ["Screened paper one", "Screened paper two"]  # titles from the CSV
    _list_rows(at)[0].click().run()
    assert _header(at) == ("Screened paper one", "sd_1_included.pdf")  # title from the CSV + file name only
    assert any("1 CSV row(s) without a PDF" in e.label for e in at.expander)

    next(s for s in at.selectbox if s.label == "Decision").set_value("exclude").run()
    assert at.segmented_control(key="status_view").options[0] == "All · 2"  # in the open database
    assert at.segmented_control(key="decision_view").options[1] == "Exclude · 1"
    at.segmented_control(key="decision_view").set_value("exclude").run()
    assert _list_titles(at) == ["Screened paper one · exclude"]
    reviewed = pd.read_csv(tmp_path / "data" / "reviewed" / "sd" / "results_reviewed.csv", dtype=str)
    assert reviewed.set_index("item_id").loc["sd_1", "final_decision"] == "excluded"  # updated copy kept current
    assert not at.exception


def _fake_ai(monkeypatch):
    result = {"main_goal": {"value": "Simulate logs.", "evidence": "we simulate logs", "page": 2},
              "target_application": {"value": ["Other (specify)"], "specify": "teaching", "evidence": "x", "page": 1}}
    monkeypatch.setattr("slr_rag.extraction.suggest", lambda *a, **k: result)


def _ai_saved(tmp_path) -> list[dict]:
    return [a.get("ai_suggestions") for a in _annotations(tmp_path)] if (tmp_path / "data" / "annotations").exists() else []


def test_fill_with_ai_is_only_saved_with_save(tmp_path, monkeypatch):
    _fake_ai(monkeypatch)
    at = _app(tmp_path, monkeypatch)
    next(b for b in at.button if b.label == "✨ Fill with AI").click().run()
    assert not at.exception
    assert not any(_ai_saved(tmp_path))  # nothing on disk yet
    assert next(t for t in at.text_area if t.label == "A2. Main goal").value == "Simulate logs."
    assert next(t for t in at.text_input if t.label == "Other (specify)").value == "teaching"
    assert any(e.label == "🔍 Show evidence in the PDF" for e in at.expander)  # quotes usable before saving
    next(b for b in at.button if b.label == "💾 Save").click().run()
    (ann,) = _annotations(tmp_path)
    assert ann["fields"]["main_goal"] == "Simulate logs."
    assert ann["ai_suggestions"]["main_goal"]["page"] == 2 and ann["ai_model"] == "gem"


def test_fill_with_ai_discard_saves_nothing(tmp_path, monkeypatch):
    _fake_ai(monkeypatch)
    at = _app(tmp_path, monkeypatch)
    next(b for b in at.button if b.label == "✨ Fill with AI").click().run()
    next(b for b in at.button if b.label == "Discard unsaved").click().run()
    assert not any(_ai_saved(tmp_path))
    assert next(t for t in at.text_area if t.label == "A2. Main goal").value == ""
    assert not any(e.label == "🔍 Show evidence in the PDF" for e in at.expander)


def test_copy_extraction_from_the_other_paper(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    at.toggle(key="compare").set_value(True).run()
    left, right = at.session_state["slot1"], at.session_state["slot2"]

    def widget(kind, pid, name):
        return next(w for w in getattr(at, kind) if (w.key or "").startswith("fld_") and f"_{pid}_" in w.key
                    and w.key.endswith(f"_{name}"))

    def save(pid):
        slot = 1 if pid == left else 2
        next(b for b in at.button if b.label == "💾 Save" and f"form_{slot}_{pid}" in b.key).click().run()
        assert not at.exception, at.exception

    assert at.button(key=f"copyfrom_2_{right}").disabled  # left paper is empty
    widget("text_area", right, "core_mechanism").set_value("Right only.")
    widget("text_input", right, "application_domain_specify").set_value("finance")
    save(right)
    widget("text_area", left, "main_goal").set_value("Left goal.")
    widget("multiselect", left, "target_application").set_value(["Process discovery"])
    widget("selectbox", left, "application_domain").set_value("General-purpose")
    save(left)

    at.button(key=f"copyfrom_2_{right}").click().run()
    assert not at.exception, at.exception
    saved = {a["paper_id"]: a["fields"] for a in _annotations(tmp_path)}
    assert not saved[right].get("main_goal")  # only in the form so far
    assert widget("text_area", right, "main_goal").value == "Left goal."
    save(right)
    saved = {a["paper_id"]: a["fields"] for a in _annotations(tmp_path)}
    assert saved[right]["main_goal"] == "Left goal." and saved[right]["target_application"] == ["Process discovery"]
    assert saved[right]["core_mechanism"] == "Right only."  # empty on the left: kept
    assert saved[right]["application_domain_specify"] is None  # goes along with its field
    assert saved[left]["core_mechanism"] is None


def test_copy_adds_tags_and_approaches(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    at.toggle(key="compare").set_value(True).run()
    left, right = at.session_state["slot1"], at.session_state["slot2"]
    at.multiselect(key=f"tags_1_{left}").set_value(["Petri net", "shared"]).run()
    at.multiselect(key=f"appr_1_{left}").set_value(["Model-based"]).run()
    at.multiselect(key=f"tags_2_{right}").set_value(["own", "shared"]).run()
    at.button(key=f"copyfrom_2_{right}").click().run()  # enabled although no extraction value is filled
    assert not at.exception, at.exception
    anns = {a["paper_id"]: a for a in _annotations(tmp_path)}
    assert anns[right]["tags"] == ["own", "shared", "Petri net"] and anns[right]["approaches"] == [1]
    assert anns[left]["tags"] == ["Petri net", "shared"]  # source unchanged
    assert at.multiselect(key=f"tags_2_{right}").value == ["own", "shared", "Petri net"]


def test_similar_papers_listed_with_title_and_file_name(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch, files=("gs/google_scholar_5_included.pdf", "sd/science_direct_4_included.pdf"))
    pid = at.session_state["slot1"]
    catalog = json.loads((tmp_path / "data" / "catalog.json").read_text(encoding="utf-8"))
    other = next(e["paper_id"] for e in catalog.values() if e["paper_id"] != pid)
    at.session_state[f"similar_{pid}"] = [{"paper_id": other, "score": 0.83, "page": None, "snippet": "abstract text"}]
    at.run()
    assert not at.exception
    assert any(c.value == "science_direct_4_included" for c in at.caption)  # file name next to the title
    assert any(m.value == "Paper number 1 about things" for m in at.markdown)
    assert any(c.value == "0.83" for c in at.caption)
    at.button(key=f"link_sim_1_{pid}_{other}").click().run()
    assert any(c.value == "🔗" for c in at.caption)
    assert any(m.value == "🔗 Paper number 1 about things" for m in at.markdown)  # listed in the decision box
    ann = next(a for a in _annotations(tmp_path) if a["paper_id"] == pid)
    assert ann["linked_files"] == ["science_direct_4_included"]


def test_tags_and_approaches_typed_on_a_paper(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "Tags").set_value(["Petri net", "simulation"]).run()
    next(m for m in at.multiselect if m.label == "Approaches").set_value(["Model-based simulation"]).run()
    assert not at.exception, at.exception
    (ann,) = _annotations(tmp_path)
    assert ann["tags"] == ["Petri net", "simulation"] and ann["approaches"] == [1]
    approaches = json.loads((tmp_path / "data" / "approaches.json").read_text(encoding="utf-8"))["approaches"]
    assert approaches == [{"number": 1, "name": "Model-based simulation", "description": ""}]
    box = next(m for m in at.multiselect if m.label == "Approaches")
    assert box.value == ["1. Model-based simulation"] and "1. Model-based simulation" in box.options


def test_clicking_a_paper_leaves_the_coding_overview(tmp_path, monkeypatch):
    at = _open_db(_app(tmp_path, monkeypatch, files=("a.pdf", "b.pdf")))
    next(s for s in at.selectbox if s.label == "Status").set_value("done").run()  # done papers stay editable
    next(b for b in at.sidebar.button if "Tags & approaches" in b.label).click().run()
    assert not any(s.label == "Status" for s in at.selectbox)  # overview: no review panel
    at.segmented_control(key="status_view").set_value("done").run()
    _list_rows(at)[0].click().run()
    assert _header_title(at) == "**Paper number 0 about things**"
    status = next(s for s in at.selectbox if s.label == "Status")
    status.set_value("in_progress").run()
    assert _annotations(tmp_path)[0]["status"] == "in_progress"


def test_coding_overview_add_approach_and_merge_tags(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "Tags").set_value(["petrinet", "Petri net"]).run()
    next(b for b in at.sidebar.button if "Tags & approaches" in b.label).click().run()
    assert not at.exception, at.exception
    assert any("Tags & approaches" in m.value for m in at.markdown)

    next(t for t in at.text_input if t.label == "New approach").input("Data-driven")
    next(t for t in at.text_input if t.label == "Description (optional)").input("Learns from real logs")
    at.button(key="FormSubmitter:new_approach-Add").click().run()
    assert not at.exception, at.exception
    approaches = json.loads((tmp_path / "data" / "approaches.json").read_text(encoding="utf-8"))["approaches"]
    assert approaches == [{"number": 1, "name": "Data-driven", "description": "Learns from real logs"}]

    at.segmented_control(key="coding_kind").set_value("Tags").run()
    at.selectbox(key="ov_rename_old").set_value("petrinet")
    at.text_input(key="ov_rename_new").input("petri net").run()
    at.button(key="ov_rename_go").click().run()
    assert not at.exception, at.exception
    (ann,) = _annotations(tmp_path)
    assert ann["tags"] == ["Petri net"]  # merged into the existing spelling, no duplicate


def _notes(tmp_path) -> list[dict]:
    return json.loads((tmp_path / "data" / "notes.json").read_text(encoding="utf-8"))["notes"]


def test_notes_quick_add_link_and_delete(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    pid = at.session_state["slot1"]
    at.text_input(key="note_new").input("Maybe merge the two simulation tags").run()
    assert not at.exception, at.exception
    (note,) = _notes(tmp_path)
    assert note["text"] == "Maybe merge the two simulation tags" and note["paper_id"] == pid
    assert at.text_input(key="note_new").value == ""  # cleared for the next thought
    assert any("Maybe merge" in c.value for c in at.caption)  # shown on the paper's coding panel

    at.checkbox(key="note_link").uncheck().run()
    at.text_input(key="note_new").input("A general thought").run()
    assert [n["paper_id"] for n in _notes(tmp_path)] == [pid, None]

    next(b for b in at.sidebar.button if "Tags & approaches" in b.label).click().run()
    at.segmented_control(key="coding_kind").set_value("Notes").run()
    assert not at.exception, at.exception
    at.button(key=f"notedel_overview_{note['id']}").click().run()
    assert [n["text"] for n in _notes(tmp_path)] == ["A general thought"]


# ---------- round 2 (taxonomy) ----------

def _round2(tmp_path, monkeypatch, **kw):
    """App switched to round 2, with a copy of config/dimensions.yaml (so + Dimension writes to tmp)."""
    import shutil

    dims = tmp_path / "dimensions.yaml"
    shutil.copy(ROOT / "config" / "dimensions.yaml", dims)
    monkeypatch.setenv("SLR_DIMENSIONS", str(dims))
    return _app(tmp_path, monkeypatch, review_round=2, **kw)


def _restart(tmp_path, monkeypatch, review_round):
    """The app started again with another `review_round` (same papers and data)."""
    settings_file = tmp_path / "settings.yaml"
    data = yaml.safe_load(settings_file.read_text())
    settings_file.write_text(yaml.safe_dump(data | {"review_round": review_round}))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _new_annotations(tmp_path) -> list[dict]:
    folder = tmp_path / "data" / "new_annotations"
    return [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")] if folder.exists() else []


def test_round2_decision_is_separate_and_round1_is_shown(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "Tags").set_value(["DES"]).run()
    next(s for s in at.selectbox if s.label == "Decision").set_value("exclude").run()
    next(m for m in at.multiselect if m.label == "Exclusion reasons").set_value([load_review().exclusion_reasons[0]]).run()
    next(t for t in at.text_input if t.label == "Decision note").set_value("no logs").run()
    at.button(key="next_1").click().run()
    next(s for s in at.selectbox if s.label == "Decision").set_value("maybe").run()
    before = _annotations(tmp_path)
    at = _restart(tmp_path, monkeypatch, 2)
    assert not any(r.key == "round" for r in at.radio)  # no round switch any more
    assert at.segmented_control(key="status_view").value == "todo"
    # round-1 decisions are copied; maybe (not a round-2 decision) starts as undecided
    assert at.segmented_control(key="decision_view").options == ["Undecided · 1", "Include · 0", "Exclude · 1"]
    at.button(key="next_1").click().run()  # the restart opens the first paper again
    assert any(c.value.startswith("**Old decision:** maybe") for c in at.caption)
    assert any(c.value == "**Old approaches:** none" for c in at.caption)  # always listed, also when empty
    assert next(s for s in at.selectbox if s.label == "Decision").value == "undecided"
    at.button(key="prev_1").click().run()
    assert next(s for s in at.selectbox if s.label == "Decision").value == "exclude"
    assert next(m for m in at.multiselect if m.label == "Exclusion reasons").value == [load_review().exclusion_reasons[0]]
    assert next(t for t in at.text_input if t.label == "Decision note").value == "no logs"
    assert any(c.value == "**Old tags:** DES" for c in at.caption)
    assert not any(m.label == "Tags" for m in at.multiselect)  # round-1 tags are read only here
    next(s for s in at.selectbox if s.label == "Decision").set_value("include").run()
    (new,) = _new_annotations(tmp_path)
    assert new["decision"] == "include" and "dims" in new
    assert _annotations(tmp_path) == before  # round 1 untouched
    at.segmented_control(key="status_view").set_value("__all__").run()
    _open_db(at)
    assert any("old: maybe" in t for t in _list_titles(at))
    at = _restart(tmp_path, monkeypatch, 1)
    assert next(s for s in at.selectbox if s.label == "Decision").value == "exclude"  # round 1 unchanged


def test_round2_ai_decision_accept(tmp_path, monkeypatch):
    monkeypatch.setattr("slr_rag.assist.suggest_decision", lambda *a, **k: {
        "decision": "exclude", "reasons": [load_review().exclusion_reasons[0]], "rationale": "no logs",
        "evidence": "we", "page": 1})
    at = _round2(tmp_path, monkeypatch)
    next(b for b in at.button if b.label == "✨ Suggest decision").click().run()
    assert any(c.value.startswith("✨ **AI: exclude**") for c in at.caption)
    assert _new_annotations(tmp_path)[0]["decision"] == "include"  # copied from round 1; the AI only suggests
    next(b for b in at.button if b.label == "Accept").click().run()
    (new,) = _new_annotations(tmp_path)
    assert new["decision"] == "exclude" and new["decision_reasons"] and new["decision_note"] == "no logs"
    assert new["ai_decision"]["response"] == "accepted" and not any(b.label == "Accept" for b in at.button)
    assert any(c.value == "✨ AI suggested **exclude** · accepted" for c in at.caption)
    next(b for b in at.button if b.label == "✨ Suggest decision").click().run()  # new suggestion: shown again
    next(b for b in at.button if b.label == "✕").click().run()
    assert not any(b.label == "Accept" for b in at.button) and "response" not in _new_annotations(tmp_path)[0]["ai_decision"]
    next(b for b in at.button if b.label == "✨ Suggest decision").click().run()
    next(b for b in at.button if b.label == "Reject").click().run()
    (new,) = _new_annotations(tmp_path)
    assert new["ai_decision"]["response"] == "rejected" and new["decision"] == "exclude"  # own decision kept


def test_round2_old_and_new_extraction_side_by_side(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(t for t in at.text_area if t.label == "D1. Core mechanism").set_value("Discrete-event simulation.")
    next(b for b in at.button if b.label == "💾 Save").click().run()
    at = _restart(tmp_path, monkeypatch, 2)
    assert any(m.value == "**Old extraction (read only)**" for m in at.markdown)
    assert any(m.value == "Discrete-event simulation." for m in at.markdown)
    assert any(m.value == "**New extraction**" for m in at.markdown)
    assert not any(t.label == "D1. Core mechanism" for t in at.text_area)  # old fields are not editable
    seen = {}
    monkeypatch.setattr("slr_rag.extraction.suggest", lambda *a, **k: seen.update(k) or {
        "core_workflow": {"value": "DES of a discovered model", "evidence": "x", "page": 1}})
    at.selectbox(key=next(s.key for s in at.selectbox if s.key.startswith("aipartr2_"))).set_value(
        "R3. Mechanism").run()
    next(b for b in at.button if b.label == "✨ Fill with AI").click().run()
    assert {f.section for f in seen["fields"]} == {"R3. Mechanism"}
    assert "Discrete-event simulation." in seen["context"]  # round-1 extraction given as hints
    next(b for b in at.button if b.label == "💾 Save").click().run()
    (new,) = _new_annotations(tmp_path)
    assert new["fields"]["core_workflow"] == "DES of a discovered model"
    assert _annotations(tmp_path)[0]["fields"] == {"core_mechanism": "Discrete-event simulation."} | {
        k: v for k, v in _annotations(tmp_path)[0]["fields"].items() if k != "core_mechanism"}
    at.toggle(key="wide_extraction").set_value(True).run()
    assert not at.exception and not any("pdfpanel" in (c.key or "") for c in at.main)
    # close the old or the new extraction, then open both again
    for choice, old_shown, new_shown in [("New only", False, True), ("Old only", True, False), ("Both", True, True)]:
        at.radio(key="ext_show_1").set_value(choice).run()
        assert any(m.value == "**Old extraction (read only)**" for m in at.markdown) == old_shown
        assert any(m.value == "**New extraction**" for m in at.markdown) == new_shown


def test_round2_dimensions_tags_ai_and_new_dimension(tmp_path, monkeypatch):
    monkeypatch.setattr("slr_rag.assist.suggest_dimensions", lambda *a, **k: {
        "behaviour_source": {"values": ["observed event data"], "new": [], "reason": "uses a log", "evidence": "x",
                             "page": 1},
        "others": {"values": ["SIMOD"], "new": ["SIMOD"], "reason": None, "evidence": None, "page": None}})
    at = _round2(tmp_path, monkeypatch)
    box = next(m for m in at.multiselect if m.label == "Others")
    box.set_value(["SIMOD", "simod", "BIMP"]).run()
    (new,) = _new_annotations(tmp_path)
    assert new["dims"] == {"others": ["SIMOD", "BIMP"]}  # typed duplicates merged
    labels = [m.label for m in at.multiselect if (m.key or "").startswith("dim_")]
    assert labels == ["L1 Primary aim (role of the generated event data)", "L2 Starting source",
                      "L3 Mechanism", "Process representation", "Novelty (what the paper adds)", "Others"]
    assert not any("one value per level" in (m.value or "") for m in at.markdown)
    assert not any(l.startswith(("F1", "P1")) for l in labels)  # facets and profiles are extraction fields now
    next(m for m in at.multiselect if m.label == "L3 Mechanism").set_value(["simulation", "deep generative"]).run()
    assert any(c.value == "Cell: **? › ? › simulation + deep generative**" for c in at.caption)  # several tags
    next(b for b in at.button if b.label == "✨ Suggest with AI").click().run()
    assert any(c.value.startswith("✨ AI: **SIMOD 🆕**") for c in at.caption)
    assert "behaviour_source" not in _new_annotations(tmp_path)[0]["dims"]  # suggestions only
    next(b for b in at.button if b.label == "Use all AI values").click().run()
    dims = _new_annotations(tmp_path)[0]["dims"]
    assert dims["behaviour_source"] == ["observed event data"] and dims["others"] == ["SIMOD"]
    at.text_input(key=next(t.key for t in at.text_input if t.key.endswith("_label") and "newdim_1" in t.key)) \
        .set_value("D8 Simulation horizon")
    next(b for b in at.button if b.label == "Add dimension").click().run()
    assert not at.exception, at.exception
    assert "d8_simulation_horizon" in (tmp_path / "dimensions.yaml").read_text(encoding="utf-8")
    assert any(m.label == "D8 Simulation horizon" for m in at.multiselect)


def test_taxonomy_overview_pages(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "L1 Primary aim (role of the generated event data)").set_value(
        ["synthetic data generation"]).run()
    next(m for m in at.multiselect if m.label == "L2 Starting source").set_value(["specified"]).run()
    next(s for s in at.selectbox if s.label == "Decision").set_value("include").run()
    next(b for b in at.button if b.label == "🧬 Taxonomy").click().run()
    assert not at.exception, at.exception
    assert any(m.value == "### 🧬 Taxonomy (round 2)" for m in at.markdown)
    assert any("- **synthetic data generation** (1)" in m.value and "  - **specified** (1)" in m.value
               for m in at.markdown)  # hierarchy tree
    at.selectbox(key="tx_cell").set_value(0).run()
    assert any(b.label == "Paper number 0 about things" for b in at.button)
    for page in ["Box", "Tables", "Progress & AI", "Notes", "Export", "Dimensions"]:
        at.segmented_control(key="tx_kind").set_value(page).run()
        assert not at.exception, (page, at.exception)
    at.segmented_control(key="tx_kind").set_value("Export").run()
    assert any("- **specified** (1)" in m.value for m in at.markdown)
    at.segmented_control(key="tx_kind").set_value("Dimensions").run()
    at.selectbox(key="tx_dim").set_value("behaviour_source").run()
    at.selectbox(key="tx_ren_old_behaviour_source").set_value("specified")
    at.text_input(key="tx_ren_new_behaviour_source").set_value("specified (by hand)")
    at.button(key="tx_ren_go_behaviour_source").click().run()
    assert _new_annotations(tmp_path)[0]["dims"]["behaviour_source"] == ["specified (by hand)"]


def test_taxonomy_overview_add_and_rename_values(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "L2 Starting source").set_value(["Simulator traces"]).run()
    next(b for b in at.button if b.label == "🧬 Taxonomy").click().run()
    at.segmented_control(key="tx_kind").set_value("Dimensions").run()
    at.selectbox(key="tx_dim").set_value("behaviour_source").run()
    editor = next(d for d in at.dataframe if "Value" in d.value.columns)  # data_editor
    assert "Simulator traces" in editor.value["Value"].tolist()  # typed on a paper: in the taxonomy
    at.text_input(key="tx_addval_v_behaviour_source").set_value("crowd-sourced traces")
    at.text_input(key="tx_addval_d_behaviour_source").set_value("traces collected from participants")
    next(b for b in at.button if b.label == "Add").click().run()
    assert not at.exception, at.exception
    dims = yaml.safe_load((tmp_path / "dimensions.yaml").read_text(encoding="utf-8"))["dimensions"]
    assert "crowd-sourced traces" in next(d for d in dims if d["name"] == "behaviour_source")["seed"]
    defs = json.loads((tmp_path / "data" / "new_dimension_values.json").read_text(encoding="utf-8"))
    assert defs["behaviour_source"]["crowd-sourced traces"] == "traces collected from participants"
    at.selectbox(key="tx_ren_old_behaviour_source").set_value("specified")  # a seed no paper uses
    at.text_input(key="tx_ren_new_behaviour_source").set_value("written model")
    at.button(key="tx_ren_go_behaviour_source").click().run()
    dims = yaml.safe_load((tmp_path / "dimensions.yaml").read_text(encoding="utf-8"))["dimensions"]
    seed = next(d for d in dims if d["name"] == "behaviour_source")["seed"]
    assert "written model" in seed and "specified" not in seed



def test_round2_list_fields_accept_new_values_and_are_counted(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch)
    box = next(m for m in at.multiselect if m.label == "R3.5 Generation technique")
    box.set_value(["simulation / discrete-event", "simulation / Petri-net token game"])  # second one typed in
    next(m for m in at.multiselect if m.label.startswith("R4.4 Perspectives covered")).set_value(["Time"])
    next(b for b in at.button if b.label == "💾 Save").click().run()
    assert not at.exception, at.exception
    fields = _new_annotations(tmp_path)[0]["fields"]
    assert fields["technique"] == ["simulation / discrete-event", "simulation / Petri-net token game"]
    next(b for b in at.button if b.label == "🧬 Taxonomy").click().run()
    at.segmented_control(key="tx_kind").set_value("Box").run()
    table = next(d for d in at.dataframe if "Field" in d.value.columns).value.set_index("Field")
    assert "simulation / Petri-net token game (1)" in table.loc["R3.5 Generation technique", "Values (papers)"]



def test_round2_shows_round1_approaches_read_only(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    next(m for m in at.multiselect if m.label == "Approaches").set_value(["Data-driven BPS"]).run()
    next(m for m in at.multiselect if m.label == "Tags").set_value(["DES"]).run()
    before = _annotations(tmp_path), (tmp_path / "data" / "approaches.json").read_text(encoding="utf-8")
    at = _restart(tmp_path, monkeypatch, 2)
    assert any(c.value == "**Old approach Data-driven BPS**" for c in at.caption)  # in the Dimensions tab
    assert any(c.value == "**Old approaches:** Data-driven BPS" for c in at.caption)  # in the decision box
    assert any(c.value == "**Old tags:** DES" for c in at.caption)
    next(b for b in at.button if b.label == "🏷️ Approaches").click().run()
    assert not at.exception, at.exception
    assert any(m.value == "### 🏷️ Old approaches & tags (read only)" for m in at.markdown)
    assert not any(b.label in ("Merge", "Delete", "Add") for b in at.button)  # read only
    at.selectbox(key="ov_appr").set_value(1).run()
    assert any(b.label == "Paper number 0 about things" for b in at.button)  # its papers, click to open
    at.segmented_control(key="coding_kind").set_value("Tags").run()
    assert not any(e.label.startswith("Rename") for e in at.expander)
    assert (_annotations(tmp_path), (tmp_path / "data" / "approaches.json").read_text(encoding="utf-8")) == before


def test_round2_ai_prefilled_marker(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch)
    pid = at.session_state["slot1"]
    folder = tmp_path / "data" / "new_annotations"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{pid}.json").write_text(json.dumps({
        "paper_id": pid, "status": "todo", "decision": "include", "fields": {"core_workflow": "DES"},
        "dims": {"aim": ["synthetic data generation"]}, "ai_prefilled": {"by": "claude", "at": "2026-11-27T15:00:00"}}))
    at.run()
    assert any(c.value.startswith("🤖 **Prefilled by AI** (claude, 2026-11-27)") for c in at.caption)
    # filter row: only the prefilled paper, combined with the status row
    assert at.segmented_control(key="ai_view").options[0].endswith("Prefilled by AI · 1")  # 🤖 is drawn as icon
    at.segmented_control(key="status_view").set_value("__all__").run()
    _open_db(at)
    total = len(_list_titles(at))
    at.segmented_control(key="ai_view").set_value("prefilled").run()
    assert len(_list_titles(at)) == 1
    at.segmented_control(key="ai_view").set_value("other").run()
    assert len(_list_titles(at)) == total - 1
    at.segmented_control(key="ai_view").set_value(None).run()
    next(s for s in at.selectbox if s.label == "Status").set_value("done").run()
    assert not any(c.value.startswith("🤖") for c in at.caption)  # checked: marker gone
    assert at.segmented_control(key="ai_view").options[0].endswith("Prefilled by AI · 0")  # done = no longer prefilled


def test_tools_and_related_papers_page(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch, files=("p0.pdf", "p1.pdf", "p2.pdf"))
    from slr_rag.catalog import scan_papers
    from slr_rag.config import load_settings

    first = at.session_state["slot1"]
    other, left_out = [p.paper_id for p in scan_papers(load_settings()) if p.paper_id != first][:2]
    folder = tmp_path / "data" / "new_annotations"
    folder.mkdir(parents=True, exist_ok=True)
    for pid, decision in [(first, "include"), (other, "include"), (left_out, "exclude")]:
        (folder / f"{pid}.json").write_text(json.dumps({"paper_id": pid, "status": "todo", "decision": decision}))
    coding = {f.name: f.read_text() for f in folder.glob("*.json")}
    at.button(key="nav_lists").click().run()
    assert not at.exception
    next(t for t in at.text_input if t.label == "Name").set_value("MyGen")
    next(t for t in at.text_input if t.label == "Link").set_value("https://example.org/mygen")
    next(b for b in at.button if b.label == "💾 Save tool").click().run()
    (tool,) = json.loads((tmp_path / "data" / "tools.json").read_text(encoding="utf-8"))["tools"]
    assert tool["name"] == "MyGen" and tool["originals"] == []
    table = next(m.value for m in at.markdown if "listtable" in m.value and "MyGen" in m.value)
    assert '<a href="https://example.org/mygen"' in table
    at.segmented_control(key="lists_kind").set_value("Related papers").run()
    assert not any(m.label.startswith("Papers") for m in at.multiselect)  # no editor until a group is chosen
    next(s for s in at.selectbox if s.label == "Edit a group").set_value(0).run()
    options = next(m for m in at.multiselect if m.label.startswith("Papers")).options
    assert len(options) == 2  # included papers only
    next(b for b in at.button if b.label == "💾 Save group").click().run()
    assert any("at least two papers" in e.value for e in at.error)
    ids = [first, other]
    next(m for m in at.multiselect if m.label.startswith("Papers")).set_value(ids).run()
    [t for t in at.text_input if t.label.endswith(": relation")][1].set_value("extends 1")
    next(s for s in at.selectbox if s.label.startswith("Main paper")).set_value(ids[1])
    next(b for b in at.button if b.label == "💾 Save group").click().run()
    table = next(m.value for m in at.markdown if "grouptable\"" in m.value)
    assert ">p0<" in table.replace(" ★", "") and "about things" not in table.split("<tbody>")[1].split("title=")[0]
    assert "<th>Group</th>" not in table and "1. <span" not in table
    for text, hits in [("p1", 1), ("EXTENDS", 1), ("number 0 about", 1), ("google_scholar_999", 0)]:  # file, note, title
        at.text_input(key="group_query").set_value(text).run()
        assert any("grouptable\"" in m.value for m in at.markdown) == bool(hits), text
        assert any(c.value == f"{hits} of 1 groups" for c in at.caption)
    at.text_input(key="group_query").set_value("").run()
    (group,) = json.loads((tmp_path / "data" / "paper_groups.json").read_text(encoding="utf-8"))["groups"]
    assert group["main"] == ids[1] and [p["note"] for p in group["papers"]] == ["", "extends 1"]
    # a search with one hit opens that group's editor, where it can be changed
    at.text_input(key="group_query").set_value("p1").run()
    assert next(s for s in at.selectbox if s.label == "Edit a group").value == group["id"]
    [t for t in at.text_input if t.label.endswith(": relation")][0].set_value("original")
    next(b for b in at.button if b.label == "💾 Save group").click().run()
    (edited,) = json.loads((tmp_path / "data" / "paper_groups.json").read_text(encoding="utf-8"))["groups"]
    assert edited["id"] == group["id"] and [p["note"] for p in edited["papers"]] == ["original", "extends 1"]
    at.text_input(key="group_query").set_value("").run()
    assert next(s for s in at.selectbox if s.label == "Edit a group").value == group["id"]  # stays open
    assert {f.name: f.read_text() for f in folder.glob("*.json")} == coding  # the lists never touch the coding
    # a paper that is not included is hidden from both lists, but a save keeps it
    from slr_rag import tools

    s = load_settings()
    tools.save_group(s, edited | {"papers": edited["papers"] + [{"paper_id": left_out, "note": "hidden note"}]})
    tools.record(s, "Unnamed sim", left_out, "uses", named=False)
    tools.record(s, "Unnamed sim", first, "introduces")
    at.run()
    assert "p2<" not in next(m.value for m in at.markdown if 'grouptable"' in m.value)
    next(b for b in at.button if b.label == "💾 Save group").click().run()
    assert "hidden note" in (tmp_path / "data" / "paper_groups.json").read_text(encoding="utf-8")
    at.segmented_control(key="lists_kind").set_value("Tools").run()
    tables = "".join(m.value for m in at.markdown if "listtable" in m.value and "<table" in m.value)
    assert "<b>MyGen</b>" in tables and "<td>Unnamed sim</td>" in tables and ">p2<" not in tables  # bold = named


def test_round2_workflow_diagram_is_drawn_from_saved_steps(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch)
    pid = at.session_state["slot1"]
    assert sum(c.value.startswith("No diagram yet") for c in at.caption) == 1  # no empty second section
    folder = tmp_path / "data" / "new_annotations"
    folder.mkdir(parents=True, exist_ok=True)
    steps = [{"inputs": ["parameters"], "action": "playout", "output": "log", "phase": "generate", "origin": "new"}]
    (folder / f"{pid}.json").write_text(json.dumps({"paper_id": pid, "status": "todo", "pipeline": steps}))
    at.run()
    assert not at.exception and any(c.value.startswith("Grey = input") for c in at.caption)
    at.toggle(key=f"pipeedit_1_{pid}").set_value(True).run()
    at.button(key=f"pipesave_1_{pid}").click().run()
    assert not at.exception
    assert _new_annotations(tmp_path)[0]["pipeline"] == steps  # saving the unchanged table keeps the steps
    assert not any((t.key or "").endswith(f"{pid}_core") for t in at.toggle)
    at.toggle(key=f"addcore_1_{pid}").set_value(True).run()
    at.toggle(key=f"pipeedit_1_{pid}_core").set_value(True).run()
    at.button(key=f"pipesave_1_{pid}_core").click().run()
    saved = _new_annotations(tmp_path)[0]
    assert not at.exception and saved["pipeline"] == steps and saved["pipeline_core"] == []  # kept apart


def test_filter_click_opens_first_matching_paper(tmp_path, monkeypatch):
    at = _round2(tmp_path, monkeypatch, files=("p0.pdf", "p1.pdf", "p2.pdf"))
    first = at.session_state["slot1"]
    at.button(key="next_1").click().run()
    at.button(key="next_1").click().run()
    last = at.session_state["slot1"]
    folder = tmp_path / "data" / "new_annotations"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{last}.json").write_text(json.dumps(
        {"paper_id": last, "status": "todo", "ai_prefilled": {"by": "claude", "at": "2026-11-27T15:00:00"}}))
    at.button(key="prev_1").click().run()
    assert at.session_state["slot1"] not in (first, last)
    at.segmented_control(key="ai_view").set_value("prefilled").run()
    assert at.session_state["slot1"] == last  # the only prefilled one
    at.segmented_control(key="ai_view").set_value("other").run()
    assert at.session_state["slot1"] == first
    at.button(key="next_1").click().run()  # moving inside a filter is not undone by later reruns
    second = at.session_state["slot1"]
    at.run()
    assert second != first and at.session_state["slot1"] == second
    at.segmented_control(key="status_view").set_value("done").run()  # nothing matches: the open paper stays
    assert at.session_state["slot1"] == second
