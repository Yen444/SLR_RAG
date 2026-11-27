"""Streamlit UI. Run with: streamlit run app.py"""

import html
import mimetypes

import pandas as pd
import streamlit as st

from slr_rag import assist, chat, coding, extraction, index, llm, notes, screening, store, taxonomy, viewer
from slr_rag.catalog import scan_papers
from slr_rag.config import FieldDef, load_review, load_settings, load_taxonomy, taxonomy_paths

mimetypes.add_type("text/javascript", ".mjs")  # PDF.js modules; the Windows registry may not know .mjs

st.set_page_config(page_title="SLR RAG", page_icon="📚", layout="wide")
ss = st.session_state

# Panels are keyed containers (class "st-key-<key>"), styled here so PDF and review areas are clearly apart.
st.html("""
<style>
/* Streamlit's top toolbar is fixed over the page; keep it slim and start content below it */
header[data-testid="stHeader"].stAppHeader, header[data-testid="stHeader"] { height: 2.5rem; min-height: 2.5rem; }
.block-container, [data-testid="stMainBlockContainer"] { padding: 3rem 1rem 1rem; }
[class*="st-key-header_"] {
  background: #fff; border: 1px solid #d5dbe3; border-radius: 10px; padding: 2px 8px; }
[class*="st-key-header_"] button { min-height: 1.9rem; padding: 0 .6rem; }
/* one line: title (cut with … if long, full title on hover), then the file name */
.paper-head { display: flex; align-items: baseline; gap: .6rem; min-width: 0; }
.paper-head b { font-size: .95rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.paper-head span { font-size: .78rem; color: #64748b; white-space: nowrap; flex-shrink: 0; }
[class*="st-key-pdfpanel_"] {
  background: #3c4043; border-radius: 12px; padding: 6px; }
[class*="st-key-reviewpanel_"] {
  background: #fff; border: 1px solid #d5dbe3; border-radius: 12px; padding: 8px 12px 12px;
  box-shadow: 0 1px 4px rgba(15, 23, 42, .06); }
[class*="st-key-decisionbox_"] {
  background: #f6f8fb; border: 1px solid #e2e8f0; border-radius: 10px; padding: 6px 10px 8px; }
/* compact review panel: tighter gaps, smaller labels and inputs */
[class*="st-key-reviewpanel_"] [data-testid="stVerticalBlock"] { gap: .45rem; }
[class*="st-key-reviewpanel_"] [data-testid="stWidgetLabel"] { min-height: 0; margin-bottom: 0; }
[class*="st-key-reviewpanel_"] [data-testid="stWidgetLabel"] p { font-size: .78rem; color: #475569; }
[class*="st-key-reviewpanel_"] input, [class*="st-key-reviewpanel_"] textarea,
[class*="st-key-reviewpanel_"] [data-baseweb="select"] { font-size: .85rem; }
[class*="st-key-reviewpanel_"] [data-baseweb="select"] > div { min-height: 2.1rem; }
[class*="st-key-reviewpanel_"] [data-baseweb="tab"] { height: 2.2rem; }
/* compact sidebar */
[data-testid="stSidebarUserContent"] { padding-top: 0; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .5rem; }
/* paper list: one full-width clickable row per paper */
/* similar-paper results: compact rows */
[class*="st-key-results_"] [data-testid="stVerticalBlock"],
[class*="st-key-links_"] [data-testid="stVerticalBlock"],
[class*="st-key-relnote_"] [data-testid="stVerticalBlock"] { gap: .1rem; }
[class*="st-key-results_"] [data-testid="stMarkdownContainer"] p,
[class*="st-key-links_"] [data-testid="stMarkdownContainer"] p { font-size: .85rem; line-height: 1.3; margin: 0; }
/* Streamlit pulls the next element up by 1rem, so long titles would run into the next row */
[class*="st-key-results_"] [data-testid="stMarkdownContainer"],
[class*="st-key-links_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
/* database rows: click to open / close that database's paper list */
[class*="st-key-db_"] button, [class*="st-key-db_"] button > div { justify-content: flex-start; min-height: 2.1rem; }
[class*="st-key-db_"] button p { font-size: .85rem; font-weight: 600; }
.st-key-paperlist [data-testid="stVerticalBlock"] { gap: 0; }
.st-key-paperlist button { width: 100%; justify-content: flex-start; text-align: left;
  padding: 3px 8px; min-height: 0; border-radius: 6px; }
.st-key-paperlist button:hover { background: #eef2f7; }
.st-key-paperlist button > div { justify-content: flex-start; min-width: 0; }
.st-key-paperlist button p { font-size: .8rem; line-height: 1.3; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.st-key-paperlist [data-testid="stCaptionContainer"] { padding: 6px 8px 2px; }
/* status and decision buttons: separate rounded boxes, also when a row wraps */
.st-key-status_view [role="radiogroup"], .st-key-decision_view [role="radiogroup"] { flex-wrap: wrap; gap: 4px; }
.st-key-status_view button, .st-key-decision_view button { border-radius: 8px !important; margin: 0 !important; }
/* drag handles added by the script below: PDF height (bottom grip) and PDF/review split (column edge) */
[class*="st-key-pdfpanel_"] { position: relative; }
[class*="st-key-pdfpanel_"] iframe { height: var(--pdf-h, 900px) !important; }
.pdf-hgrip { position: absolute; left: 0; right: 0; bottom: -7px; height: 12px; cursor: ns-resize; z-index: 5;
  display: flex; justify-content: center; align-items: center; touch-action: none; }
.pdf-hgrip::after { content: ""; width: 48px; height: 5px; border-radius: 3px; background: #9aa4b2; }
.pdf-hgrip:hover::after, .pdf-dragging .pdf-hgrip::after { background: #4f6bed; }
.pdf-split-col { position: relative; }
.pdf-vgrip { position: absolute; top: 0; bottom: 0; right: -.9rem; width: 12px; cursor: ew-resize; z-index: 5;
  display: flex; justify-content: center; align-items: center; touch-action: none; }
.pdf-vgrip::after { content: ""; width: 5px; height: 48px; border-radius: 3px; background: #9aa4b2; }
.pdf-vgrip:hover::after, .pdf-dragging .pdf-vgrip::after { background: #4f6bed; }
.pdf-dragging, .pdf-dragging * { user-select: none !important; }
.pdf-dragging iframe { pointer-events: none; }
</style>
""")
# Drag to resize the PDF viewer. Sizes live in the browser (localStorage), so dragging needs no rerun.
# Streamlit re-renders replace DOM nodes, so a MutationObserver re-adds the grips.
st.html("""
<script>
(() => {
  if (window.__pdfResizer) return;
  window.__pdfResizer = true;
  const root = document.documentElement;
  const load = (k, d) => { try { return parseFloat(localStorage.getItem(k)) || d; } catch (e) { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, String(v)); } catch (e) {} };
  let h = load("slr_pdf_height", 900), w = load("slr_pdf_width", 54.5);  // px, % of the row
  root.style.setProperty("--pdf-h", h + "px");

  function drag(grip, e, onMove, onEnd) {
    e.preventDefault();
    grip.setPointerCapture(e.pointerId);
    document.body.classList.add("pdf-dragging");
    const move = ev => onMove(ev);
    const up = () => {
      grip.removeEventListener("pointermove", move);
      document.body.classList.remove("pdf-dragging");
      onEnd();
    };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up, { once: true });
  }

  // The review panel keeps at least MIN_REVIEW px; otherwise Streamlit wraps it below the PDF, out of sight.
  const MIN_REVIEW = 340;
  function applyWidth(left, right) {
    const row = left.parentElement;
    const maxW = Math.max(20, 100 - MIN_REVIEW / Math.max(row.getBoundingClientRect().width, 1) * 100);
    const pct = Math.min(w, maxW);
    row.style.flexWrap = "nowrap";
    left.style.flex = `0 0 calc(${pct}% - .5rem)`;
    left.style.width = left.style.maxWidth = `calc(${pct}% - .5rem)`;
    right.style.flex = "1 1 0";
    right.style.width = right.style.maxWidth = "none";
    left.style.minWidth = right.style.minWidth = "0";
  }

  function setup() {
    document.querySelectorAll('[class*="st-key-pdfpanel_"]').forEach(panel => {
      if (panel.querySelector(":scope > .pdf-hgrip")) return;
      const g = document.createElement("div");
      g.className = "pdf-hgrip";
      g.title = "Drag to change the PDF height";
      g.addEventListener("pointerdown", e => {
        const y0 = e.clientY, h0 = h;
        drag(g, e, ev => {
          h = Math.round(Math.min(3000, Math.max(300, h0 + ev.clientY - y0)));
          root.style.setProperty("--pdf-h", h + "px");
        }, () => save("slr_pdf_height", h));
      });
      panel.appendChild(g);
    });
    // Width: only in single-paper view, where the PDF has its own column next to the review panel.
    const panel = document.querySelector(".st-key-pdfpanel_1");
    const left = panel && panel.closest('[data-testid="stColumn"]');
    const single = left && !left.querySelector('[class*="st-key-reviewpanel_"]') && left.nextElementSibling;
    document.querySelectorAll(".pdf-split-col").forEach(col => {  // reused column nodes after a view change
      if (single && col === left) return;
      col.classList.remove("pdf-split-col");
      col.querySelector(":scope > .pdf-vgrip")?.remove();
      [col, col.nextElementSibling].forEach(c => c && ["flex", "width", "max-width", "min-width"]
        .forEach(p => c.style.removeProperty(p)));
      col.parentElement?.style.removeProperty("flex-wrap");
    });
    if (!single) return;
    const right = left.nextElementSibling;
    applyWidth(left, right);
    left.classList.add("pdf-split-col");
    if (left.querySelector(":scope > .pdf-vgrip")) return;
    const g = document.createElement("div");
    g.className = "pdf-vgrip";
    g.title = "Drag to change the PDF width";
    g.addEventListener("pointerdown", e => {
      const row = left.parentElement.getBoundingClientRect();
      drag(g, e, ev => {
        w = Math.min(85, Math.max(20, (ev.clientX - row.left) / row.width * 100));
        applyWidth(left, left.nextElementSibling);
      }, () => save("slr_pdf_width", w.toFixed(1)));
    });
    left.appendChild(g);
  }

  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; setup(); });
  }).observe(document.body, { childList: true, subtree: true });
  addEventListener("resize", () => {
    const left = document.querySelector(".pdf-split-col");
    if (left && left.nextElementSibling) applyWidth(left, left.nextElementSibling);
  });
  setup();
})();
</script>
""", unsafe_allow_javascript=True)

# Config is re-read on every rerun, so edits to config/*.yaml apply without restarting.
try:
    settings = load_settings()
    review = load_review()
    tax = load_taxonomy(review)  # round 2: config/taxonomy.yaml + config/dimensions.yaml
except Exception as e:
    st.error(f"Config error: {e}")
    st.stop()


@st.cache_data(show_spinner="Scanning papers…")
def _scan(papers_dir: str, token: int, csv_stamp: tuple):
    """PDFs to review, and the screening CSVs with the PDF <-> row links (None without CSVs)."""
    papers = scan_papers(settings)
    records = screening.load_records(settings)
    if records.empty:
        return papers, None, records
    sc = screening.scope(papers, records)
    return sc.papers, sc, records


@st.cache_resource(show_spinner="Downloading the PDF viewer (one time)…")
def _pdfjs_ready() -> str | None:
    try:
        viewer.ensure_pdfjs()
        return None
    except Exception as e:
        return str(e)


ss.setdefault("scan_token", 0)
ss.setdefault("compare", False)
ss.setdefault("goto_counter", 0)
ss.setdefault("view", "paper")  # "paper" or "coding" (the tags & approaches overview)
csv_stamp = tuple((f.name, f.stat().st_mtime_ns) for f in screening.csv_files(settings))
papers, scope, records = _scan(str(settings.papers_dir), ss.scan_token, csv_stamp)
by_id = {p.paper_id: p for p in papers}
# Round 1 = data/annotations/, round 2 (re-coding for the taxonomy) = data/new_annotations/.
# In round 2 nothing of round 1 is written: `asettings` points the store at the new folder, `cfg` is its config.
ss.setdefault("round", 1)
R2 = ss.round == 2
RK = "r2" if R2 else ""  # in widget/session keys of the extraction form, so the two rounds never mix
asettings = settings.round2() if R2 else settings
cfg = tax if R2 else review
saved1 = store.load_all(settings)
saved = store.load_all(asettings) if R2 else saved1
if R2:  # papers not yet opened in round 2 show what they will start with (links, pending mark)
    for _pid, _a in saved1.items():
        saved.setdefault(_pid, {k: _a[k] for k in taxonomy.CARRIED_OVER if k in _a})
approaches = coding.load_approaches(settings)
all_notes = notes.load_notes(settings)


def _sync_reviewed_csvs():
    """Keep data/reviewed/ (an updated copy of each screening CSV) current: rewrite it after any change."""
    files = settings.annotations_dir.glob("*.json") if settings.annotations_dir.exists() else []
    stamp = hash((tuple(sorted((f.name, f.stat().st_mtime_ns) for f in files)), csv_stamp,
                  tuple(f.name for f in review.fields)))
    if ss.get("reviewed_stamp") != stamp:
        ss.reviewed_errors = screening.write_reviewed(records, scope, papers, settings, review)
        ss.reviewed_stamp = None if ss.reviewed_errors else stamp  # retry on the next run if a file was locked


if scope:
    _sync_reviewed_csvs()


def ann_of(pid: str) -> dict:
    """Always read fresh from disk, so both panels see each other's changes."""
    if R2:
        return taxonomy.get(by_id[pid], settings, tax, review)
    return store.get(by_id[pid], settings, review)


def old_ann(pid: str) -> dict:
    """Round-1 annotation (read only in round 2)."""
    return store.get(by_id[pid], settings, review)


ALL = "__all__"  # "All" button of the status row: every paper
PENDING = "__pending__"  # "Pending" button: papers marked to deal with later, whatever their status


def status_of(pid: str) -> str:
    return saved.get(pid, {}).get("status", cfg.statuses[0])


def pending_of(pid: str) -> bool:
    return saved.get(pid, {}).get("pending", False)


def database_of(pid: str) -> str:
    """Top-level folder of papers/ (one per database); '' for PDFs directly in papers/."""
    return by_id[pid].folder.split("/")[0]


def decision_of(pid: str) -> str:
    return saved.get(pid, {}).get("decision", cfg.decisions[0])


def authors_of(pid: str) -> str:
    """Authors from the screening CSV; '' without a CSV row or when the row has none."""
    if not scope or pid not in scope.rows:
        return ""
    return "; ".join(screening.split_authors(records.at[scope.rows[pid], screening.AUTHORS]))


def title_with_authors(pid: str) -> str:
    authors = authors_of(pid)
    return f"{by_id[pid].title} ({authors})" if authors else by_id[pid].title


def nice(name: str) -> str:
    return name.replace("_", " ").capitalize()


def label(pid: str, with_folder: bool = False) -> str:
    tag = "" if decision_of(pid) == cfg.decisions[0] else f" · {decision_of(pid)}"
    if R2:  # the round-1 decision, unless it was the default (include)
        r1 = saved1.get(pid, {}).get("decision", review.decisions[0])
        tag += "" if r1 == review.decisions[0] else f" · R1: {r1}"
    folder = f"📁 {by_id[pid].folder} · " if with_folder and by_id[pid].folder else ""
    mark = f"🕓 {nice(status_of(pid))} · " if pending_of(pid) else ""  # pending papers are not in the todo list
    return f"{folder}{mark}{by_id[pid].title}{tag}"


def with_current(options: list, current) -> list:
    """Keep a saved value selectable even if it was removed from the config."""
    return options if current is None or current in options else [*options, current]


# ---------- callbacks (run before the next rerun) ----------

def _rescan():
    ss.scan_token += 1


def _save_attr(pid: str, attr: str, widget_key: str):
    a = ann_of(pid)
    a[attr] = ss[widget_key]
    if attr == "decision" and a["decision"] not in cfg.reason_decisions:
        a["decision_reasons"] = []
    store.save(a, asettings)
    st.toast("Saved ✓")


def _toggle_pending(pid: str):
    a = ann_of(pid)
    a["pending"] = not a["pending"]  # the note is kept, so it is back when marked again
    store.save(a, asettings)
    st.toast("Marked as pending ✓" if a["pending"] else "No longer pending ✓")


def _open(slot: int, pid: str):
    ss[f"slot{slot}"] = pid
    ss.view = "paper"  # also from the tags & approaches overview: show the paper with its review panel
    if slot == 2:
        ss.compare = True


def _swap():
    ss.slot1, ss.slot2 = ss.get("slot2"), ss.get("slot1")


def _step(slot: int, ordered: list, delta: int):
    current = ss.get(f"slot{slot}")
    i = ordered.index(current) + delta if current in ordered else 0
    ss[f"slot{slot}"] = ordered[i % len(ordered)]


def _link(a_id: str, b_id: str):
    store.link(ann_of(a_id), ann_of(b_id), asettings)
    st.toast("Linked ✓")


def _unlink(a_id: str, b_id: str):
    store.unlink(ann_of(a_id), ann_of(b_id), asettings)
    st.toast("Unlinked ✓")


def _link_selected(pid: str, widget_key: str, adding_key: str):
    if ss.get(widget_key):
        store.link(ann_of(pid), ann_of(ss[widget_key]), asettings)
        ss[widget_key] = None  # ready for the next one
        ss[adding_key] = False  # close the pickers
        st.toast("Linked ✓")


def _toggle(key: str):
    ss[key] = not ss.get(key, False)


def _save_and_close(pid: str, attr: str, widget_key: str, open_key: str):
    _save_attr(pid, attr, widget_key)
    ss[open_key] = False


def _save_tags(pid: str, widget_key: str):
    """New tags are written like an existing tag that differs only by case or spaces."""
    a = ann_of(pid)
    a["tags"] = coding.canonical_list(ss[widget_key], coding.tag_vocabulary(store.load_all(settings)))
    store.save(a, settings)
    st.toast("Saved ✓")


def _save_approaches(pid: str, widget_key: str):
    """Chosen labels ("3. Name") become numbers; a typed new name becomes the next numbered approach."""
    number_of = {coding.approach_label(x): x["number"] for x in coding.load_approaches(settings)}
    a = ann_of(pid)
    a["approaches"] = list(dict.fromkeys(
        number_of[v] if v in number_of else coding.add_approach(settings, v) for v in ss[widget_key] if v.strip()))
    store.save(a, settings)
    st.toast("Saved ✓")


def _set_view(view: str):
    ss.view = view


def _open_from_overview(pid: str):
    ss.slot1, ss.view = pid, "paper"


def _add_note():
    """Quick-add box: saved on Enter, linked to the paper open on the left unless unticked; the box is cleared."""
    pid = ss.get("slot1") if ss.get("note_link", True) and ss.get("view") not in ("coding", "taxonomy") else None
    if notes.add_note(settings, ss.get("note_new", ""), pid if pid in by_id else None):
        st.toast("Note saved ✓")
    ss.note_new = ""


def _save_note(note_id: int, widget_key: str, open_key: str):
    notes.update_note(settings, note_id, ss[widget_key])
    ss[open_key] = False
    st.toast("Note saved ✓")


def _delete_note(note_id: int):
    notes.delete_note(settings, note_id)
    st.toast("Note deleted ✓")


def _toggle_db(db: str):
    ss.open_db = None if ss.get("open_db") == db else db


def _goto(pid: str, page: int | None, quote: str | None = None):
    """Jump the PDF viewer to a page and highlight the start of a quote."""
    ss.goto_counter += 1
    phrase = " ".join((quote or "").split()[:8]) or None
    ss[f"goto_{pid}"] = {"page": page, "search": phrase, "nonce": ss.goto_counter}
    ss.wide_extraction = False  # the PDF has to be visible to show the evidence


def _switch_round():
    """Each round has its own statuses and decisions, so the filters start fresh."""
    ss.status_view = (tax if ss.round == 2 else review).statuses[0]
    ss.decision_view = None
    ss.view = "paper"


def render_paper_list(pids: list[str], slot: int):
    """One full-width row per paper in a scroll box; clicking anywhere on a row opens the paper."""
    if not pids:
        st.caption("No papers match.")
        return
    open_ids = {ss.get("slot1"), ss.get("slot2") if ss.compare else None}
    show_folders = len({by_id[p].folder for p in pids}) > 1
    folder = None
    with st.container(key="paperlist", height=520 if len(pids) > 14 else "content", border=True):
        for n, pid in enumerate(pids, 1):
            if show_folders and by_id[pid].folder != folder:
                folder = by_id[pid].folder
                st.caption(f"📁 {folder or '(top level)'}")
            note = saved.get(pid, {}).get("pending_note") if pending_of(pid) else None
            st.button(f"{n}. {label(pid)}", key=f"list_{pid}", type="primary" if pid in open_ids else "tertiary",
                      width="stretch", on_click=_open, args=(slot, pid), help=note or None)


def render_notes(items: list[dict], prefix: str):
    """Newest first: date, ✏️ edit, 🗑️ delete, the text and the linked paper (click to open it)."""
    if not items:
        st.caption("No notes yet.")
        return
    with st.container(key=f"notes_{prefix}", height=420 if len(items) > 5 else "content", border=False):
        for n in reversed(items):
            open_key, widget_key = f"noteedit_{prefix}_{n['id']}", f"notetext_{prefix}_{n['id']}"
            c1, c2, c3 = st.columns([5, 1, 1], vertical_alignment="center")
            c1.caption(n["created"].replace("T", " "))
            c2.button("✏️", key=f"noteeditbtn_{prefix}_{n['id']}", type="tertiary", help="Edit",
                      on_click=_toggle, args=(open_key,))
            c3.button("🗑️", key=f"notedel_{prefix}_{n['id']}", type="tertiary", help="Delete",
                      on_click=_delete_note, args=(n["id"],))
            if ss.get(open_key):
                st.text_input("Edit note", value=n["text"], key=widget_key, label_visibility="collapsed",
                              help="Enter to save; empty deletes the note",
                              on_change=_save_note, args=(n["id"], widget_key, open_key))
            else:
                st.markdown(n["text"])
            pid = n.get("paper_id")
            if pid in by_id:
                st.button(f"📄 {by_id[pid].title}", key=f"notepaper_{prefix}_{n['id']}", type="tertiary",
                          width="stretch", on_click=_open_from_overview, args=(pid,), help="Open this paper")
            elif pid:
                st.caption("📄 (paper no longer listed)")
            st.divider()


# ---------- sidebar ----------

with st.sidebar:
    st.markdown("#### 📚 SLR RAG")
    st.radio("Round", [1, 2], key="round", horizontal=True, label_visibility="collapsed", on_change=_switch_round,
             format_func={1: "Round 1", 2: "Round 2 · taxonomy"}.get,
             help="Round 2 re-codes every paper for the taxonomy (data/new_annotations/). "
                  "Round 1 stays as it is and is shown read only there.")
    if R2:
        st.button("🧬 Taxonomy", width="stretch", type="primary" if ss.view == "taxonomy" else "secondary",
                  on_click=_set_view, args=("paper" if ss.view == "taxonomy" else "taxonomy",),
                  help="Dimensions and their values: counts, definitions, rename/merge/move, tables, AI batch, export")
    else:
        st.button("🏷️ Tags & approaches", width="stretch", type="primary" if ss.view == "coding" else "secondary",
                  on_click=_set_view, args=("paper" if ss.view == "coding" else "coding",),
                  help="Overview of all tags and approaches: counts, papers, descriptions, rename and merge")
    with st.expander("📝 Notes", key="notes_box"):  # fixed label: a changing label would close it
        st.text_input("New note", key="note_new", placeholder="Write a thought, press Enter",
                      label_visibility="collapsed", on_change=_add_note)
        st.checkbox("Link to the open paper", key="note_link", value=True,
                    help="Unticked (or in the Tags & approaches overview), the note is not linked to a paper")
        st.caption(f"{len(all_notes)} note(s) · `data/notes.json`")
        render_notes(all_notes, "side")

    with st.expander("⚙️ Models & tools"):
        model_names = list(settings.chat_models)
        if ss.get("chat_model_name") not in settings.chat_models:
            ss.pop("chat_model_name", None)  # removed from config
        st.selectbox("Chat model", model_names, index=model_names.index(settings.chat_model),
                     key="chat_model_name", format_func=lambda n: f"{n} ({settings.chat_models[n].model})",
                     help="Used for chat and Fill with AI. Add models under chat_models in config/settings.yaml.")
        emb_spec = settings.embedding_models[settings.embedding_model]
        st.caption(f"Embeddings: {settings.embedding_model} ({emb_spec.model})")
        st.button("🔄 Rescan papers folder", on_click=_rescan, width="stretch")
        if st.button("🧠 Build / update index", width="stretch",
                     help="Embed new papers for related-paper search. Already indexed papers are skipped."):
            bar = st.progress(0.0, text="Indexing…")
            try:
                n, no_text = index.index_papers(
                    papers, settings, progress=lambda i, t, p: bar.progress(i / t, text=f"{i}/{t}: {p.title[:40]}")
                )
                bar.empty()
                st.success(f"Indexed {n} new paper(s).")
                if no_text:
                    st.warning("No extractable text (scanned PDF?): " + ", ".join(p.filename for p in no_text))
            except Exception as e:
                bar.empty()
                st.error(f"Indexing failed: {e}")
        if R2:
            csv = taxonomy.export_table(papers, settings, review, tax).to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ Export round 2 (CSV)", csv, "slr_round2_export.csv", "text/csv", width="stretch",
                               help="Round-1 decision/approaches/tags, round-2 decision, one column per dimension, "
                                    "new extraction fields")
        if scope and not R2:
            table = screening.export(records, scope, papers, settings, review)
            st.download_button("⬇️ Export CSV", table.to_csv(index=False).encode("utf-8-sig"),
                               "slr_extraction_export.csv", "text/csv", width="stretch",
                               help="All rows of your screening CSVs plus the review and extraction columns")
        elif papers and not R2:
            csv = store.export_table(papers, settings, review).to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ Export CSV", csv, "slr_export.csv", "text/csv", width="stretch")
        if scope:
            st.caption(f"Updated copies of your CSVs: `{(settings.data_dir / 'reviewed').relative_to(settings.data_dir.parent)}`")
        if scope and scope.hidden:
            st.caption(f"{len(scope.hidden)} PDF(s) in `{settings.papers_dir.name}/` are not in a CSV and are hidden.")

    # warnings at the top, so they are seen
    for error in ss.get("reviewed_errors", []) if scope else []:
        st.warning(f"Could not update {error}. Close it (e.g. in Excel); it is retried after your next change.")
    if scope and scope.missing:
        with st.expander(f"⚠️ {len(scope.missing)} CSV row(s) without a PDF"):
            st.caption("Put these PDFs next to their CSV and click **Rescan papers folder**.")
            for row in scope.missing:
                where = f"📁 {row[screening.FOLDER]} · " if row.get(screening.FOLDER) else ""
                st.caption(f"{where}{row[screening.ID] or '?'} · {row[screening.TITLE] or row[screening.PDF]}")
    missing = {llm.missing_key(s.provider) for s in (settings.chat_models[ss.chat_model_name], emb_spec)} - {None}
    for env in sorted(missing):
        st.warning(f"`{env}` is not set. Add it to `.env` to use AI features.")

    # Databases (top-level folders of papers/) are listed; clicking one opens its papers.
    # Status buttons, decision and search filter the papers. Status only changes when set by hand.
    # Each session (app start or browser refresh) starts on the first status (todo).
    databases = sorted({database_of(p.paper_id) for p in papers}, key=str.lower)
    if ss.get("open_db") not in databases:
        ss.open_db = None
    in_db = [p.paper_id for p in papers if ss.open_db is None or database_of(p.paper_id) == ss.open_db]

    # Two separate filters that combine: the status row (All / statuses / Pending) and the decision row
    # (nothing selected = every decision). Each row counts the papers that pass the other row.
    def status_ok(pid: str, status) -> bool:
        if status in (None, ALL):
            return True
        if status == PENDING:
            return pending_of(pid)
        # pending papers are set aside: they leave todo until unmarked, but stay in the other statuses
        return status_of(pid) == status and not (status == cfg.statuses[0] and pending_of(pid))

    def decision_ok(pid: str, decision) -> bool:
        return decision is None or decision_of(pid) == decision

    ss.setdefault("status_view", cfg.statuses[0])
    status_names = {ALL: "All", **{s: nice(s) for s in cfg.statuses}, PENDING: "Pending"}
    status_names = {s: f"{n} · {sum(status_ok(p, s) and decision_ok(p, ss.get('decision_view')) for p in in_db)}"
                    for s, n in status_names.items()}
    view = st.segmented_control("Status", list(status_names), format_func=status_names.get, key="status_view",
                                label_visibility="collapsed")
    decision_names = {d: f"{nice(d)} · {sum(status_ok(p, view) and decision_ok(p, d) for p in in_db)}"
                      for d in cfg.decisions}
    decision = st.segmented_control("Decision", list(decision_names), format_func=decision_names.get,
                                    key="decision_view", label_visibility="collapsed")
    query = st.text_input("Search", key="list_query", placeholder="🔎 Search",
                          label_visibility="collapsed").strip().lower()

    def shown(pid: str) -> bool:
        return status_ok(pid, view) and decision_ok(pid, decision)

    matching = [
        p.paper_id
        for p in sorted(papers, key=lambda p: (p.folder != "", p.folder.lower(), p.filename.lower()))
        if shown(p.paper_id) and (not query or query in p.title.lower() or query in p.filename.lower())
    ]
    # `ordered` (what the list shows, folder then file name) is also what ◀ ▶ step through.
    ordered = [pid for pid in matching if ss.open_db is None or database_of(pid) == ss.open_db]
    target = 1  # clicking a paper always opens it on the left; "Swap papers" moves it to the right
    if query and ss.open_db is None:  # search across all databases
        render_paper_list(matching, target)
    else:
        for db in databases:
            pids = [pid for pid in matching if database_of(pid) == db]
            is_open = ss.open_db == db
            st.button(f"{db or '(top level)'} · {len(pids)}", key=f"db_{db or '_top'}", width="stretch",
                      type="primary" if is_open else "secondary", on_click=_toggle_db, args=(db,),
                      icon=":material/folder_open:" if is_open else ":material/folder:")
            if is_open:
                render_paper_list(pids, target)

    st.toggle("Compare two papers", key="compare")
    if ss.compare:
        st.button("Swap papers", key="swap", icon=":material/swap_horiz:", width="stretch", on_click=_swap,
                  help="Clicking a paper opens it on the left. Swap to move it to the right.")


if not papers:
    if scope:
        st.info(f"None of the PDFs in `{settings.papers_dir}` is listed in its folder's CSV file. "
                "PDFs are matched by the `pdf_filename` column or by `item_id`.")
    else:
        st.info(f"No PDFs found. Put your papers in `{settings.papers_dir}` and click **Rescan papers folder**.")
    st.stop()


# ---------- panel parts ----------

def field_widget(f: FieldDef, current, key: str):
    kw = {"key": key, "help": f.description or None}
    if f.type in ("text", "longtext") and isinstance(current, list):  # field was a multi-select before
        current = "; ".join(map(str, current))
    if f.type == "text":
        return st.text_input(f.label, value=current or "", placeholder=f.placeholder or None, **kw).strip() or None
    if f.type == "longtext":
        return st.text_area(f.label, value=current or "", height=f.height or 80, placeholder=f.placeholder or None,
                            **kw).strip() or None
    if f.type == "number":
        value = float(current) if isinstance(current, (int, float)) and not isinstance(current, bool) else None
        return st.number_input(f.label, value=value, **kw)
    if f.type == "bool":
        names = {None: "—", True: "Yes", False: "No"}
        opts = [None, True, False]
        return st.selectbox(f.label, opts, index=opts.index(current) if current in opts else 0,
                            format_func=names.get, **kw)
    if f.type == "select":
        opts = [None, *with_current(f.options, current)]
        return st.selectbox(f.label, opts, index=opts.index(current),
                            format_func=lambda x: "—" if x is None else x, **kw)
    if f.type == "multiselect":
        current = current or []
        opts = f.options + [x for x in current if x not in f.options]
        return st.multiselect(f.label, opts, default=current, **kw)
    raise ValueError(f.type)


def render_header(slot: int, pid: str):
    paper = by_id[pid]
    title, file = html.escape(paper.title), html.escape(paper.filename.split("/")[-1])
    with st.container(key=f"header_{slot}"):
        c1, c2, c3, c4 = st.columns([1, 13, 1, 1], vertical_alignment="center")
        c1.button("◀", key=f"prev_{slot}", on_click=_step, args=(slot, ordered, -1), help="Previous paper",
                  disabled=not ordered)
        c2.html(f'<div class="paper-head"><b title="{title}">{title}</b><span>{file}</span></div>')
        pending = pending_of(pid)
        c3.button("🕓", key=f"pending_{slot}_{pid}", type="primary" if pending else "secondary",
                  on_click=_toggle_pending, args=(pid,),
                  help="Pending: click to unmark" if pending else "Mark as pending (to deal with later)")
        c4.button("▶", key=f"next_{slot}", on_click=_step, args=(slot, ordered, 1), help="Next paper",
                  disabled=not ordered)


def render_pdf(slot: int, pid: str, height: int):
    with st.container(key=f"pdfpanel_{slot}"):
        error = _pdfjs_ready()
        if error:
            st.warning(f"Could not download the PDF.js viewer ({error}). Showing the browser's viewer instead.")
            st.iframe(by_id[pid].path, height=height)
            return
        goto = ss.get(f"goto_{pid}") or {}
        st.iframe(viewer.viewer_url(by_id[pid], goto.get("page"), goto.get("search"), goto.get("nonce", 0)),
                  height=height)


def render_decision(slot: int, pid: str, ann: dict):
    with st.container(key=f"decisionbox_{slot}"):
        if R2:
            render_round1_decision(slot, pid, ann)
        c1, c2 = st.columns(2)
        statuses = with_current(cfg.statuses, ann["status"])
        c1.selectbox("Status", statuses, index=statuses.index(ann["status"]), key=f"status_{RK}{slot}_{pid}",
                     on_change=_save_attr, args=(pid, "status", f"status_{RK}{slot}_{pid}"))
        decisions = with_current(cfg.decisions, ann["decision"])
        c2.selectbox("Decision", decisions, index=decisions.index(ann["decision"]), key=f"decision_{RK}{slot}_{pid}",
                     on_change=_save_attr, args=(pid, "decision", f"decision_{RK}{slot}_{pid}"))
        # exclude and unsure (e.g. maybe) ask for reasons from the same list; their order is kept.
        # The box always shows what is on disk, so its state is set before it is drawn.
        asks_reason = ann["decision"] in cfg.reason_decisions
        reasons_key = f"reasons_{RK}{slot}_{pid}"
        ss[reasons_key] = ann["decision_reasons"]
        st.multiselect(
            "Unsure reasons" if cfg.unsure_decision and ann["decision"] == cfg.unsure_decision else "Exclusion reasons",
            [*cfg.exclusion_reasons, *(r for r in ann["decision_reasons"] if r not in cfg.exclusion_reasons)],
            key=reasons_key, disabled=not asks_reason, on_change=_save_attr, args=(pid, "decision_reasons", reasons_key),
            placeholder="Choose in order of importance" if asks_reason else
            "Set the decision to " + " or ".join(f"'{d}'" for d in cfg.reason_decisions) + " to choose reasons",
            help="Kept in the order you choose them (first = main reason). "
                 "To move a reason to the end, remove it (×) and choose it again.")
        st.text_input("Decision note", value=ann.get("decision_note", ""), key=f"xnote_{RK}{slot}_{pid}",
                      placeholder="Details about the decision",
                      on_change=_save_attr, args=(pid, "decision_note", f"xnote_{RK}{slot}_{pid}"))
        if ann["pending"]:
            st.text_input("🕓 Pending note", value=ann.get("pending_note", ""), key=f"pnote_{RK}{slot}_{pid}",
                          placeholder="Why it's pending / what's left",
                          on_change=_save_attr, args=(pid, "pending_note", f"pnote_{RK}{slot}_{pid}"))
        if R2:
            render_round1_coding(pid)
        else:
            render_coding(slot, pid, ann)
        render_links(slot, pid, ann)
        render_relation_note(slot, pid, ann)


# ---------- round 2 ----------

def ai_context(pid: str, with_new: bool = False) -> str:
    """Round-1 coding (and the saved round-2 extraction) of a paper, given to the AI as hints."""
    return assist.context_text(old_ann(pid), review, ann_of(pid) if with_new else None, tax, approaches)


def _accept_decision(pid: str):
    a = ann_of(pid)
    s = a.get("ai_decision") or {}
    if s.get("decision") in tax.decisions:
        a["decision"] = s["decision"]
        a["decision_reasons"] = s.get("reasons", []) if a["decision"] in tax.reason_decisions else []
        if not a.get("decision_note") and s.get("rationale"):
            a["decision_note"] = s["rationale"]
        store.save(a, asettings)
        st.toast("Decision saved ✓")


def render_round1_decision(slot: int, pid: str, ann: dict):
    """Round-1 decision (read only) and the AI's round-2 decision suggestion with Accept."""
    old = old_ann(pid)
    reasons = "; ".join(old.get("decision_reasons", []))
    note = old.get("decision_note", "")
    c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
    c1.caption(f"**Round 1:** {old['decision']}" + (f" · {reasons}" if reasons else "") + (f" · _{note}_" if note else ""))
    if c2.button("✨ Suggest decision", key=f"aidec_{slot}_{pid}", width="stretch",
                 help="The AI reads the paper (and your round-1 coding) and proposes a decision. Nothing changes "
                      "until you click Accept."):
        with st.spinner("Reading the paper…"):
            try:
                result = assist.suggest_decision(by_id[pid], settings, tax, ai_context(pid), ss.chat_model_name)
            except Exception as e:
                st.error(f"AI decision failed: {e}")
                result = None
        if result is not None:
            a = ann_of(pid)
            a["ai_decision"], a["ai_model"] = result, ss.chat_model_name
            store.save(a, asettings)
            st.rerun()
    s = ann.get("ai_decision") or {}
    if s.get("decision"):
        c1, c2, c3 = st.columns([3, 0.9, 0.5], vertical_alignment="center")
        reasons = "; ".join(s.get("reasons") or [])
        c1.caption(f"✨ **AI: {s['decision']}**" + (f" · {reasons}" if reasons else "") +
                   (f" — {s['rationale']}" if s.get("rationale") else ""))
        same = s["decision"] == ann["decision"] and (s.get("reasons") or []) == ann["decision_reasons"]
        c2.button("Accept", key=f"aidecok_{slot}_{pid}", width="stretch", disabled=same, on_click=_accept_decision,
                  args=(pid,), help="Use the AI decision and reasons (and its rationale as note if you have none)")
        if s.get("page"):
            c3.button(f"p.{s['page']}", key=f"aidecpg_{slot}_{pid}", type="tertiary", on_click=_goto,
                      args=(pid, s["page"], s.get("evidence")), help=f"“{s.get('evidence') or ''}”")


def render_round1_coding(pid: str):
    """Round-1 tags, approaches and notes, read only."""
    old = old_ann(pid)
    by_number = {a["number"]: a for a in approaches}
    if old.get("approaches"):
        st.caption("**R1 approaches:** " + " · ".join(
            coding.approach_label(by_number[n]) if n in by_number else str(n) for n in old["approaches"]),
            help="\n\n".join(f"{coding.approach_label(by_number[n])}: {by_number[n]['description']}"
                             for n in old["approaches"] if n in by_number and by_number[n]["description"]) or None)
    if old.get("tags"):
        st.caption("**R1 tags:** " + " · ".join(old["tags"]))
    for n in (n for n in all_notes if n.get("paper_id") == pid):
        st.caption(f"📝 {n['text']}")


def _value_text(v) -> str:
    if isinstance(v, list):
        return "; ".join(map(str, v))
    if isinstance(v, bool):
        return "Yes" if v else "No"
    return str(v)


def render_old_extraction(slot: int, pid: str):
    """Round-1 extraction, read only, in its sections; evidence of the AI fill jumps to the page."""
    old = old_ann(pid)
    values, suggestions = old.get("fields") or {}, old.get("ai_suggestions") or {}
    sections: dict[str, list[FieldDef]] = {}
    for f in review.fields:
        sections.setdefault(f.section, []).append(f)
    st.markdown("**Round 1 (read only)**")
    for title, fields in sections.items():
        filled = [f for f in fields if values.get(f.name) not in (None, "", [])]
        with st.expander(f"**{title}** · {len(filled)}/{len(fields)}") if title else st.container():
            if not filled:
                st.caption("Nothing filled.")
            for f in filled:
                spec = values.get(f.specify_name) if f.specify else None
                st.markdown(f"<small><b>{html.escape(f.label)}</b></small>", unsafe_allow_html=True)
                st.markdown(_value_text(values[f.name]) + (f" ({spec})" if spec else ""))
                s = suggestions.get(f.name) or {}
                if s.get("page"):
                    st.button(f"p. {s['page']}", key=f"oldgo_{slot}_{pid}_{f.name}", type="tertiary",
                              on_click=_goto, args=(pid, s["page"], s.get("evidence")),
                              help=f"AI evidence: “{s.get('evidence') or ''}”")


def _save_dim(pid: str, name: str, widget_key: str):
    dim = tax.dimension(name)
    a = ann_of(pid)
    values = taxonomy.clean_values(ss[widget_key], taxonomy.vocabulary(store.load_all(asettings), dim), dim.multi)
    a["dims"] = {k: v for k, v in ({**a["dims"], name: values}).items() if v}
    store.save(a, asettings)
    st.toast("Saved ✓")


def _use_ai_dims(pid: str, names: list[str]):
    """Take the AI values for these dimensions (replacing yours there)."""
    a = ann_of(pid)
    vocab_saved = store.load_all(asettings)
    for name in names:
        dim, s = tax.dimension(name), (a.get("ai_dims") or {}).get(name) or {}
        if dim and s.get("values"):
            a["dims"][name] = taxonomy.clean_values(s["values"], taxonomy.vocabulary(vocab_saved, dim), dim.multi)
    store.save(a, asettings)
    st.toast("Saved ✓")


def _add_dimension(prefix: str):
    label = (ss.get(f"{prefix}_label") or "").strip()
    if not label:
        return
    dim = taxonomy.add_dimension(taxonomy_paths()[1], tax, label, ss.get(f"{prefix}_question") or "",
                                 ss.get(f"{prefix}_kind") or "taxonomy", bool(ss.get(f"{prefix}_multi")))
    st.toast(f"Dimension “{dim.label}” added to config/dimensions.yaml ✓")


def render_add_dimension(prefix: str):
    with st.popover("+ Dimension", width="stretch", help="A new dimension for all papers (config/dimensions.yaml)"):
        with st.form(f"{prefix}_form", border=False, clear_on_submit=True):
            st.text_input("Label", key=f"{prefix}_label", placeholder="e.g. D8 Simulation horizon")
            st.text_area("Question", key=f"{prefix}_question", height=68,
                         placeholder="What does this dimension answer? (help text and AI instruction)")
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            c1.selectbox("Kind", KINDS, index=1, key=f"{prefix}_kind",
                         help="hierarchy = a level of the taxonomy tree (one value, added below the last level); "
                              "taxonomy = facet or profile; flexible = free column (tools, formalisms, ...)")
            c2.checkbox("Several values per paper", key=f"{prefix}_multi")
            st.form_submit_button("Add dimension", type="primary", on_click=_add_dimension, args=(prefix,))


def run_dimension_ai(pid: str, names: list[str] | None = None) -> bool:
    """Ask the AI for values of these dimensions (all if None) and keep them as suggestions on the paper."""
    pool = store.load_all(asettings)
    vocab = {d.name: taxonomy.vocabulary(pool, d) for d in tax.dimensions}
    mine = ann_of(pid).get("dims") or {}
    result = assist.suggest_dimensions(by_id[pid], settings, tax, vocab, taxonomy.load_definitions(settings),
                                       ai_context(pid, with_new=True), names, ss.chat_model_name,
                                       cell={d.name: mine.get(d.name, []) for d in tax.hierarchy})
    a = ann_of(pid)
    a["ai_dims"] = {**(a.get("ai_dims") or {}), **result}
    a["ai_model"] = ss.chat_model_name
    store.save(a, asettings)
    return bool(result)


DIMENSION_GROUPS = (("hierarchy", "Hierarchy (one value per level)"), ("taxonomy", "Facets and profiles"),
                    ("flexible", "Further characteristics"))
KINDS = ["hierarchy", "taxonomy", "flexible"]


def render_dimensions(slot: int, pid: str, ann: dict):
    """One tag box per dimension (values grow as tags), the AI's suggestion under each, + Dimension."""
    if not tax.dimensions:
        st.info("No dimensions yet. Add one with **+ Dimension** or in `config/dimensions.yaml`.")
    pool = {p: a for p, a in saved.items()}
    definitions = taxonomy.load_definitions(settings)
    ai = ann.get("ai_dims") or {}
    c1, c2, c3 = st.columns([1.3, 1.3, 1], vertical_alignment="center")
    if c1.button("✨ Suggest with AI", key=f"aidims_{slot}_{pid}", type="primary", width="stretch",
                 disabled=not tax.dimensions,
                 help="The AI reads the paper, your round-1 coding and the saved new extraction, and proposes values "
                      "(preferring existing ones). They are shown under each box; nothing changes until you use them."):
        with st.spinner("Reading the paper and classifying…"):
            try:
                run_dimension_ai(pid)
            except Exception as e:
                st.error(f"AI suggestion failed: {e}")
            else:
                st.rerun()
    with_values = [n for n, s in ai.items() if s.get("values") and tax.dimension(n)]
    c2.button("Use all AI values", key=f"aidimsall_{slot}_{pid}", width="stretch", disabled=not with_values,
              on_click=_use_ai_dims, args=(pid, with_values), help="Replace your values by the AI's where it has some")
    with c3:
        render_add_dimension(f"newdim_{slot}_{pid}")
    empty = taxonomy.empty_dimensions(ann, tax)
    if ann["status"] == tax.done_status and empty:
        st.warning("Done, but empty: " + ", ".join(d.label for d in empty))
    label = taxonomy.cell_label(ann, tax)
    for kind, title in DIMENSION_GROUPS:
        dims = [d for d in tax.dimensions if d.kind == kind]
        if dims:
            st.markdown(f"**{title}**")
        if kind == "hierarchy" and dims:
            st.caption(f"Cell: **{label}**" if label else "Cell: choose one value per level, from top to bottom.")
        skipped = [d for d in dims if not taxonomy.applicable(d, ann, tax) and not (ann.get("dims") or {}).get(d.name)]
        if skipped:
            st.caption("Not applicable in this cell: " + ", ".join(d.label for d in skipped))
        for d in dims:
            if d in skipped:
                continue
            key = f"dim_{slot}_{pid}_{d.name}"
            mine = (ann.get("dims") or {}).get(d.name, [])
            ss[key] = mine  # from disk (the overview can rename values)
            st.multiselect(d.label, sorted({*taxonomy.vocabulary(pool, d), *mine}, key=str.casefold), key=key,
                           accept_new_options=True, max_selections=None if d.multi else 1,
                           placeholder="Choose or type a new value" + ("" if d.multi else " (one)"),
                           help=d.question or None, on_change=_save_dim, args=(pid, d.name, key))
            defs = [f"**{v}**: {definitions[d.name][v]}" for v in mine if definitions.get(d.name, {}).get(v)]
            if defs:
                st.caption(" · ".join(defs))
            s = ai.get(d.name)
            if s is not None:
                shown = ", ".join(f"{v} 🆕" if v in (s.get("new") or []) else v for v in s.get("values") or []) or "—"
                cc = st.columns([5, 0.9, 0.6], vertical_alignment="center")
                cc[0].caption(f"✨ AI: **{shown}**" + (f" — {s['reason']}" if s.get("reason") else ""))
                cc[1].button("Use", key=f"aidimuse_{slot}_{pid}_{d.name}", type="tertiary",
                             disabled=not s.get("values") or s["values"] == mine,
                             on_click=_use_ai_dims, args=(pid, [d.name]))
                if s.get("page"):
                    cc[2].button(f"p.{s['page']}", key=f"aidimpg_{slot}_{pid}_{d.name}", type="tertiary",
                                 on_click=_goto, args=(pid, s["page"], s.get("evidence")),
                                 help=f"“{s.get('evidence') or ''}”")


def render_coding(slot: int, pid: str, ann: dict):
    """Tags and approaches: pick existing ones or type a new one. The boxes always show what is on disk
    (the overview page can rename or merge), so their state is set before they are drawn."""
    by_number = {a["number"]: a for a in approaches}
    tags_key, appr_key = f"tags_{slot}_{pid}", f"appr_{slot}_{pid}"
    mine = [by_number[n] for n in ann["approaches"] if n in by_number]
    ss[tags_key] = ann["tags"]
    ss[appr_key] = [coding.approach_label(a) for a in mine]
    c1, c2 = st.columns(2)
    c1.multiselect("Tags", sorted({*coding.tag_vocabulary(saved), *ann["tags"]}, key=str.casefold), key=tags_key,
                   accept_new_options=True, placeholder="Choose or type a new tag",
                   filter_mode="prefix",  # few suggestions, so "Add: …" (always listed last) stays near the top
                   on_change=_save_tags, args=(pid, tags_key))
    c2.multiselect("Approaches", [coding.approach_label(a) for a in approaches], key=appr_key,
                   accept_new_options=True, placeholder="Choose or type a new approach",
                   help="A new name becomes the next numbered approach. "
                        "Descriptions are edited under 🏷️ Tags & approaches in the sidebar.",
                   on_change=_save_approaches, args=(pid, appr_key))
    for a in mine:
        if a["description"]:
            st.caption(f"**{coding.approach_label(a)}**: {a['description']}")
    for n in (n for n in all_notes if n.get("paper_id") == pid):
        st.caption(f"📝 {n['text']}")


def render_relation_note(slot: int, pid: str, ann: dict):
    """The note is shown as text; the box to write it only opens with "Add / Edit relation note"."""
    open_key, widget_key = f"editnote_{RK}{slot}_{pid}", f"rel_note_{RK}{slot}_{pid}"
    note = ann.get("relation_note", "")
    editing = ss.get(open_key, False)
    with st.container(key=f"relnote_{slot}"):
        c1, c2 = st.columns([1.2, 1], vertical_alignment="center")
        c1.caption("**Relation note**")
        c2.button("Cancel" if editing else ("Edit relation note" if note else "Add relation note"),
                  key=f"notebtn_{RK}{slot}_{pid}", type="tertiary", width="stretch",
                  icon=":material/close:" if editing else (":material/edit:" if note else ":material/add:"),
                  on_click=_toggle, args=(open_key,))
        if editing:
            st.text_input("Relation note", value=note, key=widget_key, label_visibility="collapsed",
                          placeholder="How this paper relates to the linked papers (Enter to save)",
                          on_change=_save_and_close, args=(pid, "relation_note", widget_key, open_key))
        else:
            st.caption(note or "No note yet.")


def render_links(slot: int, pid: str, ann: dict):
    """The related papers (always listed). "Add related paper" shows a database and a paper picker;
    the chosen paper is linked (both ways) right away and appears in the list."""
    other = 2 if slot == 1 else 1
    adding_key = f"adding_{slot}_{pid}"
    with st.container(key=f"links_{slot}"):  # title and file name side by side
        c1, c2 = st.columns([1.2, 1], vertical_alignment="center")
        c1.caption(f"**Related papers ({len(ann['linked_papers'])})**")
        adding = ss.get(adding_key, False)
        c2.button("Cancel" if adding else "Add related paper", key=f"add_{slot}_{pid}", type="tertiary",
                  icon=":material/close:" if adding else ":material/add:", width="stretch",
                  on_click=_toggle, args=(adding_key,))
        if adding:
            db_key, paper_key = f"reldb_{slot}_{pid}", f"relpaper_{slot}_{pid}"
            databases = sorted({database_of(p.paper_id) for p in papers}, key=str.lower)
            c1, c2 = st.columns([1, 2])
            db = c1.selectbox("Database", databases, index=None, key=db_key, placeholder="Database",
                              format_func=lambda d: d or "(top level)")
            candidates = [p.paper_id for p in papers if db is not None and database_of(p.paper_id) == db
                          and p.paper_id != pid and p.paper_id not in ann["linked_papers"]]
            c2.selectbox("Paper", candidates, index=None, key=paper_key, format_func=lambda x: by_id[x].title,
                         placeholder="Choose a database first" if db is None else "Choose a paper (type to search)",
                         disabled=db is None, on_change=_link_selected, args=(pid, paper_key, adding_key))
        if not ann["linked_papers"]:
            st.caption("None yet.")
        saved_names = dict(zip(ann["linked_papers"], ann.get("linked_files", [])))
        for lid in ann["linked_papers"]:
            c = st.columns([6.5, 3.5, 0.7, 0.7], vertical_alignment="center")
            if lid not in by_id:
                c[0].caption("(PDF no longer in the folder)")
                c[1].caption(saved_names.get(lid, lid))
            else:
                c[0].markdown(f"🔗 {title_with_authors(lid)}")
                c[1].caption(store.file_stem(by_id[lid].filename))
                c[2].button("", icon=":material/open_in_new:", key=f"openl_{slot}_{pid}_{lid}", on_click=_open,
                            args=(other, lid), help="Open side by side", type="tertiary")
            c[3].button("", icon=":material/link_off:", key=f"unlink_{slot}_{pid}_{lid}", on_click=_unlink,
                        args=(pid, lid), help="Unlink", type="tertiary")


def _extracted(pid: str) -> dict:
    """A paper's filled extraction values: the saved ones, overlaid with its unsaved AI or copied values.
    A specify box goes along with its field even when empty, so it never ends up next to another answer."""
    values = ann_of(pid)["fields"] | ss.get(f"draft{RK}_{pid}", {})
    out = {}
    for f in cfg.fields:
        filled = values.get(f.name) not in (None, "", [])
        if filled:
            out[f.name] = values[f.name]
        if f.specify and (filled or values.get(f.specify_name)):
            out[f.specify_name] = values.get(f.specify_name)
    return out


def _copy_extraction(src: str, dst: str):
    """Put src's values into dst's form as unsaved values (Save stores them, Discard drops them).
    Tags and approaches have no unsaved state: src's are added to dst's and saved right away."""
    values = _extracted(src)
    if values:
        ss[f"draft{RK}_{dst}"] = ss.get(f"draft{RK}_{dst}", {}) | values
        ss[f"ver{RK}_{dst}"] = ss.get(f"ver{RK}_{dst}", 0) + 1  # new widget keys, so widgets pick up the values
    if R2:  # round-1 tags and approaches are not copied in round 2
        return
    a, b = ann_of(src), ann_of(dst)
    merged = {k: list(dict.fromkeys([*b[k], *a[k]])) for k in ("tags", "approaches")}
    if any(merged[k] != b[k] for k in merged):
        store.save(b | merged, settings)
        st.toast("Tags and approaches saved ✓")


def render_extraction(slot: int, pid: str, ann: dict):
    """The extraction form of the current round (round 2: the new fields of config/taxonomy.yaml)."""
    if not cfg.fields:
        st.info("No fields defined. Add them under `sections:` in `config/" + ("taxonomy" if R2 else "review") + ".yaml`.")
        return
    paper = by_id[pid]
    # Fill with AI results stay in memory (draft = field values, pending = values + quotes + pages)
    # until Save stores them with the fields; Discard drops them.
    draft_key, ver_key, pending_key = f"draft{RK}_{pid}", f"ver{RK}_{pid}", f"ai_pending{RK}_{pid}"
    section_titles = list(dict.fromkeys(f.section for f in cfg.fields if f.section))

    draft = ss.get(draft_key, {})
    c1, c2 = st.columns(2, vertical_alignment="center")
    if ss.compare:
        src, side = (current_paper(2), "right") if slot == 1 else (current_paper(1), "left")
        src_ann = ann_of(src)
        c2.button(f"Copy from {side} paper", key=f"copyfrom_{slot}_{pid}", width="stretch",
                  icon=":material/content_copy:", on_click=_copy_extraction, args=(src, pid),
                  disabled=src == pid or not (_extracted(src) or src_ann["tags"] or src_ann["approaches"]),
                  help=f"Fill this form with all extraction values of the {side} paper (save edits there first). "
                       "They replace the values here, also unsaved edits; fields that are empty in the "
                       f"{side} paper stay as they are. The form is only saved when you click Save; the tags and approaches "
                       "are added to this paper's and saved right away.")
    if draft:
        st.caption("Unsaved AI or copied values are filled in below. Check them, then click **Save**.")
    part = None
    if len(section_titles) > 1:
        part = c2.selectbox("Fill", [None, *section_titles], key=f"aipart{RK}_{slot}_{pid}",
                            format_func=lambda t: "All sections" if t is None else t, label_visibility="collapsed",
                            help="Fill with AI: every field, or only one section (the other fields stay as they are)")
    if c1.button("✨ Fill with AI", key=f"ai{RK}_{slot}_{pid}", type="primary", width="stretch",
                 help="Read the paper and pre-fill the fields" + (" (your round-1 coding is given as hints)" if R2 else "")
                      + ". Nothing is saved until you click Save."):
        fields = [f for f in cfg.fields if part is None or f.section == part]
        with st.spinner("Reading the paper and extracting fields…"):
            try:
                result = extraction.suggest(paper, settings, cfg, model=ss.chat_model_name, fields=fields,
                                            context=ai_context(pid) if R2 else "")
            except Exception as e:
                st.error(f"AI extraction failed: {e}")
                result = None
        if result is not None:
            old_pending = (ss.get(pending_key) or {}).get("suggestions", {}) if part else {}
            ss[pending_key] = {"suggestions": old_pending | result, "model": ss.chat_model_name}
            new = {name: r["value"] for name, r in result.items() if r and r.get("value") not in (None, [])}
            new |= {f"{name}_specify": r["specify"] for name, r in result.items() if r and r.get("specify")}
            draft = (draft | new) if part else new
            ss[draft_key] = draft
            ss[ver_key] = ss.get(ver_key, 0) + 1  # new widget keys, so widgets pick up the AI values
            st.rerun()

    pending = ss.get(pending_key)
    suggestions = pending["suggestions"] if pending else ann.get("ai_suggestions") or {}

    ver = ss.get(ver_key, 0)
    def current(name: str):
        return draft.get(name, ann["fields"].get(name))

    sections: dict[str, list[FieldDef]] = {}
    for f in cfg.fields:
        sections.setdefault(f.section, []).append(f)

    with st.form(f"form{RK}_{slot}_{pid}_{ver}", border=False):
        values = {}
        for title, fields in sections.items():
            filled = sum(current(f.name) not in (None, "", []) for f in fields)
            box = st.expander(f"**{title}** · {filled}/{len(fields)}", expanded=False) if title else st.container()
            with box:
                row = []  # short fields go two per row; long text, multi-select and "specify" get a full row
                for f in fields:
                    key = f"fld{RK}_{slot}_{pid}_{ver}_{f.name}"
                    if f.specify:
                        c_main, c_spec = st.columns([3, 2], vertical_alignment="bottom")
                        with c_main:
                            values[f.name] = field_widget(f, current(f.name), key=key)
                        values[f.specify_name] = c_spec.text_input(
                            f.specify, value=current(f.specify_name) or "", key=f"{key}_specify").strip() or None
                        continue
                    if f.type in ("longtext", "multiselect"):
                        box = st.container()
                    else:
                        row = row or list(st.columns(2))
                        box = row.pop(0)
                    with box:
                        values[f.name] = field_widget(f, current(f.name), key=key)
        c1, c2 = st.columns(2)
        save_clicked = c1.form_submit_button("💾 Save", type="primary", width="stretch")
        discard_clicked = c2.form_submit_button("Discard unsaved", width="stretch")

    if save_clicked:
        a = ann_of(pid)
        a["fields"].update(values)
        if pending:
            a["ai_suggestions"], a["ai_model"] = pending["suggestions"], pending["model"]
        store.save(a, asettings)
        ss.pop(draft_key, None)
        ss.pop(pending_key, None)
        st.toast("Saved ✓")
        st.rerun()
    if discard_clicked:
        ss.pop(draft_key, None)
        ss.pop(pending_key, None)
        ss[ver_key] = ver + 1
        st.rerun()

    evidence = [(f, suggestions[f.name]) for f in cfg.fields
                if (suggestions.get(f.name) or {}).get("page")]
    if evidence:
        with st.expander("🔍 Show evidence in the PDF"):
            for f, s in evidence:
                st.button(f"p. {s['page']} · {f.label}", key=f"goto{RK}_{slot}_{pid}_{f.name}",
                          on_click=_goto, args=(pid, s["page"], s.get("evidence")),
                          help=f"“{s.get('evidence') or ''}” (click to jump there and highlight it)")


def render_chat(slot: int, pid: str, ann: dict, height: int):
    """The conversation lives in this browser session only (not saved; lost on restart)."""
    chat_key = f"chat_{pid}"
    history = ss.get(chat_key, [])
    box = st.container(height=height)
    with box:
        if not history:
            st.caption("Ask anything about this paper, e.g. *What is the main limitation?* "
                       "or *Which papers in my collection are related to this one?* "
                       "The chat is not saved: it is gone after a restart.")
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    prompt = st.chat_input("Ask about this paper…", key=f"chatin_{slot}_{pid}")
    if prompt:
        history = [*history, {"role": "user", "content": prompt}]
        with box:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    answer = st.write_stream(chat.stream_answer(by_id[pid], history, settings, ss.chat_model_name))
                except Exception as e:
                    st.error(f"Chat failed: {e}")
                    return
        ss[chat_key] = [*history, {"role": "assistant", "content": answer}]
        st.rerun()

    if history and st.button("🗑️ Clear chat", key=f"clear_{slot}_{pid}"):
        ss.pop(chat_key, None)
        st.rerun()


def render_results(slot: int, pid: str, ann: dict, results: list[dict], kind: str):
    """One row per paper: title and file name side by side; hover the title for the matching text.
    Results without a score (author search) have no similarity column or matching text."""
    other = 2 if slot == 1 else 1
    results = [r for r in results if r["paper_id"] in by_id]
    if not results:
        return
    scored = "score" in results[0]
    widths = [0.5, 6, 3.5, *([1.2] if scored else []), 0.7, 0.7]
    with st.container(key=f"results_{kind}_{slot}"):
        for col, text in zip(st.columns(widths), ["#", "Title", "File", *(["Similarity"] if scored else [])]):
            col.caption(f"**{text}**")
        for rank, r in enumerate(results, 1):
            rid = r["paper_id"]
            c = st.columns(widths, vertical_alignment="center")
            c[0].caption(f"{rank}.")
            if scored:
                where = f"p. {r['page']}" if r.get("page") else "abstract"
                c[1].markdown(title_with_authors(rid), help=f"{where}: {r['snippet'][:400]}…")
                c[3].caption(f"{r['score']:.2f}")
            else:
                c[1].markdown(title_with_authors(rid))
            c[2].caption(store.file_stem(by_id[rid].filename))
            if rid in ann["linked_papers"]:
                c[-2].caption("🔗", help="Linked")
            else:
                c[-2].button("", icon=":material/add_link:", key=f"link_{kind}_{slot}_{pid}_{rid}", type="tertiary",
                            on_click=_link, args=(pid, rid), help="Link to this paper")
            c[-1].button("", icon=":material/open_in_new:", key=f"open_{kind}_{slot}_{pid}_{rid}", type="tertiary",
                        on_click=_open, args=(other, rid), help="Open side by side")


def render_related(slot: int, pid: str, ann: dict):
    """Two tasks: papers similar to this one, and papers matching a topic. Results stay until the next search."""
    similar_key, topic_key = f"similar_{pid}", f"topic_{pid}"

    st.markdown("**1. Similar to this paper**")
    if st.button("Find similar papers", key=f"sim_{slot}_{pid}", icon=":material/compare_arrows:",
                 help=f"Top {settings.similar_top_k} papers by similarity of title + abstract (all databases)"):
        try:
            ss[similar_key] = index.similar_to_paper(by_id[pid], settings)
        except Exception as e:
            st.error(str(e))
    render_results(slot, pid, ann, ss.get(similar_key, []), "sim")

    st.markdown("**2. Search papers by topic**")
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    q = c1.text_input("Topic", key=f"q_{slot}_{pid}", placeholder="e.g. resource calendars in simulation",
                      label_visibility="collapsed")
    if c2.button("Search", key=f"search_{slot}_{pid}", disabled=not q, width="stretch",
                 help="Papers with a passage matching the topic (all databases)"):
        try:
            ss[topic_key] = index.search(q, settings, exclude=pid)
        except Exception as e:
            st.error(str(e))
    render_results(slot, pid, ann, ss.get(topic_key, []), "topic")


def render_authors(slot: int, pid: str, ann: dict):
    """Other papers whose CSV author column contains the search text (ignoring case), across all databases."""
    if not scope:
        st.info("Author search uses the author column of the screening CSVs, and this collection has none.")
        return
    q = st.text_input("Author", key=f"author_{slot}_{pid}", label_visibility="collapsed",
                      placeholder="e.g. Aalst (Enter to search)",
                      help="Finds the exact text in the author column, ignoring case. Each database writes names "
                           "differently (W. Aalst, Wil Aalst), so a surname finds the most. Google Scholar cuts "
                           "long author lists short (…), so authors beyond the cut can't be found.")
    if not q.strip():
        return
    text = q.strip().casefold()
    hits = [p.paper_id for p in papers if p.paper_id != pid and p.paper_id in scope.rows
            and text in records.at[scope.rows[p.paper_id], screening.AUTHORS].casefold()]
    hits.sort(key=lambda h: by_id[h].title.lower())  # the same paper from two databases ends up side by side
    st.caption(f"{len(hits)} other paper{'' if len(hits) == 1 else 's'} by “{q.strip()}”")
    render_results(slot, pid, ann, [{"paper_id": h} for h in hits], "author")


def render_review(slot: int, pid: str, chat_height: int):
    ann = ann_of(pid)
    with st.container(key=f"reviewpanel_{slot}"):
        render_decision(slot, pid, ann)
        if R2:
            t1, t5, t2, t3, t4 = st.tabs(["📝 Extraction (old | new)", "🧬 Dimensions", "💬 Chat",
                                          "🔗 Related papers", "👤 Authors"])
            with t5:
                render_dimensions(slot, pid, ann)
        else:
            t1, t2, t3, t4 = st.tabs(["📝 Extraction", "💬 Chat", "🔗 Related papers", "👤 Authors"])
        with t1:
            if R2:
                if not ss.compare:
                    st.toggle("Wide extraction (hide the PDF)", key="wide_extraction",
                              help="Old and new extraction get the full width. Evidence links show the PDF again.")
                old_col, new_col = st.columns(2)
                with old_col:
                    with st.container(key=f"oldext_{slot}", height=chat_height + 140):
                        render_old_extraction(slot, pid)
                with new_col:
                    with st.container(key=f"newext_{slot}", height=chat_height + 140):
                        st.markdown("**Round 2 (new fields)**")
                        render_extraction(slot, pid, ann)
            else:
                render_extraction(slot, pid, ann)
        with t2:
            render_chat(slot, pid, ann, chat_height)
        with t3:
            render_related(slot, pid, ann)
        with t4:
            render_authors(slot, pid, ann)


def current_paper(slot: int) -> str:
    key = f"slot{slot}"
    if ss.get(key) not in by_id:
        pool = ordered or [p.paper_id for p in papers]
        ss[key] = pool[min(slot - 1, len(pool) - 1)]
    return ss[key]


# ---------- tags & approaches overview ----------

def render_paper_rows(pids: list[str], key: str):
    """Clickable titles (open the paper) with their file names and an editable decision."""
    if not pids:
        st.caption("No papers yet.")
        return
    with st.container(key=f"overviewlist_{key}", height=360 if len(pids) > 10 else "content", border=True):
        for pid in pids:
            c1, c2, c3 = st.columns([3, 1, 1.2], vertical_alignment="center")
            c1.button(by_id[pid].title, key=f"ov_{key}_{pid}", type="tertiary", width="stretch",
                      on_click=_open_from_overview, args=(pid,))
            c2.caption(store.file_stem(by_id[pid].filename))
            decision_key = f"ov_decision_{RK}{key}_{pid}"
            ss[decision_key] = decision_of(pid)  # from disk, so a change on the paper's panel shows here too
            c3.selectbox("Decision", with_current(cfg.decisions, decision_of(pid)), key=decision_key,
                         label_visibility="collapsed", on_change=_save_attr, args=(pid, "decision", decision_key))


def _table(frame: pd.DataFrame):
    """A co-occurrence table with empty cells instead of zeros."""
    if frame.empty:
        st.caption("Nothing to show yet.")
    else:
        st.dataframe(frame.astype(str).replace("0", ""), width="stretch")


def _rename_tag(old_key: str, new_key: str):
    old, new = ss.get(old_key), (ss.get(new_key) or "").strip()
    if old and new:
        n = coding.rename_tag(settings, old, new)
        ss[old_key], ss[new_key] = None, ""
        st.toast(f"Changed on {n} paper(s) ✓")


def _remove_tag(name_key: str, confirm_key: str):
    if ss.get(name_key) and ss.get(confirm_key):
        n = coding.remove_tag(settings, ss[name_key])
        ss[name_key], ss[confirm_key] = None, False
        st.toast(f"Removed from {n} paper(s) ✓")


def _add_approach(name_key: str, desc_key: str):
    name = (ss.get(name_key) or "").strip()
    if name:
        number = coding.add_approach(settings, name, ss.get(desc_key) or "")
        st.toast(f"Approach {number} added ✓")


def _edit_approaches(editor_key: str, numbers: list[int]):
    for row, change in ss[editor_key]["edited_rows"].items():
        coding.update_approach(settings, numbers[int(row)], name=change.get("Name"),
                               description=change.get("Description"))
    ss.appr_editor_version = ss.get("appr_editor_version", 0) + 1  # a fresh editor shows the saved values
    st.toast("Saved ✓")


def _merge_approaches(src_key: str, dst_key: str):
    if ss.get(src_key) and ss.get(dst_key):
        n = coding.merge_approaches(settings, ss[src_key], ss[dst_key])
        ss[src_key] = ss[dst_key] = None
        st.toast(f"Merged, {n} paper(s) moved ✓")


def _remove_approach(number_key: str, confirm_key: str):
    if ss.get(number_key) and ss.get(confirm_key):
        n = coding.remove_approach(settings, ss[number_key])
        ss[number_key], ss[confirm_key] = None, False
        st.toast(f"Deleted, it was on {n} paper(s) ✓")


def render_tags_overview(coded: dict[str, dict], active: list[str]):
    counts = coding.tag_counts(coded)
    vocab = coding.tag_vocabulary(coded)
    untagged = sum(not saved.get(pid, {}).get("tags") for pid in active)
    st.caption(f"{len(counts)} tag(s) · {untagged} of {len(active)} not-excluded paper(s) have no tag yet")
    left, right = st.columns([1, 1.4])
    with left:
        table = pd.DataFrame({"Tag": list(counts), "Papers": list(counts.values())}, columns=["Tag", "Papers"])
        st.dataframe(table.sort_values(["Papers", "Tag"], ascending=[False, True]), hide_index=True, width="stretch")
    with right:
        tag = st.selectbox("Papers with tag", vocab, index=None, key="ov_tag", placeholder="Choose a tag")
        if tag:
            render_paper_rows([pid for pid, a in coded.items() if tag in a.get("tags", [])], "tag")
        with st.expander("Rename or merge a tag"):
            old = st.selectbox("Tag", vocab, index=None, key="ov_rename_old", placeholder="Choose a tag")
            new = st.text_input("New name", key="ov_rename_new", placeholder="Type an existing tag to merge")
            target = coding.canonical(new, [t for t in vocab if t != old]) if new.strip() else None
            if old and target in vocab and target != old:
                st.caption(f"Merges **{old}** ({counts[old]} papers) into **{target}** ({counts[target]} papers).")
            st.button("Rename / merge", key="ov_rename_go", disabled=not (old and target),
                      on_click=_rename_tag, args=("ov_rename_old", "ov_rename_new"))
        with st.expander("Remove a tag from all papers"):
            st.selectbox("Tag", vocab, index=None, key="ov_remove_tag", placeholder="Choose a tag")
            st.checkbox("Yes, remove it", key="ov_remove_tag_ok")
            st.button("Remove", key="ov_remove_tag_go", on_click=_remove_tag, args=("ov_remove_tag", "ov_remove_tag_ok"),
                      disabled=not (ss.get("ov_remove_tag") and ss.get("ov_remove_tag_ok")))
    st.markdown("**Tags that occur together** (papers with both; the diagonal is the tag alone)")
    _table(coding.cooccurrence(coded, "tags", "tags"))


def render_approaches_overview(coded: dict[str, dict], active: list[str]):
    counts = coding.approach_counts(coded)
    numbers = [a["number"] for a in approaches]
    labels = {a["number"]: coding.approach_label(a) for a in approaches}
    without = sum(not saved.get(pid, {}).get("approaches") for pid in active)
    st.caption(f"{len(approaches)} approach(es) · {without} of {len(active)} not-excluded paper(s) have none yet")
    with st.form("new_approach", border=False, clear_on_submit=True):
        c1, c2, c3 = st.columns([2, 4, 1], vertical_alignment="bottom")
        c1.text_input("New approach", key="ov_new_name", placeholder="Name")
        c2.text_input("Description (optional)", key="ov_new_desc", placeholder="Short description")
        c3.form_submit_button("Add", icon=":material/add:", width="stretch",
                              on_click=_add_approach, args=("ov_new_name", "ov_new_desc"))
    if approaches:
        editor_key = f"appr_editor_{ss.get('appr_editor_version', 0)}"
        st.data_editor(
            pd.DataFrame({"No.": numbers, "Name": [a["name"] for a in approaches],
                          "Description": [a["description"] for a in approaches],
                          "Papers": [counts[n] for n in numbers]}),
            key=editor_key, hide_index=True, width="stretch", num_rows="fixed", disabled=["No.", "Papers"],
            # Pixels. A stretched table shares spare width equally, so Description is wide enough to leave little spare.
            column_config={"No.": st.column_config.NumberColumn(width=50),
                           "Name": st.column_config.TextColumn(width=200),
                           "Description": st.column_config.TextColumn(width=800),
                           "Papers": st.column_config.NumberColumn(width=60)},
            on_change=_edit_approaches, args=(editor_key, numbers))
        codebook = pd.DataFrame({"number": numbers, "name": [a["name"] for a in approaches],
                                 "description": [a["description"] for a in approaches],
                                 "papers": [counts[n] for n in numbers]})
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.caption("Double-click a name or description to edit it. It is saved when you press Enter or leave the cell.")
        c2.download_button("⬇️ Export approaches", codebook.to_csv(index=False).encode("utf-8-sig"), "approaches.csv",
                           "text/csv", width="stretch", help="The codebook: number, name, description, papers")
    left, right = st.columns([1.4, 1])
    with left:
        number = st.selectbox("Papers in approach", numbers, index=None, key="ov_appr", format_func=labels.get,
                              placeholder="Choose an approach")
        if number:
            pids = [pid for pid, a in coded.items() if number in a.get("approaches", [])]
            tags = coding.tag_counts({pid: coded[pid] for pid in pids})
            if tags:
                st.caption("Their tags: " + ", ".join(f"{t} ({n})" for t, n in tags.most_common()))
            render_paper_rows(pids, "appr")
    with right:
        with st.expander("Merge two approaches"):
            st.selectbox("Move all papers of", numbers, index=None, key="ov_merge_src", format_func=labels.get,
                         placeholder="Approach to dissolve")
            st.selectbox("into", numbers, index=None, key="ov_merge_dst", format_func=labels.get,
                         placeholder="Approach to keep")
            st.caption("The first approach is deleted afterwards; its number is not reused.")
            st.button("Merge", key="ov_merge_go", on_click=_merge_approaches, args=("ov_merge_src", "ov_merge_dst"),
                      disabled=not (ss.get("ov_merge_src") and ss.get("ov_merge_dst")
                                    and ss.ov_merge_src != ss.ov_merge_dst))
        with st.expander("Delete an approach"):
            st.selectbox("Approach", numbers, index=None, key="ov_remove_appr", format_func=labels.get,
                         placeholder="Choose an approach")
            st.checkbox("Yes, delete it (and remove it from its papers)", key="ov_remove_appr_ok")
            st.button("Delete", key="ov_remove_appr_go", on_click=_remove_approach,
                      args=("ov_remove_appr", "ov_remove_appr_ok"),
                      disabled=not (ss.get("ov_remove_appr") and ss.get("ov_remove_appr_ok")))
    st.markdown("**Tags per approach** (number of papers)")
    _table(coding.cooccurrence(coded, "approaches", "tags", row_names=labels))


def render_coding_overview():
    """All tags and approaches of the papers in the review (excluded papers count too)."""
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.markdown("### 🏷️ Tags & approaches")
    c2.button("← Back to paper", on_click=_set_view, args=("paper",), width="stretch")
    kind = st.segmented_control("Show", ["Approaches", "Tags", "Notes"], default="Approaches", key="coding_kind",
                                label_visibility="collapsed")
    coded = {pid: saved[pid] for pid in by_id if pid in saved}
    active = [pid for pid in by_id if decision_of(pid) != review.exclude_decision]
    if kind == "Tags":
        render_tags_overview(coded, active)
    elif kind == "Notes":
        render_notes(all_notes, "overview")
    else:
        render_approaches_overview(coded, active)


# ---------- taxonomy overview (round 2) ----------

def _edit_definitions(editor_key: str, name: str, values: list[str]):
    for row, change in ss[editor_key]["edited_rows"].items():
        if "Definition" in change:
            taxonomy.set_definition(settings, name, values[int(row)], change["Definition"] or "")
    ss.def_editor_version = ss.get("def_editor_version", 0) + 1
    st.toast("Saved ✓")


def _rename_value(name: str, old_key: str, new_key: str):
    old, new = ss.get(old_key), (ss.get(new_key) or "").strip()
    if old and new:
        n = taxonomy.rename_value(asettings, name, old, new)
        ss[old_key], ss[new_key] = None, ""
        st.toast(f"Changed on {n} paper(s) ✓")


def _move_value(name: str, value_key: str, dst_key: str):
    if ss.get(value_key) and ss.get(dst_key):
        n = taxonomy.move_value(asettings, name, ss[value_key], ss[dst_key])
        ss[value_key] = ss[dst_key] = None
        st.toast(f"Moved on {n} paper(s) ✓")


def _remove_value(name: str, value_key: str, confirm_key: str):
    if ss.get(value_key) and ss.get(confirm_key):
        n = taxonomy.remove_value(asettings, name, ss[value_key])
        ss[value_key], ss[confirm_key] = None, False
        st.toast(f"Removed from {n} paper(s) ✓")


def _save_dimension_settings(name: str, prefix: str):
    taxonomy.update_dimension(taxonomy_paths()[1], tax, name, label=ss[f"{prefix}_label"].strip() or name,
                              question=ss[f"{prefix}_question"].strip(), kind=ss[f"{prefix}_kind"],
                              multi=ss[f"{prefix}_multi"])
    st.toast("Saved to config/dimensions.yaml ✓")


def render_dimension_overview(coded: dict[str, dict]):
    if not tax.dimensions:
        st.info("No dimensions yet.")
        render_add_dimension("ovnewdim")
        return
    labels = {d.name: d.label for d in tax.dimensions}
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    name = c1.selectbox("Dimension", list(labels), format_func=labels.get, key="tx_dim")
    with c2:
        render_add_dimension("ovnewdim")
    dim = tax.dimension(name)
    st.caption(f"{dim.question or 'No question yet.'} · {dim.kind} · "
               f"{'several values' if dim.multi else 'one value'} per paper · key `{dim.name}`")
    with st.expander("Edit this dimension"):
        prefix = f"txedit_{name}"
        st.text_input("Label", value=dim.label, key=f"{prefix}_label")
        st.text_area("Question", value=dim.question, key=f"{prefix}_question", height=68)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        c1.selectbox("Kind", KINDS, index=KINDS.index(dim.kind), key=f"{prefix}_kind")
        c2.checkbox("Several values per paper", value=dim.multi, key=f"{prefix}_multi")
        st.button("Save dimension", key=f"{prefix}_go", on_click=_save_dimension_settings, args=(name, prefix))
    counts = taxonomy.counts(coded, name)
    values = taxonomy.vocabulary(coded, dim)
    definitions = taxonomy.load_definitions(settings).get(name, {})
    editor_key = f"def_editor_{name}_{ss.get('def_editor_version', 0)}"
    st.data_editor(pd.DataFrame({"Value": values, "Papers": [counts[v] for v in values],
                                 "Definition": [definitions.get(v, "") for v in values]}),
                   key=editor_key, hide_index=True, width="stretch", num_rows="fixed", disabled=["Value", "Papers"],
                   column_config={"Value": st.column_config.TextColumn(width=220),
                                  "Papers": st.column_config.NumberColumn(width=60),
                                  "Definition": st.column_config.TextColumn(width=700)},
                   on_change=_edit_definitions, args=(editor_key, name, values))
    st.caption("Double-click a definition to edit it (used in the AI prompt and the exported taxonomy). "
               "Counts: papers not excluded in round 2.")
    left, right = st.columns([1.4, 1])
    with left:
        value = st.selectbox("Papers with value", values, index=None, key=f"tx_val_{name}", placeholder="Choose a value")
        if value:
            render_paper_rows([pid for pid, a in coded.items() if value in (a.get("dims") or {}).get(name, [])],
                              f"txval_{name}")
    with right:
        used = sorted(counts, key=str.casefold)
        with st.expander("Rename or merge a value"):
            st.selectbox("Value", used, index=None, key=f"tx_ren_old_{name}", placeholder="Choose a value")
            st.text_input("New name", key=f"tx_ren_new_{name}", placeholder="Type an existing value to merge")
            st.button("Rename / merge", key=f"tx_ren_go_{name}", on_click=_rename_value,
                      args=(name, f"tx_ren_old_{name}", f"tx_ren_new_{name}"))
        with st.expander("Move a value to another dimension"):
            st.selectbox("Value", used, index=None, key=f"tx_mv_val_{name}", placeholder="Choose a value")
            st.selectbox("To", [d for d in labels if d != name], index=None, format_func=labels.get,
                         key=f"tx_mv_dst_{name}", placeholder="Dimension")
            st.button("Move", key=f"tx_mv_go_{name}", on_click=_move_value,
                      args=(name, f"tx_mv_val_{name}", f"tx_mv_dst_{name}"))
        with st.expander("Remove a value from all papers"):
            st.selectbox("Value", used, index=None, key=f"tx_rm_val_{name}", placeholder="Choose a value")
            st.checkbox("Yes, remove it", key=f"tx_rm_ok_{name}")
            st.button("Remove", key=f"tx_rm_go_{name}", on_click=_remove_value,
                      args=(name, f"tx_rm_val_{name}", f"tx_rm_ok_{name}"))


def render_box(coded: dict[str, dict]):
    """Morphological box: every dimension with its values and paper counts."""
    for kind, title in DIMENSION_GROUPS:
        dims = [d for d in tax.dimensions if d.kind == kind]
        if not dims:
            continue
        st.markdown(f"**{title}**")
        rows = []
        for d in dims:
            c = taxonomy.counts(coded, d.name)
            rows.append({"Dimension": d.label, "Values (papers)": "  |  ".join(
                f"{v} ({c[v]})" for v in sorted(taxonomy.vocabulary(coded, d), key=lambda v: (-c[v], v.casefold()))),
                "Papers without value": sum(not (a.get("dims") or {}).get(d.name) and taxonomy.applicable(d, a, tax)
                                            for a in coded.values())})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Values (papers)": st.column_config.TextColumn(width=900)})


def render_cross(coded: dict[str, dict]):
    labels = {d.name: d.label for d in tax.dimensions}
    c1, c2 = st.columns(2)
    a = c1.selectbox("Rows", list(labels), format_func=labels.get, key="tx_cross_a")
    b = c2.selectbox("Columns", list(labels), index=min(1, len(labels) - 1), format_func=labels.get, key="tx_cross_b")
    st.caption("Number of papers with both values")
    _table(taxonomy.cross(coded, a, b))
    st.markdown("**Round 1 → round 2**: old approaches or tags against the values of a dimension")
    c1, c2 = st.columns(2)
    name = c1.selectbox("Dimension", list(labels), format_func=labels.get, key="tx_old_dim")
    attr = c2.radio("Round 1", ["approaches", "tags"], horizontal=True, key="tx_old_attr")
    row_names = {x["number"]: coding.approach_label(x) for x in approaches} if attr == "approaches" else None
    _table(taxonomy.old_vs_new(saved1, coded, attr, name, row_names))


def render_progress(coded: dict[str, dict]):
    ids = list(by_id)
    st.markdown("**Progress**")
    c = st.columns(4)
    c[0].metric("Done", f"{sum(status_of(p) == tax.done_status for p in ids)} / {len(ids)}")
    c[1].metric(nice(tax.decisions[0]), sum(decision_of(p) == tax.decisions[0] for p in ids))
    c[2].metric("Included", sum(decision_of(p) not in (tax.decisions[0], tax.exclude_decision) for p in ids))
    c[3].metric("Excluded", sum(decision_of(p) == tax.exclude_decision for p in ids))
    gaps = [p for p in ids if status_of(p) == tax.done_status and decision_of(p) != tax.exclude_decision
            and taxonomy.empty_dimensions(saved.get(p, {}), tax)]
    st.markdown(f"**Done but with empty dimensions** ({len(gaps)}), e.g. after adding a dimension")
    render_paper_rows(gaps, "txgaps")

    st.markdown("**You vs AI** (papers where both gave values for a dimension)")
    rows = []
    for d in tax.dimensions:
        both, same = taxonomy.agreement(coded, d.name)
        rows.append({"Dimension": d.label, "Papers": both, "Identical": same,
                     "Agreement": f"{same / both:.0%}" if both else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Low agreement often means the dimension or its value definitions are unclear.")

    st.markdown("**AI pre-fill for many papers** (stored as suggestions only; you still accept them per paper)")
    labels = {d.name: d.label for d in tax.dimensions}
    names = st.multiselect("Dimensions", list(labels), format_func=labels.get, key="tx_batch_dims",
                           placeholder="Choose dimensions (e.g. a newly added one)")
    todo = [p for p in ids if decision_of(p) != tax.exclude_decision
            and any(n not in (saved.get(p, {}).get("ai_dims") or {}) for n in names)]
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    limit = c1.number_input("At most", min_value=1, max_value=max(1, len(todo)), value=min(10, max(1, len(todo))),
                            key="tx_batch_n")
    if c2.button(f"✨ Suggest for {min(limit, len(todo))} of {len(todo)} paper(s) without a suggestion",
                 key="tx_batch_go", disabled=not (names and todo), width="stretch"):
        bar = st.progress(0.0)
        errors = []
        for i, p in enumerate(todo[:limit], 1):
            bar.progress(i / min(limit, len(todo)), text=f"{i}: {by_id[p].title[:60]}")
            try:
                run_dimension_ai(p, names)
            except Exception as e:
                errors.append(f"{by_id[p].title[:50]}: {e}")
        bar.empty()
        st.success(f"Done: {min(limit, len(todo)) - len(errors)} paper(s).")
        for e in errors:
            st.warning(e)


def render_hierarchy(coded: dict[str, dict]):
    """The cells in use (one row per path through the hierarchy levels) and the papers of a chosen cell."""
    if not tax.hierarchy:
        st.info("No hierarchy levels yet: give dimensions `kind: hierarchy` in config/dimensions.yaml.")
        return
    table = taxonomy.cells(coded, tax)
    without = sum(not any(taxonomy.cell(a, tax)) for a in coded.values())
    st.caption(f"{len(table)} cell(s) in use · {without} paper(s) without any level yet · "
               "levels: " + " › ".join(d.label for d in tax.hierarchy))
    if table.empty:
        return
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("\n".join(taxonomy.hierarchy_tree(coded, tax)[2:]))
    with right:
        labels = [" › ".join(str(row[d.label]) for d in tax.hierarchy) + f" ({row['Papers']})"
                  for _, row in table.iterrows()]
        i = st.selectbox("Papers in cell", range(len(table)), index=None, format_func=labels.__getitem__,
                         key="tx_cell", placeholder="Choose a cell")
        if i is not None:
            render_paper_rows(table.iloc[i]["paper_ids"], "txcell")
    st.dataframe(table.drop(columns="paper_ids"), hide_index=True, width="stretch")


def render_taxonomy_overview():
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.markdown("### 🧬 Taxonomy (round 2)")
    c2.button("← Back to paper", on_click=_set_view, args=("paper",), width="stretch", key="tx_back")
    kind = st.segmented_control("Show", ["Hierarchy", "Dimensions", "Box", "Tables", "Progress & AI", "Notes", "Export"],
                                default="Hierarchy", key="tx_kind", label_visibility="collapsed")
    coded = {pid: saved[pid] for pid in by_id if pid in saved and decision_of(pid) != tax.exclude_decision}
    if kind == "Hierarchy":
        render_hierarchy(coded)
    elif kind == "Box":
        render_box(coded)
    elif kind == "Tables":
        render_cross(coded)
    elif kind == "Progress & AI":
        render_progress(coded)
    elif kind == "Notes":
        render_notes(all_notes, "txoverview")
    elif kind == "Export":
        included = {p for p in coded if decision_of(p) != tax.decisions[0]}
        text = taxonomy.markdown(tax, coded, taxonomy.load_definitions(settings), only=included)
        st.download_button("⬇️ Taxonomy (Markdown)", text.encode("utf-8"), "taxonomy.md", "text/markdown")
        csv = taxonomy.export_table(papers, settings, review, tax).to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Round 2 (CSV)", csv, "slr_round2_export.csv", "text/csv")
        st.caption("Counted: included papers of round 2 (not undecided, not excluded).")
        st.markdown(text)
    else:
        render_dimension_overview(coded)


# ---------- main ----------

height = 900  # starting size only: the PDF height/width are dragged in the browser (script at the top)
if ss.view == "coding" and not R2:
    render_coding_overview()
elif ss.view == "taxonomy" and R2:
    render_taxonomy_overview()
elif R2 and not ss.compare and ss.get("wide_extraction"):  # old and new extraction get the full width
    pid = current_paper(1)
    render_header(1, pid)
    render_review(1, pid, chat_height=height - 330)
elif ss.compare:
    for slot, col in enumerate(st.columns(2), 1):
        with col:
            pid = current_paper(slot)
            render_header(slot, pid)
            render_pdf(slot, pid, height)
            render_review(slot, pid, chat_height=420)
else:
    pid = current_paper(1)
    render_header(1, pid)
    left, right = st.columns([6, 5])
    with left:
        render_pdf(1, pid, height)
    with right:
        render_review(1, pid, chat_height=height - 330)
