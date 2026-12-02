"""Round-2 AI suggestions: the include/exclude decision and the values per taxonomy dimension.

Suggestions only: the app shows them and the human accepts or edits. Options and existing values go into
the prompt, not the schema (Gemini rejects big schemas), and answers are mapped back to the exact names.
"""

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import create_model

from . import coding, llm
from .catalog import Paper
from .config import ReviewConfig, Settings, TaxonomyConfig
from .pdf_text import full_text, get_pages

DECISION_PROMPT = """You help with the full-text screening of a systematic literature review.
Decide whether the paper is included or excluded. Exclude only for one of the listed exclusion reasons.
Give the main reasons in order of importance, a short rationale, a short verbatim quote from the paper
supporting the decision, and its page number from the [Page N] markers."""

DIMENSIONS_PROMPT = """You classify a scientific paper along the dimensions of a taxonomy under development.
For every dimension: choose the value(s) that describe the paper's own approach (not related work), as demonstrated
in the paper (not what a framework promises). Use the definitions given for the values.
Use an existing value when it describes the paper accurately. If none does, or the nearest one would hide what
distinguishes the approach, propose a new short value that another paper could share.
Use one value for single-value dimensions. Use an empty list when the paper gives
no basis for the dimension. For values written as "family / detail", keep that form.
Give a one-sentence reason, a short verbatim quote from the paper, and its page from the [Page N] markers."""

HIERARCHY_INTRO = """These dimensions are the levels of a hierarchy, from general to specific. Decide them in order:
each level narrows the previous one and must not repeat it. Give several values whenever several apply; for the
mechanism, tag everything that creates or changes events, including noise injection, optional modes and fallbacks."""

FACETS_INTRO = """The paper's cell in the hierarchy is already decided: {cell}.
Classify the remaining dimensions for a paper in this cell."""


def _paper_text(paper: Paper, settings: Settings) -> str:
    return full_text(get_pages(paper, settings), settings.max_context_chars)


def _canon(value: str, options: list[str]) -> str:
    return coding.canonical(value, options)


def suggest_decision(paper: Paper, settings: Settings, tax: TaxonomyConfig, context: str = "",
                     model: str | None = None) -> dict:
    """{"decision", "reasons", "rationale", "evidence", "page"}; decision is one of the round-2 decisions."""
    choices = [d for d in tax.decisions if d != tax.decisions[0]] or tax.decisions  # not the "undecided" default
    schema = create_model("Decision", decision=(Optional[str], ...), reasons=(list[str], ...),
                          rationale=(Optional[str], ...), evidence=(Optional[str], ...), page=(Optional[int], ...))
    guide = (f"Decisions: {' | '.join(choices)}. Exclusion decision: {tax.exclude_decision}.\n"
             "Exclusion reasons (for reasons, use these names exactly):\n"
             + "\n".join(f"- {r}" for r in tax.exclusion_reasons))
    parts = [DECISION_PROMPT, tax.ai_instructions.strip(), guide]
    if context.strip():
        parts.append("Earlier coding of this paper by a human (verify, do not copy):\n" + context.strip())
    out = llm.chat_model(settings, model).with_structured_output(schema).invoke(
        [SystemMessage("\n\n".join(p for p in parts if p)),
         HumanMessage(f"Title: {paper.title}\n\n{_paper_text(paper, settings)}")]).model_dump()
    out["decision"] = _canon(out["decision"], choices) if out.get("decision") else None
    out["reasons"] = coding.canonical_list(out.get("reasons") or [], tax.exclusion_reasons)
    if out["decision"] != tax.exclude_decision:
        out["reasons"] = []
    return out


def _dimension_lines(dims, vocab, definitions) -> list[str]:
    lines = []
    for d in dims:
        lines.append(f"- {d.name} ({d.label}; {'several values' if d.multi else 'one value'}): {d.question}")
        existing = vocab.get(d.name, [])
        if existing:
            defs = definitions.get(d.name, {})
            lines.append("  Existing values: " + " | ".join(f"{v} ({defs[v]})" if defs.get(v) else v
                                                            for v in existing))
    return lines


def _ask_dimensions(paper, settings, tax, dims, vocab, definitions, intro, context, model) -> dict[str, dict]:
    answer = create_model("DimAnswer", values=(list[str], ...), reason=(Optional[str], ...),
                          evidence=(Optional[str], ...), page=(Optional[int], ...))
    schema = create_model("Dimensions", **{d.name: (answer, ...) for d in dims})
    parts = [DIMENSIONS_PROMPT, tax.ai_instructions.strip(), intro,
             "Dimensions:\n" + "\n".join(_dimension_lines(dims, vocab, definitions))]
    if context.strip():
        parts.append("Earlier coding and extraction of this paper by a human (verify, do not copy):\n" + context.strip())
    out = llm.chat_model(settings, model).with_structured_output(schema).invoke(
        [SystemMessage("\n\n".join(p for p in parts if p)),
         HumanMessage(f"Title: {paper.title}\n\n{_paper_text(paper, settings)}")]).model_dump()
    result = {}
    for d in dims:
        a = out.get(d.name) or {}
        existing = vocab.get(d.name, [])
        values = coding.canonical_list(a.get("values") or [], existing)
        values = values if d.multi else values[:1]
        result[d.name] = {"values": values, "new": [v for v in values if v not in existing],
                          "reason": a.get("reason"), "evidence": a.get("evidence"), "page": a.get("page")}
    return result


def suggest_dimensions(paper: Paper, settings: Settings, tax: TaxonomyConfig, vocab: dict[str, list[str]],
                       definitions: dict[str, dict[str, str]], context: str = "", names: list[str] | None = None,
                       model: str | None = None, cell: dict[str, list[str]] | None = None) -> dict[str, dict]:
    """{dimension name: {"values", "new", "reason", "evidence", "page"}}; `new` = values not in the vocabulary.

    Two steps: the hierarchy levels first (one call), then the other dimensions with that cell given and without
    the dimensions whose `not_for` matches it (left out of the result). `names` limits it to some dimensions; for a
    facet-only request, `cell` ({level name: [value]}) is the paper's saved hierarchy, used when no level is asked."""
    wanted = [d for d in tax.dimensions if names is None or d.name in names]
    levels = [d for d in wanted if d.kind == "hierarchy"]
    result = {}
    if levels:
        result |= _ask_dimensions(paper, settings, tax, levels, vocab, definitions, HIERARCHY_INTRO, context, model)
    chosen = {d.name: (result.get(d.name) or {}).get("values") or (cell or {}).get(d.name) or [] for d in tax.hierarchy}
    values = {v for vs in chosen.values() for v in vs}
    rest = [d for d in wanted if d.kind != "hierarchy" and not (set(d.not_for) & values)]
    if rest:
        path = " > ".join(f"{d.label}: {' + '.join(chosen[d.name])}" for d in tax.hierarchy if chosen.get(d.name)) \
            or "not coded yet"
        result |= _ask_dimensions(paper, settings, tax, rest, vocab, definitions, FACETS_INTRO.format(cell=path),
                                  context, model)
    return result


def context_text(old: dict, review: ReviewConfig, new: dict | None = None, tax: TaxonomyConfig | None = None,
                 approaches: list[dict] | None = None) -> str:
    """Round-1 coding (decision, approaches, tags, extraction) and optionally the round-2 extraction, for prompts."""
    from .extraction import values_text

    lines = [f"Round-1 decision: {old.get('decision')}"]
    if old.get("approaches"):
        lines.append("Round-1 approaches: " + coding.approach_names(old["approaches"], approaches or []))
    if old.get("tags"):
        lines.append("Round-1 tags: " + "; ".join(old["tags"]))
    text = values_text(old.get("fields") or {}, review)
    if text:
        lines += ["Round-1 extraction:", text]
    if new is not None and tax is not None:
        text = values_text(new.get("fields") or {}, tax)
        if text:
            lines += ["Round-2 extraction:", text]
    return "\n".join(lines)
