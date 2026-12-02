"""Load and validate config/settings.yaml and config/review.yaml."""

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

FieldType = Literal["text", "longtext", "number", "bool", "select", "multiselect"]


class FieldDef(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    label: str = ""
    type: FieldType = "text"
    options: list[str] = []
    description: str = ""
    placeholder: str = ""  # example text shown in an empty text box
    height: int | None = None  # longtext only: box height in px
    specify: str = ""  # label of an extra free-text box, saved as <name>_specify (e.g. "Other (specify)")
    open: bool = False  # select/multiselect: values not in `options` can be typed in (the list grows per paper)
    section: str = ""  # set from the `sections:` list

    @model_validator(mode="after")
    def _check(self):
        if self.type in ("select", "multiselect") and not self.options:
            raise ValueError(f"field '{self.name}' is {self.type} but has no options")
        if not self.label:
            self.label = self.name.replace("_", " ").capitalize()
        return self

    @property
    def specify_name(self) -> str:
        return f"{self.name}_specify"


class Section(BaseModel):
    title: str
    fields: list[FieldDef] = []


class ReviewConfig(BaseModel):
    statuses: list[str] = Field(min_length=1)
    done_status: str = ""
    decisions: list[str] = Field(min_length=1)
    exclude_decision: str = "exclude"
    unsure_decision: str = ""  # e.g. "maybe": also asks for a reason (from the same list)
    exclusion_reasons: list[str] = []
    ai_instructions: str = ""  # context for "Fill with AI", e.g. what the review is about
    sections: list[Section] = []  # fields grouped under a heading; added to `fields` in order
    fields: list[FieldDef] = []

    @model_validator(mode="after")
    def _check(self):
        self.fields = [*self.fields, *(f.model_copy(update={"section": s.title}) for s in self.sections for f in s.fields)]
        self.sections = []
        if not self.done_status:
            self.done_status = self.statuses[-1]
        if self.done_status not in self.statuses:
            raise ValueError(f"done_status '{self.done_status}' is not in statuses")
        names = [f.name for f in self.fields] + [f.specify_name for f in self.fields if f.specify]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate field names: {sorted(duplicates)}")
        return self

    @property
    def reason_decisions(self) -> list[str]:
        """Decisions that ask for a reason from exclusion_reasons."""
        return [d for d in (self.exclude_decision, self.unsure_decision) if d]


class DimensionDef(BaseModel):
    """A taxonomy dimension (round 2). Its values are not configured: they grow as tags while coding."""

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")  # key in annotations and export; never change it
    label: str = ""
    question: str = ""  # shown as help, and the instruction for the AI
    # hierarchy = a level of the taxonomy tree (one value; the levels together give the paper's cell, in file order);
    # taxonomy = facet or profile dimension; flexible = free column (tools, formalisms)
    kind: Literal["hierarchy", "taxonomy", "flexible"] = "taxonomy"
    multi: bool = False  # several values per paper
    seed: list[str] = []  # starting values, offered before any paper uses them
    not_for: list[str] = []  # not applicable to papers having one of these values in a hierarchy dimension

    @property
    def classifies(self) -> bool:
        """Part of the taxonomy (hierarchy level or facet), not a free column."""
        return self.kind != "flexible"

    @model_validator(mode="after")
    def _check(self):
        if not self.label:
            self.label = self.name.replace("_", " ").capitalize()
        return self


class TaxonomyConfig(ReviewConfig):
    """Round 2: config/taxonomy.yaml (statuses, decisions, new extraction fields) + config/dimensions.yaml."""

    dimensions: list[DimensionDef] = []

    @model_validator(mode="after")
    def _check_dims(self):
        names = [d.name for d in self.dimensions]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate dimension names: {sorted(duplicates)}")
        return self

    def dimension(self, name: str) -> DimensionDef | None:
        return next((d for d in self.dimensions if d.name == name), None)

    @property
    def hierarchy(self) -> list[DimensionDef]:
        """The levels of the taxonomy tree, general to specific (file order)."""
        return [d for d in self.dimensions if d.kind == "hierarchy"]


class ModelSpec(BaseModel):
    """One entry of chat_models / embedding_models: a LangChain provider + model name + extra kwargs."""

    provider: str  # e.g. google_genai, openai, anthropic, ollama, mistralai (see LangChain init_chat_model)
    model: str
    params: dict = {}  # passed to the model class, e.g. temperature, base_url


# Screening-CSV columns: for each piece of information, the column names that may hold it.
# The first name that exists in a CSV is used (ignoring case, spaces and underscores).
DEFAULT_CSV_COLUMNS = {
    "item_id": ["item_id"],
    "pdf_filename": ["pdf_filename"],
    "title": ["title", "Document Title", "Item Title"],
    "abstract": ["abstract"],
    "authors": ["author", "authors"],
    "year": ["year", "Publication Year"],
    "venue": ["journal", "booktitle", "Publication Title", "Source"],
    "doi": ["doi", "Item DOI"],
    "note": ["note"],
    "final_decision": ["final_decision"],
}


class Settings(BaseModel):
    papers_dir: Path = Path("papers")
    data_dir: Path = Path("data")
    chat_model: str  # key in chat_models (default, can be switched in the UI)
    embedding_model: str  # key in embedding_models
    chat_models: dict[str, ModelSpec] = Field(min_length=1)
    embedding_models: dict[str, ModelSpec] = Field(min_length=1)
    chunk_size: int = 1500
    chunk_overlap: int = 200
    similar_top_k: int = 10
    paper_level_words: int = 300  # "similar to this paper" compares the title + this many words after "Abstract"
    max_context_chars: int = 400_000
    csv_columns: dict[str, list[str]] = {}  # merged over DEFAULT_CSV_COLUMNS
    annotations_subdir: str = "annotations"  # round 2 uses a copy of the settings (see round2())
    review_round: Literal[1, 2] = 1  # 2 = taxonomy re-coding in data/new_annotations/ (round 1 shown read only)

    @model_validator(mode="after")
    def _check(self):
        if self.chat_model not in self.chat_models:
            raise ValueError(f"chat_model '{self.chat_model}' is not in chat_models: {sorted(self.chat_models)}")
        if self.embedding_model not in self.embedding_models:
            raise ValueError(
                f"embedding_model '{self.embedding_model}' is not in embedding_models: {sorted(self.embedding_models)}"
            )
        self.csv_columns = DEFAULT_CSV_COLUMNS | self.csv_columns
        if not self.papers_dir.is_absolute():
            self.papers_dir = (ROOT / self.papers_dir).resolve()
        if not self.data_dir.is_absolute():
            self.data_dir = (ROOT / self.data_dir).resolve()
        return self

    @property
    def text_dir(self) -> Path:
        return self.data_dir / "text"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def annotations_dir(self) -> Path:
        return self.data_dir / self.annotations_subdir

    def round2(self) -> "Settings":
        """The same settings with annotations in data/new_annotations/, so round 2 never writes round-1 files."""
        return self.model_copy(update={"annotations_subdir": "new_annotations"})


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(path: Path | None = None) -> Settings:
    """Load settings; SLR_SETTINGS env var can point to another file (used by tests)."""
    load_dotenv(ROOT / ".env")
    path = path or Path(os.environ.get("SLR_SETTINGS", CONFIG_DIR / "settings.yaml"))
    return Settings(**_read_yaml(path))


def load_review(path: Path | None = None) -> ReviewConfig:
    path = path or Path(os.environ.get("SLR_REVIEW", CONFIG_DIR / "review.yaml"))
    return ReviewConfig(**_read_yaml(path))


def taxonomy_paths() -> tuple[Path, Path]:
    """config/taxonomy.yaml (edited by hand) and config/dimensions.yaml (also written by the app)."""
    return (Path(os.environ.get("SLR_TAXONOMY", CONFIG_DIR / "taxonomy.yaml")),
            Path(os.environ.get("SLR_DIMENSIONS", CONFIG_DIR / "dimensions.yaml")))


def load_taxonomy(review: ReviewConfig) -> TaxonomyConfig:
    """Round-2 config. Missing files or keys fall back to defaults; exclusion reasons default to review.yaml's."""
    tax_path, dim_path = taxonomy_paths()
    data = _read_yaml(tax_path) if tax_path.exists() else {}
    data.setdefault("statuses", ["todo", "done"])
    data.setdefault("decisions", ["undecided", "include", "exclude"])
    data.setdefault("exclusion_reasons", review.exclusion_reasons)
    dims = (_read_yaml(dim_path).get("dimensions") if dim_path.exists() else None) or []
    return TaxonomyConfig(**data, dimensions=dims)
