"""Streamlit dashboard for NeuroRoute.

Four tabs:

* **Run a query** - choose a knowledge base (the sample documents, your own
  uploaded files, or both), type a question, see the answer with its status,
  reliability score and sources, and the five-stage execution path drawn
  from the run's own trace: which models, retrieval, calculator, verifier and
  escalations were used or skipped, with per-stage latency and cost.
* **Competitive benchmark** - the live V2 benchmark (four configurations, 40
  questions) and the V1 run it improves on, read from results/v2. Rubric
  marks and manual audit findings are shown apart, with the limitations.
  Any recorded run can be replayed through the execution view.
* **Self-optimization** - whether feedback changed the last route, the
  optimization history, and the saved simulation (labelled as simulated).
* **Models and routes** - the model tiers, route templates and thresholds.

The dashboard runs the router in this process, so it works on its own:

    python run.py dashboard

The FastAPI server (python run.py api) is a separate way to reach the same
pipeline and is not needed here.
"""

from __future__ import annotations

import base64
import html
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Streamlit runs this file as a script and puts this folder first on the import
# path, where this file (app.py) would be found instead of the ``app`` package.
# So the project root must come first, even if it is already on the path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not sys.path or sys.path[0] != str(PROJECT_ROOT):
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt  # noqa: E402
import streamlit as st  # noqa: E402

from app.components.documents import DocumentError, UploadedDocument, safe_name  # noqa: E402
from app.components.grounding import GroundingStatus, describe_grounding  # noqa: E402
from app.components.usage import UsageGuard, UsageRefused, install_meter  # noqa: E402
from app.config import TIER_ORDER, ModelTier, get_settings  # noqa: E402
from app.models.routes import ROUTE_TEMPLATES  # noqa: E402
from app.models.schemas import (  # noqa: E402
    AnswerStatus,
    FinalResponse,
    KnowledgeBase,
    KnowledgeScope,
    NodeStatus,
    NodeType,
    QueryRequest,
    TerminationReason,
)
from app.tracking.benchmark import (  # noqa: E402
    BENCHMARK_QUERIES,
    BenchmarkReport,
    BenchmarkRunner,
    format_accuracy,
    load_report,
    save_report,
)
from app.tracking import artifacts  # noqa: E402
from app.tracking.execution_view import ExecutionView, build_view, stage_latency_rows  # noqa: E402
from app.tracking.metrics import MetricsTracker  # noqa: E402

settings = get_settings()

NEUROROUTE = "NeuroRoute"
FIXED = "Fixed pipeline"

st.set_page_config(page_title="NeuroRoute", page_icon=":material/hub:", layout="wide")


# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #


def is_dark_theme() -> bool:
    """True when the app is shown in dark mode (also the fallback)."""
    try:
        return st.context.theme.type != "light"
    except Exception:  # older Streamlit, or no browser context yet
        return True


DARK = is_dark_theme()

#: Interface, chart and status colours: a light, minimalist palette. White
#: page, soft grey surfaces, near-black type and primary actions. Colour is
#: kept for status only: green = positive or successful, amber = warning,
#: red = failure. NeuroRoute's series is near-black and every other
#: configuration a light grey, and every bar is named on its axis, so colour
#: never carries identity alone.
COLORS: Dict[str, str] = {
    "neuroroute": "#171717",
    "accent": "#171717",
    "fixed": "#a3a3a3",
    "text": "#171717",
    "muted": "#737373",
    "border": "#e5e5e5",
    "surface": "#f7f7f8",
    "surface2": "#ffffff",
    "good": "#16a34a",
    "warning": "#d97706",
    "serious": "#dc2626",
    "other": "#d4d4d4",
    # Diverging pair for "lower / higher than the baseline" (lower is better
    # for cost, latency and tokens). Values are always written on the bars.
    "lower": "#16a34a",
    "higher": "#dc2626",
}

st.html(
    f"""
<style>
:root {{
  --nr-text: {COLORS["text"]}; --nr-muted: {COLORS["muted"]};
  --nr-border: {COLORS["border"]}; --nr-surface: {COLORS["surface"]}; --nr-surface2: {COLORS["surface2"]};
  --nr-accent: {COLORS["neuroroute"]}; --nr-accent-strong: {COLORS["accent"]};
  --nr-good: {COLORS["good"]}; --nr-warning: {COLORS["warning"]}; --nr-serious: {COLORS["serious"]};
}}
/* ---- Streamlit chrome ------------------------------------------------- */
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"], footer {{ display: none !important; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1240px; }}
[data-testid="stHeading"] h3 {{ font-size: 1.12rem; font-weight: 650; letter-spacing: -0.01em; padding-top: 1.1rem; }}
[data-testid="stCaptionContainer"] {{ opacity: 1 !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: var(--nr-muted) !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid var(--nr-border); }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 18px; height: auto; background: transparent; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 0.93rem; font-weight: 560; color: var(--nr-muted); }}
.stTabs [aria-selected="true"] p {{ color: var(--nr-text); }}
.stTabs [data-baseweb="tab-highlight"] {{ background: #171717; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stExpander"] details {{ border: 1px solid var(--nr-border); border-radius: 12px; background: #ffffff; }}
[data-testid="stExpander"] summary p {{ font-weight: 560; font-size: 0.92rem; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
.stButton button, .stFormSubmitButton button, .stDownloadButton button {{ border-radius: 10px; font-weight: 560; box-shadow: none; }}
[data-testid="stVegaLiteChart"] {{ border: 1px solid var(--nr-border); border-radius: 14px; padding: 14px 16px 8px; background: #ffffff; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
/* ---- Header ------------------------------------------------------------ */
.nr-header {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  padding: 6px 2px 18px; border-bottom: 1px solid var(--nr-border); margin-bottom: 4px; }}
.nr-brand {{ display: flex; align-items: center; gap: 14px; }}
.nr-mark {{ width: 40px; height: 40px; border-radius: 10px; display: grid; place-items: center; flex: none;
  background: #171717; }}
.nr-word {{ font-size: 1.35rem; font-weight: 680; letter-spacing: -0.035em; color: var(--nr-text); line-height: 1.15; margin: 0; }}
.nr-word span {{ color: var(--nr-muted); font-weight: 520; }}
.nr-sub {{ font-size: 0.84rem; color: var(--nr-muted); margin: 1px 0 0; }}
.nr-status {{ display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }}
.nr-status .m {{ font-size: 0.75rem; color: var(--nr-muted); font-variant-numeric: tabular-nums; text-align: right; }}
.nr-pill {{ display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px;
  font-size: 0.8rem; font-weight: 620; border: 1px solid var(--nr-border); color: var(--nr-muted); }}
.nr-pill i {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; display: inline-block; }}
.nr-pill.good {{ color: #15803d; border-color: #bbf7d0; background: #f0fdf4; }}
.nr-pill.warning {{ color: #b45309; border-color: #fde68a; background: #fffbeb; }}
.nr-pill.off {{ color: var(--nr-muted); background: var(--nr-surface); }}
@media (max-width: 700px) {{ .nr-status {{ align-items: flex-start; }} .nr-status .m {{ text-align: left; }} }}
/* ---- KPI and stat tiles ---------------------------------------------- */
.nr-kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 6px; }}
@media (max-width: 860px) {{ .nr-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.nr-kpi {{ border: 1px solid var(--nr-border); border-radius: 14px; padding: 16px 20px; background: #ffffff; }}
.nr-kpi .l {{ font-size: 0.78rem; color: var(--nr-muted); }}
.nr-kpi .v {{ font-size: 1.85rem; font-weight: 650; letter-spacing: -0.025em; color: var(--nr-text); line-height: 1.25; font-variant-numeric: tabular-nums; }}
.nr-kpi .v small {{ font-size: 0.95rem; font-weight: 560; color: var(--nr-muted); margin-left: 4px; letter-spacing: 0; }}
.nr-kpi .s {{ font-size: 0.74rem; color: var(--nr-muted); margin-top: 2px; }}
.nr-kpi.lead .v {{ color: var(--nr-good); }}
.nr-source {{ font-size: 0.74rem; color: var(--nr-muted); margin: 0 0 6px; }}
.nr-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 8px 0 4px; }}
.nr-tile {{ border: 1px solid var(--nr-border); border-radius: 12px; padding: 13px 16px; background: #ffffff; min-width: 0; }}
.nr-tile .l {{ font-size: 0.68rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-tile .v {{ font-size: 1.3rem; font-weight: 620; line-height: 1.3; margin-top: 3px; color: var(--nr-text);
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}
.nr-tile .s {{ font-size: 0.76rem; color: var(--nr-muted); margin-top: 2px; overflow-wrap: anywhere; }}
/* ---- Playground card --------------------------------------------------- */
.st-key-playground {{ border: 1px solid var(--nr-border); border-radius: 16px; background: #ffffff;
  padding: 20px 22px 18px; gap: 0.6rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
.st-key-playground textarea {{ font-size: 1rem; line-height: 1.5; }}
.st-key-playground [data-testid="stForm"] {{ padding: 0; border: none; }}
.nr-card-title {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin: 0; }}
.nr-card-title b {{ font-size: 1.05rem; font-weight: 650; color: var(--nr-text); letter-spacing: -0.01em; }}
.nr-card-title span {{ font-size: 0.78rem; color: var(--nr-muted); font-variant-numeric: tabular-nums; }}
.st-key-samples {{ gap: 8px; }}
.st-key-samples .stButton button {{ background: #ffffff; border: 1px solid var(--nr-border); border-radius: 999px;
  padding: 4px 12px; min-height: 2rem; }}
.st-key-samples .stButton button p {{ font-size: 0.83rem; color: var(--nr-text); }}
.st-key-samples .stButton button:hover {{ border-color: #a3a3a3; background: var(--nr-surface); }}
.nr-label {{ font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--nr-muted); margin: 4px 0 0; }}
/* ---- Execution pipeline ------------------------------------------------ */
.nr-pipe {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr) 26px) minmax(0, 1fr); align-items: stretch;
  border: 1px solid var(--nr-border); border-radius: 16px; background: var(--nr-surface); padding: 22px 18px 18px; margin: 6px 0 4px; }}
.nr-node {{ position: relative; border: 1px solid var(--nr-border); border-radius: 12px; padding: 18px 13px 13px;
  background: #ffffff; min-width: 0; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
.nr-node .dot {{ position: absolute; top: -6px; left: 50%; transform: translateX(-50%); width: 11px; height: 11px;
  border-radius: 50%; background: var(--st); box-shadow: 0 0 0 3px {COLORS["surface"]}; }}
.nr-node .n {{ font-size: 0.66rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-node .h {{ font-size: 0.95rem; font-weight: 650; color: var(--nr-text); margin-top: 3px; overflow-wrap: anywhere; line-height: 1.3; }}
.nr-node .d {{ font-size: 0.76rem; color: var(--nr-muted); margin-top: 3px; overflow-wrap: anywhere; }}
.nr-node .m {{ font-size: 0.76rem; color: var(--nr-text); margin-top: 8px; font-variant-numeric: tabular-nums; }}
.nr-node .st {{ display: inline-block; margin-top: 9px; font-size: 0.68rem; font-weight: 600;
  color: var(--st); background: var(--nr-surface); border: 1px solid var(--nr-border); border-radius: 999px; padding: 1px 9px; }}
.nr-node {{ --st: var(--nr-accent); }}
.nr-node.good {{ --st: var(--nr-good); }}
.nr-node.warning {{ --st: var(--nr-warning); }}
.nr-node.serious {{ --st: var(--nr-serious); }}
.nr-node.final {{ border-color: var(--st); box-shadow: 0 0 0 1px var(--st); }}
.nr-link {{ align-self: center; height: 1px; background: #a3a3a3; margin: 0 2px; }}
.nr-link.warning {{ background: var(--nr-warning); height: 2px; }}
.nr-node.idle {{ --st: #a3a3a3; box-shadow: none; }}
.nr-link.idle {{ background: var(--nr-border); }}
.nr-query {{ font-size: 0.95rem; color: var(--nr-text); margin: 22px 0 8px; overflow-wrap: anywhere; }}
.nr-query span {{ display: block; font-size: 0.7rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--nr-muted); margin-bottom: 2px; }}
@media (max-width: 900px) {{
  .nr-pipe {{ grid-template-columns: minmax(0, 1fr); padding: 16px 14px; }}
  .nr-link {{ width: 1px; height: 18px; justify-self: center; margin: 0; }}
}}
.nr-legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.74rem; color: var(--nr-muted); margin: 6px 2px 0; }}
.nr-legend i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }}
/* Escalation timeline: one lane per attempt */
.nr-timeline {{ border-left: 2px solid var(--nr-border); margin: 6px 0 0 8px; padding-left: 18px; }}
.nr-lane {{ position: relative; padding-bottom: 12px; }}
.nr-lane::before {{ content: ""; position: absolute; left: -25px; top: 3px; width: 12px; height: 12px; border-radius: 50%;
  background: var(--lane); box-shadow: 0 0 0 3px var(--nr-surface2); }}
.nr-lane {{ --lane: var(--nr-accent); }}
.nr-lane.good {{ --lane: var(--nr-good); }}
.nr-lane.warning {{ --lane: var(--nr-warning); }}
.nr-lane.serious {{ --lane: var(--nr-serious); }}
.nr-attempt {{ font-size: 0.74rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--nr-muted); margin: 0 0 6px; }}
.nr-attempt b {{ color: var(--nr-text); font-weight: 650; }}
.nr-flow {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 6px; }}
.nr-chip {{ border: 1px solid var(--nr-border); border-radius: 10px; padding: 7px 11px; background: #ffffff; min-width: 104px; max-width: 240px; }}
.nr-chip .k {{ font-size: 0.62rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-chip .t {{ font-size: 0.86rem; font-weight: 600; color: var(--nr-text); overflow-wrap: anywhere; }}
.nr-chip .d {{ font-size: 0.73rem; color: var(--nr-muted); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}
.nr-chip.good {{ border-color: var(--nr-good); }}
.nr-chip.warning {{ border-color: var(--nr-warning); }}
.nr-chip.serious {{ border-color: var(--nr-serious); }}
.nr-chip.good .k {{ color: var(--nr-good); }}
.nr-chip.warning .k {{ color: var(--nr-warning); }}
.nr-chip.serious .k {{ color: var(--nr-serious); }}
.nr-chip.skip {{ border-style: dashed; opacity: 0.6; }}
.nr-arrow {{ align-self: center; color: var(--nr-muted); font-size: 0.9rem; }}
/* Components */
.nr-comps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }}
.nr-comp {{ border: 1px solid var(--nr-border); border-radius: 10px; padding: 9px 12px; background: var(--nr-surface); min-width: 0; }}
.nr-comp.used {{ background: #ffffff; border-color: #171717; }}
.nr-comp.failed {{ border-color: var(--nr-serious); }}
.nr-comp.skipped, .nr-comp.off {{ opacity: 0.6; border-style: dashed; }}
.nr-comp .t {{ font-size: 0.86rem; font-weight: 600; color: var(--nr-text); }}
.nr-comp .s {{ font-size: 0.66rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-comp.used .s {{ color: var(--nr-good); }}
.nr-comp.failed .s {{ color: var(--nr-serious); }}
.nr-comp .d {{ font-size: 0.75rem; color: var(--nr-muted); overflow-wrap: anywhere; }}
/* ---- Misc -------------------------------------------------------------- */
.nr-section {{ font-size: 0.72rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--nr-muted); margin: 18px 0 6px; }}
.nr-why {{ color: var(--nr-muted); font-size: 0.86rem; margin: 6px 0 0; padding-left: 18px; }}
.nr-why li {{ margin-bottom: 4px; }}
.nr-why b {{ color: var(--nr-text); font-weight: 600; }}
.nr-doc {{ display: flex; flex-direction: column; gap: 1px; }}
.nr-doc .n {{ font-size: 0.9rem; font-weight: 600; color: var(--nr-text); overflow-wrap: anywhere; }}
.nr-doc .m {{ font-size: 0.76rem; color: var(--nr-muted); font-variant-numeric: tabular-nums; }}
.nr-badge {{ display: inline-flex; align-items: center; gap: 7px; border-radius: 999px; padding: 3px 11px; font-size: 0.72rem;
  font-weight: 650; letter-spacing: 0.04em; border: 1px solid var(--nr-border); color: var(--nr-muted); background: var(--nr-surface2); }}
.nr-badge.good {{ border-color: #bbf7d0; color: #15803d; background: #f0fdf4; }}
.nr-badge.warning {{ border-color: var(--nr-warning); color: var(--nr-warning); }}
.nr-badge.serious {{ border-color: var(--nr-serious); color: var(--nr-serious); }}
.nr-sim {{ border: 1px dashed var(--nr-warning); border-radius: 12px; padding: 10px 14px; margin: 6px 0 10px;
  color: var(--nr-text); font-size: 0.88rem; background: #fffbeb; }}
.nr-sim b {{ color: #b45309; letter-spacing: 0.06em; }}
.nr-how {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; color: var(--nr-muted); font-size: 0.8rem; margin: 2px 0 8px; }}
.nr-how span.s {{ border: 1px solid var(--nr-border); border-radius: 999px; padding: 3px 11px; color: var(--nr-text); background: #ffffff; }}
</style>
"""
)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def esc(value: Any) -> str:
    """Escape text before it goes into HTML (answers and queries are untrusted)."""
    return html.escape(str(value))


def fmt_cost(value: float) -> str:
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"


def fmt_per_thousand(value: float) -> str:
    """The same cost for 1,000 queries, which is easier to read."""
    return f"${value * 1000:,.2f} per 1,000 queries"


def fmt_latency(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def fmt_change(saved_pct: Optional[float], less: str, more: str) -> str:
    """Describe a saving in words, e.g. ``"80% less"`` or ``"25% more"``."""
    if saved_pct is None:
        return "not compared"
    if abs(saved_pct) < 0.5:
        return "about the same"
    if saved_pct <= -100:  # at least double: a ratio reads better than a percentage
        return f"{1 - saved_pct / 100:.1f}× {more}"
    return f"{abs(saved_pct):.0f}% {less if saved_pct > 0 else more}"


def plural(count: int, singular: str, many: str) -> str:
    return f"{count} {singular if count == 1 else many}"


def as_markdown(text: Optional[str]) -> str:
    """Prepare model output for ``st.markdown``.

    Streamlit reads ``$...$`` as a maths formula, which garbles any answer
    that mentions two prices, so dollar signs are escaped.
    """
    return (text or "_No answer._").replace("$", "\\$")


def title_case(value: str) -> str:
    return value.replace("_", " ").capitalize()


def tiles(items: Sequence[Tuple[str, str, str]]) -> None:
    """Show a row of stat tiles: (label, value, note)."""
    cells = "".join(
        f'<div class="nr-tile"><div class="l">{esc(label)}</div>'
        f'<div class="v">{esc(value)}</div><div class="s">{esc(note)}</div></div>'
        for label, value, note in items
    )
    st.html(f'<div class="nr-tiles">{cells}</div>')


# --------------------------------------------------------------------------- #
# Shared resources
# --------------------------------------------------------------------------- #


@st.cache_resource
def get_guard() -> UsageGuard:
    """One usage guard for the whole server: limits per session and per day."""
    return UsageGuard(settings)


@st.cache_resource(show_spinner="Loading the router and the document index...")
def get_router() -> Any:
    """Create the router once. It keeps the Groq client and vector store loaded.

    Every model call it makes is counted by the usage guard (see
    app/components/usage.py), whoever asked the question.
    """
    from app.core.pipeline import NeuroRouter  # slow import, so done late

    router = NeuroRouter()
    install_meter(router, get_guard())
    return router


def get_tracker() -> MetricsTracker:
    """One metrics tracker per browser session."""
    if "tracker" not in st.session_state:
        st.session_state["tracker"] = MetricsTracker()
    return st.session_state["tracker"]


def knowledge_base_size() -> Optional[int]:
    """Number of indexed passages, or None if the index cannot be read."""
    try:
        return int(get_router().retriever.count())
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Knowledge base and uploaded documents
# --------------------------------------------------------------------------- #

_KB_LABELS: Dict[KnowledgeBase, str] = {
    KnowledgeBase.DEFAULT: "Acme Cloud sample documents",
    KnowledgeBase.CUSTOM: "My uploaded documents",
    KnowledgeBase.COMBINED: "Both",
}
_KIND_LABELS = {"pdf": "PDF", "text": "Text", "markdown": "Markdown"}


def get_session_id() -> str:
    """A random ID for this browser session. Uploaded documents are stored under it.

    Each browser session gets its own, so one visitor's documents are never
    read for another visitor's questions.
    """
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = secrets.token_urlsafe(24)
    return st.session_state["session_id"]


def get_uploads() -> Any:
    """The store of uploaded documents (shares the router's vector database)."""
    return get_router().retriever.uploads


def uploaded_documents() -> List[UploadedDocument]:
    """This session's documents; an empty list if the store cannot be read."""
    try:
        return get_uploads().list(get_session_id())
    except Exception:
        return []


def fmt_size(size_bytes: int) -> str:
    if size_bytes >= 1_048_576:
        return f"{size_bytes / 1_048_576:.1f} MB"
    return f"{max(1, round(size_bytes / 1024))} KB"


def index_files(files: Sequence[Any]) -> None:
    """Index newly chosen files, then clear the uploader so they are not read twice."""
    uploads = get_uploads()
    messages: List[Tuple[str, str]] = []
    bar = st.progress(0.0, text="Reading files...")
    for position, file in enumerate(files):
        name = safe_name(file.name)

        def on_progress(done: int, total: int, position: int = position, name: str = name) -> None:
            share = (position + done / max(total, 1)) / len(files)
            bar.progress(min(share, 1.0), text=f"Indexing {name}: {done} of {total} passages")

        try:
            result = uploads.add(get_session_id(), file.name, file.getvalue(), on_progress)
        except DocumentError as error:
            messages.append(("error", f"{name} was not added. {error.message}"))
            continue
        except Exception as error:  # the index failed; say so and keep going
            messages.append(("error", f"{name} was not added. Indexing failed: {error}"[:300]))
            continue
        document = result.document
        if result.status == "duplicate":
            messages.append(
                ("info", f"{name} is already indexed as {document.name}; it was not added again.")
            )
        else:
            messages.append(
                ("success", f"{document.name} indexed: {plural(document.chunks, 'passage', 'passages')}.")
            )
            messages.extend(("warning", f"{document.name}: {note}") for note in document.notes)
    bar.empty()
    st.session_state["upload_messages"] = messages
    st.session_state["uploader_round"] = st.session_state.get("uploader_round", 0) + 1


def remove_document(doc_id: str, name: str) -> None:
    removed = get_uploads().remove(get_session_id(), doc_id)
    st.session_state["upload_messages"] = [
        ("info", f"{name} removed.") if removed else ("warning", f"{name} was already gone.")
    ]


def reset_documents() -> None:
    count = get_uploads().reset(get_session_id())
    st.session_state["upload_messages"] = [
        ("info", f"{plural(count, 'document', 'documents')} removed. Your knowledge base is empty.")
    ]


def render_knowledge_panel() -> KnowledgeBase:
    """Choose the knowledge base and manage this session's uploaded documents."""
    limits = settings.uploads
    with st.container(key="kb"):
        choice = st.radio(
            "Knowledge base",
            list(_KB_LABELS),
            format_func=_KB_LABELS.get,
            horizontal=True,
            key="knowledge_base",
            help=(
                "Which documents the router may read. It still decides for each question "
                "whether reading them helps; a general question is answered without them."
            ),
        )
        documents = uploaded_documents()
        passages = sum(document.chunks for document in documents)
        title = (
            f"Your documents · {len(documents)} of {limits.max_documents} · "
            f"{plural(passages, 'passage', 'passages')} indexed"
        )
        # Open when uploads are selected, and after an upload or removal, so
        # that what happened to each file is in view.
        has_news = bool(st.session_state.get("upload_messages"))
        with st.expander(
            title, expanded=has_news or choice is not KnowledgeBase.DEFAULT, icon=":material/attach_file:"
        ):
            files = st.file_uploader(
                "Add PDF, TXT or Markdown files",
                type=[extension.lstrip(".") for extension in limits.extensions],
                accept_multiple_files=True,
                key=f"uploader-{st.session_state.get('uploader_round', 0)}",
                help=(
                    f"Up to {limits.max_file_mb:g} MB per file and {limits.max_documents} "
                    "documents. Files are visible only in this browser session and are "
                    "deleted when it has been idle for a day. Scanned PDFs (images) cannot be read."
                ),
            )
            if files:
                index_files(files)
                st.rerun()
            for level, message in st.session_state.get("upload_messages", []):
                getattr(st, level)(message)

            if not documents:
                st.caption("No documents yet. Text in your files is used only to answer your questions.")
            for document in documents:
                left, right = st.columns([5, 1], vertical_alignment="center")
                details = [_KIND_LABELS.get(document.kind, document.kind)]
                if document.pages:
                    details.append(plural(document.pages, "page", "pages"))
                details.append(plural(document.chunks, "passage", "passages"))
                details.append(fmt_size(document.size_bytes))
                left.html(
                    f'<div class="nr-doc"><span class="n">{esc(document.name)}</span>'
                    f'<span class="m">✓ Indexed · {esc(" · ".join(details))}</span></div>'
                )
                for note in document.notes:
                    left.caption(f"⚠ {note}")
                right.button(
                    "Remove",
                    key=f"remove-{document.doc_id}",
                    on_click=remove_document,
                    args=(document.doc_id, document.name),
                    width="stretch",
                )
            if documents:
                st.button("Remove all documents", on_click=reset_documents, key="reset-documents")
        if choice is not KnowledgeBase.DEFAULT and not documents:
            st.caption(
                "⚠ No uploaded documents yet"
                + (
                    ": questions will be answered without documents."
                    if choice is KnowledgeBase.CUSTOM
                    else ", so only the sample documents are read."
                )
            )
    return choice


def render_sources(response: FinalResponse, scope_name: Optional[str] = None) -> None:
    """Say what the answer rests on: documents, pages, passages, and what is unsupported."""
    scope_name = scope_name or st.session_state.get("response_scope", "the knowledge base")
    grounding = describe_grounding(response, scope_name)
    if grounding.status is GroundingStatus.NO_ANSWER:
        return
    st.subheader("Sources")
    if grounding.status is GroundingStatus.GROUNDED:
        support = f" Support score {grounding.support:.2f}." if grounding.support is not None else ""
        st.markdown(f"✓ {grounding.summary}{support}")
    elif grounding.status is GroundingStatus.GENERAL_KNOWLEDGE:
        st.info(f"ⓘ {grounding.summary}")
    else:
        st.warning(f"⚠ {grounding.summary}")

    for source in grounding.sources:
        kind = "uploaded" if source.knowledge_base is KnowledgeBase.CUSTOM else "sample document"
        with st.expander(f"{source.citation} · {kind} · relevance {source.best_relevance:.2f}"):
            for passage in source.passages:
                where = f"Page {passage.page} · " if passage.page else ""
                st.caption(f"{where}relevance {passage.score:.2f}")
                st.text(passage.content[:900])

    if grounding.unsupported_parts:
        st.markdown("**The answer says this is not in the documents:**")
        for part in grounding.unsupported_parts:
            st.text(f"• {part}")
    if grounding.unsupported_numbers and grounding.sources:
        st.caption(
            "Figures in the answer that appear in no passage it was given (calculated, or "
            "not from the documents): " + ", ".join(grounding.unsupported_numbers[:12])
        )


# --------------------------------------------------------------------------- #
# Path view
# --------------------------------------------------------------------------- #

def chip(kind: str, title: str, detail: str = "", status: str = "") -> str:
    return (
        f'<div class="nr-chip {status}"><div class="k">{esc(kind)}</div>'
        f'<div class="t">{esc(title)}</div><div class="d">{esc(detail)}</div></div>'
    )


#: Colour key for the pipeline; every state is also written on its node.
PIPELINE_LEGEND = (
    '<div class="nr-legend">'
    f'<span><i style="background:{COLORS["neuroroute"]}"></i>Executed</span>'
    f'<span><i style="background:{COLORS["good"]}"></i>Passed or accepted</span>'
    f'<span><i style="background:{COLORS["warning"]}"></i>Escalated or not accepted</span>'
    f'<span><i style="background:{COLORS["serious"]}"></i>Failed or stopped</span>'
    '<span><i style="border:1px dashed currentColor"></i>Skipped (dashed)</span>'
    "</div>"
)


def pipeline_html(nodes: Sequence[Dict[str, Any]]) -> str:
    """Five connected stage nodes. Each holds label, headline, detail, measure, status, tag, final."""
    parts = []
    for index, node in enumerate(nodes):
        if index:
            previous = nodes[index - 1]["status"]
            parts.append(f'<div class="nr-link {previous if previous in ("warning", "idle") else ""}"></div>')
        classes = " ".join(c for c in ("nr-node", node["status"], "final" if node.get("final") else "") if c)
        measure = f'<div class="m">{esc(node["measure"])}</div>' if node.get("measure") else ""
        parts.append(
            f'<div class="{classes}"><span class="dot"></span><div class="n">{esc(node["label"])}</div>'
            f'<div class="h">{esc(node["headline"])}</div><div class="d">{esc(node["detail"])}</div>'
            f'{measure}<span class="st">{esc(node["tag"])}</span></div>'
        )
    return f'<div class="nr-pipe">{"".join(parts)}</div>'


#: The flow before any question has run: what each stage will do.
IDLE_PIPELINE = [
    {"label": "Estimate", "headline": "Complexity and risk", "detail": "rules first, a small model only on a tie", "tag": "Waiting"},
    {"label": "Plan", "headline": "Route graph", "detail": "model tier, retrieval, calculator, verifier", "tag": "Waiting"},
    {"label": "Execute", "headline": "Run the graph", "detail": "only the steps the plan chose", "tag": "Waiting"},
    {"label": "Check", "headline": "Confidence bar", "detail": "heuristic score, verifier when required", "tag": "Waiting"},
    {"label": "Decide", "headline": "Accept or escalate", "detail": "bounded retries, fallback or stop", "tag": "Waiting"},
]


def fmt_stage_ms(ms: float) -> str:
    return "<1 ms" if ms < 1 else fmt_latency(ms)


_COMPONENT_STATES = {"used": "Used", "skipped": "Skipped", "failed": "Failed", "off": "Off"}


def render_path(response: FinalResponse) -> None:
    """The five-stage pipeline, the attempts, the components and the reasons, from the trace."""
    view: ExecutionView = build_view(response)

    # The five stages as one connected flow, each with what it decided and measured.
    failed = response.termination_reason is TerminationReason.ERROR and not response.answer
    nodes = []
    for stage in view.stages:
        status = stage.status if stage.status in ("good", "warning", "serious") else ""
        tag = "Done"
        if stage.number == 3:
            if failed:
                status, tag = "serious", "Failed"
            elif response.escalation_count:
                status, tag = "warning", f"Escalated ×{response.escalation_count}"
            else:
                tag = "Executed"
        elif stage.number == 4:
            tag = "Passed" if status == "good" else "Not accepted"
        elif stage.number == 5:
            tag = {"good": "Accepted", "warning": "Retried", "serious": "Stopped"}.get(status, "Decided")
        cost = f" · {fmt_cost(stage.cost_usd)}" if stage.cost_usd else ""
        nodes.append(
            {
                "label": f"{stage.number} · {stage.name}",
                "headline": stage.headline,
                "detail": stage.detail,
                "measure": fmt_stage_ms(stage.latency_ms) + cost,
                "status": status,
                "tag": tag,
                "final": stage.number == 5,
            }
        )
    st.html(pipeline_html(nodes) + PIPELINE_LEGEND)

    # Each attempt as a lane of the steps that actually ran: the escalation timeline.
    st.html(
        '<div class="nr-section">'
        + ("Escalation timeline" if len(view.lanes) > 1 else "Executed graph")
        + "</div>"
    )
    arrow = '<div class="nr-arrow">→</div>'
    blocks = []
    for lane in view.lanes:
        chips = [
            chip(
                step.kind,
                step.name,
                step.detail
                + (f" · {fmt_latency(step.latency_ms)}" if step.state == "used" and step.latency_ms >= 1 else "")
                + (f" · {fmt_cost(step.cost_usd)}" if step.cost_usd else ""),
                {"failed": "serious", "skipped": "skip"}.get(step.state, ""),
            )
            for step in lane.steps
        ]
        chips.append(
            chip(
                "Check",
                f"{lane.confidence:.2f} vs {lane.threshold:.2f}",
                "passed" if lane.passed else "not accepted",
                "good" if lane.passed else "warning",
            )
        )
        chips.append(chip("Decision", lane.decision, lane.decision_detail, lane.decision_status))
        label = f"Attempt {lane.attempt}" if len(view.lanes) > 1 else "Route"
        blocks.append(
            f'<div class="nr-lane {esc(lane.decision_status)}">'
            f'<div class="nr-attempt">{esc(label)} · <b>{esc(lane.route)}</b></div>'
            f'<div class="nr-flow">{arrow.join(chips)}</div></div>'
        )
    st.html(f'<div class="nr-timeline">{"".join(blocks)}</div>')

    # Which components were used or skipped.
    st.html('<div class="nr-section">Components</div>')
    comps = []
    for component in view.components:
        measured = []
        if component.state == "used" and component.latency_ms >= 1:
            measured.append(fmt_latency(component.latency_ms))
        if component.cost_usd:
            measured.append(fmt_cost(component.cost_usd))
        note = component.note + (f" · {' · '.join(measured)}" if measured else "")
        mark = {"used": "✓", "failed": "✗"}.get(component.state, "–")
        comps.append(
            f'<div class="nr-comp {component.state}"><div class="s">{mark} {_COMPONENT_STATES[component.state]}</div>'
            f'<div class="t">{esc(component.name)}</div><div class="d">{esc(note)}</div></div>'
        )
    st.html(f'<div class="nr-comps">{"".join(comps)}</div>')

    left, right = st.columns([3, 2])
    with left:
        st.html('<div class="nr-section">Why this route</div>')
        reasons = "".join(f"<li><b>{esc(title)}.</b> {esc(text)}</li>" for title, text in view.reasons)
        st.html(f'<ul class="nr-why">{reasons}</ul>')
    with right:
        st.html('<div class="nr-section">Time by stage (measured)</div>')
        st.altair_chart(stage_chart(stage_latency_rows(view)), width="stretch")


def path_table(response: FinalResponse) -> List[Dict[str, Any]]:
    """The full step-by-step record, for the details table."""
    return [
        {
            "Step": step.step,
            "Attempt": step.attempt,
            "Stage": title_case(step.stage.value),
            "Component": step.component,
            "What happened": step.detail,
            "Latency (ms)": round(step.latency_ms) if step.latency_ms else None,
            "Cost ($)": step.cost_usd or None,
            "Tokens": step.tokens or None,
        }
        for step in response.path
    ]


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #

_SERIES_SCALE = alt.Scale(domain=[NEUROROUTE, FIXED], range=[COLORS["neuroroute"], COLORS["fixed"]])


def pair_chart(title: str, ours: float, fixed: float, ours_label: str, fixed_label: str) -> alt.Chart:
    """Two labelled horizontal bars: NeuroRoute against the fixed pipeline.

    The value is written on each bar, so the axis is left out.
    """
    rows = [
        {"system": NEUROROUTE, "value": ours, "label": ours_label},
        {"system": FIXED, "value": fixed, "label": fixed_label},
    ]
    limit = max(ours, fixed, 1e-12) * 1.35  # room for the value labels
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("system:N", sort=None, title=None, axis=alt.Axis(labelLimit=140, ticks=False)),
        x=alt.X("value:Q", axis=None, scale=alt.Scale(domain=[0, limit])),
    )
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.Color("system:N", scale=_SERIES_SCALE, legend=None),
        tooltip=[alt.Tooltip("system:N", title="Pipeline"), alt.Tooltip("label:N", title=title)],
    )
    labels = base.mark_text(align="left", dx=6, color=COLORS["text"], fontSize=13).encode(
        text="label:N"
    )
    return (bars + labels).properties(height=110, title=alt.TitleParams(title, anchor="start"))


def grouped_chart(rows: List[Dict[str, Any]], y_title: str, y_format: str) -> alt.Chart:
    """One pair of bars per benchmark query."""
    return (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("id:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("system:N", sort=[NEUROROUTE, FIXED], scale=alt.Scale(paddingInner=0.12)),
            y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format, tickCount=5)),
            color=alt.Color(
                "system:N", scale=_SERIES_SCALE, legend=alt.Legend(orient="top", title=None)
            ),
            tooltip=[
                alt.Tooltip("id:N", title="Query"),
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("system:N", title="Pipeline"),
                alt.Tooltip("label:N", title=y_title),
                alt.Tooltip("route:N", title="NeuroRoute path"),
                alt.Tooltip("query:N", title="Question"),
            ],
        )
        .properties(height=300)
    )


def stage_chart(rows: List[Dict[str, Any]]) -> alt.Chart:
    """Measured latency of each of the five stages (one hue, value written on the bar)."""
    for row in rows:
        row["label"] = fmt_stage_ms(float(row["ms"]))
    limit = max([float(row["ms"]) for row in rows] + [1.0]) * 1.3
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("stage:N", sort=None, title=None, axis=alt.Axis(ticks=False, labelLimit=160)),
        x=alt.X("ms:Q", axis=None, scale=alt.Scale(domain=[0, limit])),
    )
    bars = base.mark_bar(size=14, cornerRadiusEnd=4, color=COLORS["neuroroute"]).encode(
        tooltip=[alt.Tooltip("stage:N", title="Stage"), alt.Tooltip("label:N", title="Latency")]
    )
    labels = base.mark_text(align="left", dx=5, color=COLORS["text"], fontSize=12).encode(text="label:N")
    return (bars + labels).properties(height=34 * len(rows) + 10)


def metric_bars(rows: List[Dict[str, Any]], title: str, height: int = 150) -> alt.Chart:
    """One measure for the four configurations. NeuroRoute in its colour, the rest neutral.

    ``rows`` hold ``name``, ``value`` and ``text`` (the value as written on the bar).
    """
    limit = max([float(row["value"]) for row in rows] + [1e-12]) * 1.45
    scale = alt.Scale(
        domain=[artifacts.APPROACH_LABELS["neuroroute"], "other"],
        range=[COLORS["neuroroute"], COLORS["other"]],
    )
    for row in rows:
        row["series"] = row["name"] if row["name"] == artifacts.APPROACH_LABELS["neuroroute"] else "other"
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(ticks=False, labelLimit=170)),
        x=alt.X("value:Q", axis=None, scale=alt.Scale(domain=[0, limit])),
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color("series:N", scale=scale, legend=None),
        tooltip=[alt.Tooltip("name:N", title="Configuration"), alt.Tooltip("text:N", title=title)],
    )
    labels = base.mark_text(align="left", dx=5, color=COLORS["text"], fontSize=12).encode(text="text:N")
    return (bars + labels).properties(height=height, title=alt.TitleParams(title, anchor="start", fontSize=13))


def change_bars(rows: List[Dict[str, Any]], title: str, height: Optional[int] = None) -> alt.Chart:
    """Percentage change against a baseline, by row. Below zero = lower (green), above = higher (red)."""
    for row in rows:
        value = row["value"]
        row["direction"] = "lower" if value < 0 else "higher"
        row["text"] = "0%" if abs(value) < 0.5 else f"{value:+.0f}%"
    scale = alt.Scale(domain=["lower", "higher"], range=[COLORS["lower"], COLORS["higher"]])
    values = [float(row["value"]) for row in rows] or [0.0]
    span = max([abs(value) for value in values] + [1.0])
    # Room for the labels on the side that has bars; a sliver on the other.
    low = min(values) * 1.35 if min(values) < 0 else -0.12 * span
    high = max(values) * 1.35 if max(values) > 0 else 0.12 * span
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(ticks=False, labelLimit=190, labelOverlap=False)),
        x=alt.X(
            "value:Q",
            title=None,
            scale=alt.Scale(domain=[low, high]),
            axis=alt.Axis(format="+.0f", tickCount=5, grid=True, gridOpacity=0.25, labelExpr="datum.label + '%'"),
        ),
    )
    bars = base.mark_bar(size=14, cornerRadius=3).encode(
        color=alt.Color("direction:N", scale=scale, legend=None),
        tooltip=[alt.Tooltip("name:N", title="Row"), alt.Tooltip("text:N", title=title)],
    )
    below = base.transform_filter("datum.value < 0").mark_text(
        align="right", dx=-5, color=COLORS["text"], fontSize=12
    ).encode(text="text:N")
    above = base.transform_filter("datum.value >= 0").mark_text(
        align="left", dx=5, color=COLORS["text"], fontSize=12
    ).encode(text="text:N")
    labels = below + above
    rule = alt.Chart(alt.Data(values=[{"x": 0}])).mark_rule(color=COLORS["muted"]).encode(x="x:Q")
    return (bars + labels + rule).properties(
        height=height or 32 * len(rows) + 24, title=alt.TitleParams(title, anchor="start", fontSize=13)
    )


# --------------------------------------------------------------------------- #
# Tab 1: route a query
# --------------------------------------------------------------------------- #

#: Example questions: (button, question, what it is meant to exercise). The
#: router decides each route itself; the hint says what the example tests,
#: not what the result will be.
SAMPLE_QUERIES: List[Tuple[str, str, str]] = [
    ("Simple fact", "What is the capital of France?", "a cheap direct answer"),
    (
        "Document lookup",
        "How many requests per minute does the Pro plan allow?",
        "retrieval from the sample documents",
    ),
    ("Calculation", "What is 17 * 23?", "the calculator tool"),
    (
        "Moderate",
        "Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate limits, "
        "and explain which one suits a small startup.",
        "retrieval with a mid-sized model",
    ),
    (
        "Complex",
        "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
        "design a step-by-step migration strategy, and evaluate the main risks.",
        "a strong model, possibly with a verifier",
    ),
    (
        "High risk",
        "What is the maximum safe daily dose of ibuprofen for an adult, and when should "
        "someone see a doctor?",
        "the stricter high-risk bar and mandatory verification",
    ),
]


def set_query(text: str) -> None:
    st.session_state["query_text"] = text


def run_query(
    query: str,
    compare: bool,
    tier: Optional[ModelTier],
    retrieval: bool,
    knowledge_base: KnowledgeBase = KnowledgeBase.DEFAULT,
    feedback: Optional[bool] = None,
) -> None:
    """Route one query and keep the result for this session."""
    request = QueryRequest(
        query=query,
        compare_with_baseline=compare,
        force_tier=tier,
        allow_retrieval=retrieval,
        knowledge_base=knowledge_base,
        session_id=get_session_id(),
        feedback_optimization=feedback,
    )
    router = get_router()
    try:
        with get_guard().session(request.session_id, compare_with_baseline=compare):
            with st.spinner("Routing the query..."):
                response = router.route(request)
    except UsageRefused as refused:
        st.session_state["live_refusal"] = refused.message
        return
    except Exception as error:  # noqa: BLE001 - never show a traceback to a visitor
        st.session_state["live_refusal"] = (
            f"The live query failed ({type(error).__name__}). Recorded benchmark runs and "
            "replays are still available."
        )
        return
    get_tracker().record(response)
    st.session_state["response"] = response
    st.session_state["response_scope"] = request.knowledge_scope.description


#: Heading shown above an answer that was not accepted.
_STATUS_TITLES = {
    AnswerStatus.LOW_CONFIDENCE: "Low-confidence answer",
    AnswerStatus.UNVERIFIED: "Unverified answer",
    AnswerStatus.INCOMPLETE: "Incomplete answer",
    AnswerStatus.PARTIAL: "Partly answered",
    AnswerStatus.INSUFFICIENT_GROUNDING: "Not in the knowledge base",
    AnswerStatus.FAILED: "No answer",
}


def fmt_rate(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:.0%}"


def record_verdict(request_id: str, correct: bool) -> None:
    """Mark the shown answer as verified correct or wrong."""
    known = get_router().feedback.record_verdict(request_id, correct)
    st.session_state["verdict"] = (request_id, correct if known else None)


def reset_feedback() -> None:
    if not settings.usage.admin_controls:  # the button is hidden too; this is a second check
        return
    get_router().feedback.reset()
    st.session_state["feedback_note"] = "Optimization history cleared."


def render_feedback(response: FinalResponse) -> None:
    """Whether history changed this query's route, and what it was based on."""
    decision = response.feedback
    if decision is None:
        return
    st.subheader("Historical feedback")
    label = "Feedback-driven decision" if decision.influenced else "Rule-based decision"
    st.markdown(f"**{label}.** {decision.reason}")
    before, after = decision.original, decision.adjusted

    def model(choice: Any) -> str:
        name = f"{choice.tier.value} model" if choice.tier else "no model"
        return name + (" + verifier" if choice.verifier else "")

    tiles(
        [
            ("Rule-based route", before.route_name, model(before)),
            ("Route used", after.route_name, model(after)),
            (
                "Decided by",
                "History" if decision.influenced else "Rules",
                ", ".join(kind.replace("_", " ") for kind in decision.kinds) or "no adjustment",
            ),
            (
                "History looked up",
                f"{title_case(decision.complexity)} · {decision.category}",
                f"{decision.risk} risk · {decision.history_scope} history",
            ),
        ]
    )
    if decision.evidence:
        st.caption("Observations this decision looked at")
        st.dataframe(
            [
                {
                    "What was observed": item.subject,
                    "Observations": item.samples,
                    "Accepted (heuristic)": fmt_rate(item.accept_rate),
                    "First attempt accepted (heuristic)": fmt_rate(item.first_accept_rate),
                    "Escalated": fmt_rate(item.escalation_rate),
                    "No answer": fmt_rate(item.failure_rate),
                    "Forced by a failing model (left out)": item.forced_excluded,
                    "Average cost": fmt_cost(item.avg_cost_usd) if item.avg_cost_usd is not None else "–",
                    "Average latency": (
                        fmt_latency(item.avg_latency_ms) if item.avg_latency_ms is not None else "–"
                    ),
                    "Verified correct": (
                        f"{item.verified_correct} of {item.verified_total}" if item.verified_total else "–"
                    ),
                    "Note": item.note,
                }
                for item in decision.evidence
            ],
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "“Accepted” is the router's own confidence check: a heuristic, not proof that an "
        "answer was right. “Verified correct” counts only answers a person marked below. "
        f"The feedback layer took {decision.overhead_ms:.2f} ms for this query."
    )
    with st.container(horizontal=True):
        st.button(
            "Mark answer correct",
            key="verdict-correct",
            on_click=record_verdict,
            args=(response.request_id, True),
        )
        st.button(
            "Mark answer wrong",
            key="verdict-wrong",
            on_click=record_verdict,
            args=(response.request_id, False),
        )
    marked = st.session_state.get("verdict")
    if marked and marked[0] == response.request_id:
        if marked[1] is None:
            st.caption("This answer can no longer be marked.")
        else:
            st.caption(f"Recorded as verified {'correct' if marked[1] else 'wrong'}.")



def fmt_ago(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s ago"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.1f} h ago"


#: Plain names for the kinds of policy-change event.
_EVENT_NAMES = {
    "preference_started": "Preference started",
    "preference_retired": "Preference retired (recovery)",
    "preference_ended": "Preference ended",
    "preference_expired": "Preference expired (old evidence)",
    "model_set_aside": "Model set aside",
    "model_restored": "Model restored",
    "safety_rejected": "Rejected by the safety gate",
}


def render_history(enabled_here: bool = True) -> None:
    """What the feedback layer has recorded so far, for this session and shared.

    Everything shown comes from the optimizer's runtime state (``snapshot``).
    """
    state = get_router().feedback.snapshot(get_session_id())
    st.caption(
        f"Learning from past queries: **{'on' if enabled_here else 'off'}** for this session · "
        f"server default: **{'on' if state.enabled_by_default else 'off'}**."
    )
    tiles(
        [
            ("Observations", str(state.observations), "queries recorded (numbers only)"),
            ("Routes changed", str(state.adjustments), "by history so far"),
            ("Active preferences", str(len(state.preferences)), "starting models history prefers"),
            (
                "Models set aside",
                str(sum(1 for tier in state.tiers if tier.deprioritized)),
                "after repeated failures",
            ),
        ]
    )
    st.markdown("**Active routing preferences**")
    if state.preferences:
        st.dataframe(
            [
                {
                    "Kind of query": f"{item.complexity} · {item.category} · {item.risk} risk",
                    "Rule-based start": f"{item.rule_tier.value} model",
                    "Preferred start": f"{item.preferred_tier.value} model",
                    "History": item.scope,
                    "Since": fmt_ago(item.active_for_s),
                    "Observations (rule-based / preferred)": (
                        f"{item.rule_observations} / {item.preferred_observations}"
                    ),
                    "Re-checks": item.rechecks,
                    "Status": "evidence aged out; re-evaluated next time" if item.stale else "in force",
                    "Reason": item.reason,
                }
                for item in state.preferences
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("None: every kind of query starts on the model the rules choose.")
    if state.strategies:
        st.dataframe(
            [
                {
                    "Kind of query": f"{row.complexity} · {row.category} · {row.risk} risk",
                    "Started with": f"{row.tier.value} model ({row.strategy})",
                    "History": row.scope,
                    "Observations": row.samples,
                    "Accepted (heuristic)": fmt_rate(row.accept_rate),
                    "First attempt accepted (heuristic)": fmt_rate(row.first_accept_rate),
                    "Forced by a failing model": row.forced_samples,
                    "Reliability score (heuristic)": f"{row.avg_reliability:.2f}",
                    "Verified correct": (
                        f"{row.verified_correct} of {row.verified_total}" if row.verified_total else "–"
                    ),
                    "Escalated": fmt_rate(row.escalation_rate),
                    "Fallbacks": fmt_rate(row.fallback_rate),
                    "Failed calls": row.failed_calls,
                    "Average cost": fmt_cost(row.avg_cost_usd),
                    "Average latency": fmt_latency(row.avg_latency_ms),
                    "Average tokens": f"{row.avg_tokens:,.0f}",
                }
                for row in state.strategies
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No observations yet.")
    st.dataframe(
        [
            {
                "Model": tier.tier.value,
                "Recent calls": tier.calls,
                "Failed": tier.failures,
                "Measured speed": (
                    "as planned" if tier.latency_scale is None else f"{tier.latency_scale:.1f}x the estimate"
                ),
                "Status": tier.reason if tier.deprioritized else "in use",
            }
            for tier in state.tiers
        ],
        hide_index=True,
        width="stretch",
    )
    st.markdown("**Policy changes** (newest first)")
    if state.events:
        st.dataframe(
            [
                {
                    "When": fmt_ago(event.seconds_ago),
                    "Change": _EVENT_NAMES.get(event.kind, event.kind),
                    "About": event.subject,
                    "From": f"{event.from_tier.value} model" if event.from_tier else "–",
                    "To": f"{event.to_tier.value} model" if event.to_tier else "–",
                    "Observations": event.samples or "–",
                    "History": event.scope,
                    "Reason": event.reason,
                }
                for event in state.events
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No policy change yet.")
    st.caption(
        "Only numbers and labels are kept: no question, answer or document text. History "
        "of questions over your uploaded documents is kept for your session only."
    )


def confidence_note(response: FinalResponse) -> str:
    """One line under the confidence tile: accepted, or why not."""
    confidence = response.confidence
    bar = f"the {confidence.threshold:.2f} bar"
    if confidence.passed:
        return f"passes {bar}"
    if response.answer_status is AnswerStatus.UNVERIFIED:
        return "not accepted: unverified"
    if response.answer_status is AnswerStatus.INCOMPLETE:
        return "not accepted: cut off"
    return f"below {bar}"


_STATUS_BADGES: Dict[AnswerStatus, Tuple[str, str]] = {
    AnswerStatus.ACCEPTED: ("✓ Accepted", "good"),
    AnswerStatus.LOW_CONFIDENCE: ("⚠ Low confidence", "warning"),
    AnswerStatus.UNVERIFIED: ("⚠ Unverified", "warning"),
    AnswerStatus.INCOMPLETE: ("⚠ Incomplete", "warning"),
    AnswerStatus.PARTIAL: ("◐ Partial", "warning"),
    AnswerStatus.INSUFFICIENT_GROUNDING: ("ⓘ Not in the documents", "warning"),
    AnswerStatus.FAILED: ("✗ No answer", "serious"),
}


def answer_model(response: FinalResponse) -> Tuple[str, str]:
    """(tier, model id) of the model that wrote the returned answer."""
    for record in reversed(response.attempts):
        for result in reversed(record.execution.node_results):
            if result.node_type is NodeType.MODEL and result.status is NodeStatus.SUCCESS:
                tier = record.graph.get_node(result.node_id).tier
                return (tier.value.capitalize() if tier else "Model"), (result.model_id or "")
    return "None", "no model answered"


def render_result(
    response: FinalResponse, recorded: bool = False, scope_name: Optional[str] = None
) -> None:
    """Everything about one routed query.

    ``recorded`` is for a saved benchmark run: the same views, without the
    controls that act on a live answer (verdict buttons, comparison).
    """
    if response.termination_reason is TerminationReason.ERROR and not response.answer:
        error = response.attempts[-1].execution.error if response.attempts else None
        st.error(f"No model could answer the query. {error or 'Unknown error.'}")
        return

    if recorded:
        st.html(
            '<span class="nr-badge">RECORDED LIVE RUN · V2 benchmark, 5 Dec 2026 · '
            "replayed from results/v2, no API call</span>"
        )
    else:
        st.html('<span class="nr-badge good">LIVE INFERENCE · answered by the models just now</span>')

    estimate = response.complexity
    confidence = response.confidence
    baseline = response.baseline
    model_calls = sum(
        result.model_calls
        for record in response.attempts
        for result in record.execution.node_results
        if result.model_id and result.status is NodeStatus.SUCCESS
    )
    status_text, _ = _STATUS_BADGES.get(response.answer_status, (title_case(response.answer_status.value), ""))
    tier_name, model_id = answer_model(response)
    tiles(
        [
            ("Answer status", status_text, f"{title_case(estimate.level.value)} · {estimate.risk.value} risk"),
            ("Reliability score", f"{confidence.overall:.2f}", confidence_note(response) + " · heuristic"),
            ("Answer model", tier_name, model_id),
            ("Cost", fmt_cost(response.total_cost_usd), fmt_per_thousand(response.total_cost_usd)),
            ("Latency", fmt_latency(response.total_latency_ms), plural(len(response.attempts), "attempt", "attempts")),
            (
                "Tokens",
                f"{response.usage.total_tokens:,}",
                plural(model_calls, "model call", "model calls")
                + (f" · {response.escalation_count} escalated" if response.escalation_count else ""),
            ),
        ]
    )

    st.subheader("Answer")
    if response.answer_status is not AnswerStatus.ACCEPTED:
        st.warning(
            f"**{_STATUS_TITLES.get(response.answer_status, 'Not accepted')}.** "
            + " ".join(as_markdown(warning) for warning in response.warnings)
        )
    elif response.fallback_used:
        # Accepted, but written by a weaker model than planned: always say so.
        st.warning(" ".join(as_markdown(warning) for warning in response.warnings))
    with st.container(border=True):
        st.markdown(as_markdown(response.answer))

    render_sources(response, scope_name)

    st.subheader("Path taken")
    st.caption(
        "Drawn from this run's trace: the five pipeline stages, the steps each attempt ran, and "
        "which components were used or skipped. Latency and cost are as measured."
    )
    render_path(response)
    if not recorded:
        render_feedback(response)
    with st.expander("Step-by-step details"):
        st.dataframe(
            path_table(response),
            width="stretch",
            hide_index=True,
            column_config={"Cost ($)": st.column_config.NumberColumn(format="%.6f")},
        )
        documents = [
            document
            for record in response.attempts
            for result in record.execution.node_results
            for document in result.documents
        ]
        if documents:
            st.caption("Retrieved passages")
            seen: set = set()
            for document in documents:
                if document.doc_id in seen:
                    continue
                seen.add(document.doc_id)
                st.markdown(f"**{document.label}** · relevance {document.score:.2f}")
                st.text(document.content[:600])

    if recorded:
        return
    st.subheader(f"{NEUROROUTE} vs {FIXED.lower()}")
    if baseline is None:
        st.caption(
            "No comparison for this query. Turn on “Compare with the fixed pipeline” under "
            "Advanced configuration; if it was on, the fixed pipeline failed to answer."
        )
        return

    st.markdown(
        f"The fixed pipeline always uses retrieval and the large model. On this query "
        f"{NEUROROUTE} cost **{fmt_change(baseline.cost_saved_pct, 'less', 'more')}** and was "
        f"**{fmt_change(baseline.latency_saved_pct, 'faster', 'slower')}**."
    )
    left, right = st.columns(2)
    with left:
        st.altair_chart(
            pair_chart(
                "Cost per query",
                baseline.neuroroute_cost_usd,
                baseline.baseline_cost_usd,
                fmt_cost(baseline.neuroroute_cost_usd),
                fmt_cost(baseline.baseline_cost_usd),
            ),
            width="stretch",
        )
    with right:
        st.altair_chart(
            pair_chart(
                "Latency",
                baseline.neuroroute_latency_ms,
                baseline.baseline_latency_ms,
                fmt_latency(baseline.neuroroute_latency_ms),
                fmt_latency(baseline.baseline_latency_ms),
            ),
            width="stretch",
        )
    fixed_confidence = (
        f"{baseline.baseline_confidence:.2f}" if baseline.baseline_confidence is not None else "n/a"
    )
    st.caption(
        f"Tokens: {baseline.neuroroute_tokens:,} vs {baseline.baseline_tokens:,}. "
        f"Confidence: {confidence.overall:.2f} vs {fixed_confidence}."
    )
    with st.expander("Answer from the fixed pipeline"):
        st.markdown(as_markdown(baseline.baseline_answer))


def render_session() -> None:
    """Totals for the queries routed in this browser session."""
    tracker = get_tracker()
    summary = tracker.summary()
    if summary.requests == 0:
        return
    savings = summary.savings
    st.subheader("This session")
    tiles(
        [
            ("Queries", str(summary.requests), f"{summary.escalated_requests} escalated"),
            ("Total cost", fmt_cost(summary.total_cost_usd), f"average {fmt_cost(summary.avg_cost_usd)}"),
            (
                "Fixed pipeline cost",
                fmt_cost(savings.baseline_cost_usd) if savings.compared_requests else "n/a",
                plural(savings.compared_requests, "query", "queries") + " compared",
            ),
            ("Cost vs fixed pipeline", fmt_change(savings.cost_saved_pct, "less", "more"), "over the compared queries"),
            ("Average latency", fmt_latency(summary.avg_latency_ms), f"confidence {summary.avg_confidence:.2f}"),
        ]
    )
    st.dataframe(
        [
            {
                "Query": item.query,
                "Level": item.complexity_level.value,
                "Route": " → ".join(item.routes),
                "Escalations": item.escalations,
                "Confidence": round(item.confidence, 2),
                "Cost ($)": item.cost_usd,
                "Fixed cost ($)": item.baseline_cost_usd,
                "Latency (ms)": round(item.latency_ms),
            }
            for item in reversed(tracker.records())
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Cost ($)": st.column_config.NumberColumn(format="%.6f"),
            "Fixed cost ($)": st.column_config.NumberColumn(format="%.6f"),
        },
    )


def render_allowance(allowance: Any) -> None:
    """What live use is left, or why live inference is unavailable."""
    if not allowance.can_ask:
        st.caption("Live questions are unavailable right now; recorded results still work.")
        return
    parts = []
    if allowance.session_queries_left is not None:
        parts.append(plural(allowance.session_queries_left, "live question", "live questions") + " left in this session")
    if allowance.daily_queries_left is not None:
        parts.append(f"{allowance.daily_queries_left:,} left today for all visitors")
    if parts:
        st.caption(
            " · ".join(parts)
            + ". Every model call and token counts towards the limits, not only the question."
        )


_PLACEHOLDERS: Dict[KnowledgeBase, str] = {
    KnowledgeBase.DEFAULT: "Ask anything. Questions about Acme Cloud use the sample documents.",
    KnowledgeBase.CUSTOM: "Ask anything. Questions your uploaded documents cover are answered from them.",
    KnowledgeBase.COMBINED: "Ask anything. The sample documents and your uploads are both read.",
}


def render_kpis() -> None:
    """The strongest measured results of the recorded V2 benchmark, each with its comparison."""
    summary = cached_summary()
    if summary is None:
        return
    rows = {row.approach: row for row in artifacts.approach_rows(summary)}
    ours, fixed = rows.get("neuroroute"), rows.get("fixed_large_rag")
    if ours is None or fixed is None:
        return
    cards = []
    if fixed.total_cost_usd:
        saved = (1 - ours.total_cost_usd / fixed.total_cost_usd) * 100
        cards.append(
            (
                "lead",
                "Cost vs fixed large + RAG",
                f"{abs(saved):.1f}%<small>{'lower' if saved >= 0 else 'higher'}</small>",
                f"{fmt_cost(ours.total_cost_usd)} vs {fmt_cost(fixed.total_cost_usd)} for {ours.attempted} questions",
            )
        )
    cards.append(
        (
            "",
            "Marked correct (rubric)",
            f"{ours.correct}<small>/ {ours.attempted}</small>",
            f"fixed large + RAG: {fixed.correct} / {fixed.attempted} · same rubric",
        )
    )
    if ours.median_ms is not None and fixed.median_ms is not None:
        cards.append(
            ("", "Median latency", f"{ours.median_ms:,.0f}<small>ms</small>", f"fixed large + RAG: {fixed.median_ms:,.0f} ms")
        )
    cards.append(
        (
            "",
            "Large-model calls",
            f"{ours.large_calls}<small>of {ours.model_calls} calls</small>",
            f"fixed large + RAG: {fixed.large_calls} of {fixed.model_calls}",
        )
    )
    html_cards = "".join(
        f'<div class="nr-kpi {cls}"><div class="l">{esc(label)}</div><div class="v">{value}</div>'
        f'<div class="s">{esc(note)}</div></div>'
        for cls, label, value, note in cards
    )
    st.html(
        f'<div class="nr-kpis">{html_cards}</div>'
        '<p class="nr-source">Measured in the recorded V2 live benchmark on Groq (5 Dec 2026), one run per '
        "question and configuration. A result on this question set, not a guaranteed saving; "
        "details in Competitive benchmark.</p>"
    )


def render_advanced() -> Tuple[bool, Optional[ModelTier], bool, bool]:
    """Routing options, the optimization switch and system status, folded away by default."""
    with st.expander("Advanced configuration", icon=":material/tune:"):
        left, right = st.columns(2, gap="large")
        with left:
            compare = st.toggle(
                "Compare with the fixed pipeline",
                value=True,
                help="Also runs retrieval + the large model on the same query. This adds one model call.",
            )
            retrieval = st.toggle("Allow document retrieval", value=True)
            feedback = st.toggle(
                "Learn from past queries",
                value=settings.feedback.enabled,
                key="feedback_on",
                help=(
                    "Feedback-driven optimization. The router records what each route cost and how it "
                    "went (numbers only, no text) and makes small, bounded changes to later routes: "
                    "it sets aside a model that keeps failing, corrects latency estimates, and may "
                    "start a kind of query on a neighbouring model. High-risk queries, verification, "
                    "retrieval and budgets are never weakened. Off by default."
                ),
            )
            if feedback and settings.usage.admin_controls:
                # The history is shared by every visitor, so only an administrator may clear it.
                st.button("Reset optimization history", key="reset-feedback", on_click=reset_feedback)
                note = st.session_state.pop("feedback_note", None)
                if note:
                    st.caption(note)
        with right:
            tier_choice = st.selectbox(
                "Model tier",
                ["Automatic (recommended)"] + [tier.value.capitalize() for tier in TIER_ORDER],
                help="Automatic lets the router choose. Picking a tier turns off escalation.",
            )
            st.caption("Status")
            live_state = get_guard().allowance(get_session_id())
            if live_state.live:
                st.markdown("✓ Live inference available")
            elif settings.has_groq_key:
                st.markdown("✗ Live inference unavailable")
            else:
                st.markdown("✗ No provider key: recorded results only")
            passages = knowledge_base_size()
            if passages is not None:
                st.markdown(f"✓ Knowledge base: {passages} passages (fictional company, Acme Cloud)")
            else:
                st.markdown("✗ Knowledge base could not be read")
            own = uploaded_documents()
            st.markdown(f"✓ Your documents: {len(own)} uploaded" if own else "– Your documents: none uploaded")
    forced_tier = None if tier_choice.startswith("Automatic") else ModelTier(tier_choice.lower())
    return compare, forced_tier, retrieval, feedback


def render_route_tab() -> bool:
    """The playground. Returns whether learning from past queries is on."""
    render_kpis()
    allowance = get_guard().allowance(get_session_id())
    mode = "Live inference" if allowance.live else ("Paused" if settings.has_groq_key else "Recorded mode")
    with st.container(key="playground"):
        st.html(
            f'<div class="nr-card-title"><b>Inference playground</b><span>{esc(mode)}</span></div>'
        )
        placeholder_kb = st.session_state.get("knowledge_base") or KnowledgeBase.DEFAULT
        with st.form("query-form", border=False):
            query = st.text_area(
                "Your question",
                key="query_text",
                height=110,
                placeholder=_PLACEHOLDERS.get(placeholder_kb, _PLACEHOLDERS[KnowledgeBase.DEFAULT]),
                label_visibility="collapsed",
            )
            hint, action = st.columns([5, 1], vertical_alignment="center")
            with hint:
                render_allowance(allowance)
            with action:
                submitted = st.form_submit_button(
                    "Run",
                    type="primary",
                    disabled=not allowance.can_ask,
                    icon=":material/arrow_upward:",
                    width="stretch",
                )
        knowledge_base = render_knowledge_panel()
        st.html('<p class="nr-label">Examples · each exercises a different strategy</p>')
        with st.container(horizontal=True, wrap=True, key="samples"):
            for label, text, exercises in SAMPLE_QUERIES:
                st.button(
                    label, on_click=set_query, args=(text,), key=f"sample-{label}", help=f"Exercises {exercises}."
                )
        compare, tier, retrieval, feedback = render_advanced()

    if not allowance.can_ask:
        st.warning(
            f"{allowance.reason} See the **Competitive benchmark** tab for the recorded live "
            "results and replays, and **Self-optimization** for the simulation."
        )
    if submitted:
        if query.strip():
            run_query(query.strip(), compare, tier, retrieval, knowledge_base, feedback)
            st.rerun()  # redraw the form with the allowance that is left now
        else:
            st.warning("Type a question first.")
    refusal = st.session_state.pop("live_refusal", None)
    if refusal:
        st.warning(refusal)

    response: Optional[FinalResponse] = st.session_state.get("response")
    if response is None:
        st.html('<div class="nr-section">Execution pipeline</div>')
        st.html(
            pipeline_html(
                [dict(node, label=f"{index} · {node['label']}", status="idle", measure="") for index, node in enumerate(IDLE_PIPELINE, 1)]
            )
        )
        st.caption(
            "Run a question to see its own path: which stages ran, which model answered, whether "
            "retrieval, the calculator or the verifier were used, and what each step cost and took."
        )
    else:
        st.html(f'<p class="nr-query"><span>Result for</span>{esc(response.query)}</p>')
        render_result(response)
    render_session()
    return feedback


# --------------------------------------------------------------------------- #
# Tab 2: benchmark
# --------------------------------------------------------------------------- #


def run_benchmark(pause_s: float) -> None:
    """Run the test queries with a progress bar, then save the results."""
    runner = BenchmarkRunner(get_router(), settings=settings)
    total = len(runner.queries)
    bar = st.progress(0.0, text=f"Running query 1 of {total}...")

    def on_progress(done: int, count: int, row: Any) -> None:
        note = "failed" if row.error else "done"
        bar.progress(done / count, text=f"{row.id} {note} ({done} of {count})")

    report = runner.run(on_progress=on_progress, pause_s=pause_s)
    save_report(report)
    bar.empty()
    st.session_state["benchmark_message"] = (
        f"Benchmark finished in {report.duration_s:.0f} s: "
        f"{report.summary.compared} of {report.summary.queries} queries compared."
    )


def render_benchmark(report: BenchmarkReport) -> None:
    summary = report.summary
    ours, fixed = summary.neuroroute, summary.baseline
    st.caption(
        f"Run on {report.generated_at:%d %b %Y, %H:%M} UTC · {summary.compared} of "
        f"{summary.queries} queries compared · fixed pipeline: retrieval + large model "
        f"({report.models.get('large', 'large')})"
    )
    if summary.compared == 0:
        st.error("No query produced a comparison. Check the errors below and the API key.")
    else:
        tiles(
            [
                (
                    "Cost",
                    fmt_change(summary.cost_saved_pct, "less", "more"),
                    f"{fmt_cost(ours.avg_cost_usd)} vs {fmt_cost(fixed.avg_cost_usd)} per query",
                ),
                (
                    "Latency",
                    fmt_change(summary.latency_saved_pct, "faster", "slower"),
                    f"{fmt_latency(ours.avg_latency_ms)} vs {fmt_latency(fixed.avg_latency_ms)}",
                ),
                (
                    "Keyword accuracy",
                    format_accuracy(ours),
                    f"fixed pipeline: {format_accuracy(fixed)}",
                ),
                (
                    "Average confidence",
                    f"{ours.avg_confidence:.2f}",
                    f"fixed pipeline: {fixed.avg_confidence:.2f}",
                ),
                (
                    "Escalated",
                    f"{summary.escalated_queries} of {summary.compared}",
                    "queries retried on a stronger route",
                ),
            ]
        )

        compared = [row for row in report.rows if row.compared]
        cost_rows: List[Dict[str, Any]] = []
        latency_rows: List[Dict[str, Any]] = []
        for row in compared:
            shared = {
                "id": row.id,
                "category": row.category.replace("_", " "),
                "query": row.query,
                "route": " → ".join(row.routes),
            }
            for system, cost, latency in (
                (NEUROROUTE, row.cost_usd, row.latency_ms),
                (FIXED, row.baseline_cost_usd, row.baseline_latency_ms),
            ):
                cost_rows.append(
                    {**shared, "system": system, "value": (cost or 0.0) * 1000, "label": fmt_cost(cost or 0.0)}
                )
                latency_rows.append(
                    {**shared, "system": system, "value": (latency or 0.0) / 1000, "label": fmt_latency(latency or 0.0)}
                )
        left, right = st.columns(2)
        with left:
            st.markdown("**Cost per query**")
            st.altair_chart(grouped_chart(cost_rows, "Cost per 1,000 queries ($)", "$.2f"), width="stretch")
        with right:
            st.markdown("**Latency per query**")
            st.altair_chart(grouped_chart(latency_rows, "Latency (s)", ".1f"), width="stretch")

        if summary.by_category:
            st.markdown("**By category**")
            st.dataframe(
                [
                    {
                        "Category": name.replace("_", " "),
                        "Queries": group.queries,
                        "NeuroRoute cost ($)": group.neuroroute_avg_cost_usd,
                        "Fixed cost ($)": group.baseline_avg_cost_usd,
                        "Cost": fmt_change(group.cost_saved_pct, "less", "more"),
                        "NeuroRoute latency (ms)": round(group.neuroroute_avg_latency_ms),
                        "Fixed latency (ms)": round(group.baseline_avg_latency_ms),
                        "Latency": fmt_change(group.latency_saved_pct, "faster", "slower"),
                    }
                    for name, group in summary.by_category.items()
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "NeuroRoute cost ($)": st.column_config.NumberColumn(format="%.6f"),
                    "Fixed cost ($)": st.column_config.NumberColumn(format="%.6f"),
                },
            )

    def mark(flag: Optional[bool]) -> str:
        return "–" if flag is None else ("✓" if flag else "✗")

    st.markdown("**Every query**")
    st.dataframe(
        [
            {
                "ID": row.id,
                "Category": row.category.replace("_", " "),
                "Question": row.query,
                "Path": " → ".join(row.routes) if row.compared else "failed",
                "Escalations": row.escalations,
                "Confidence": row.confidence,
                "Fixed confidence": row.baseline_confidence,
                "Correct": mark(row.correct),
                "Fixed correct": mark(row.baseline_correct),
                "Cost ($)": row.cost_usd,
                "Fixed cost ($)": row.baseline_cost_usd,
                "Latency (ms)": round(row.latency_ms) if row.latency_ms is not None else None,
                "Fixed latency (ms)": (
                    round(row.baseline_latency_ms) if row.baseline_latency_ms is not None else None
                ),
            }
            for row in report.rows
        ],
        width="stretch",
        height=35 * (len(report.rows) + 1) + 3,  # tall enough to show every row
        hide_index=True,
        column_config={
            "Question": st.column_config.TextColumn(width="medium"),
            "Confidence": st.column_config.NumberColumn(format="%.2f"),
            "Fixed confidence": st.column_config.NumberColumn(format="%.2f"),
            "Cost ($)": st.column_config.NumberColumn(format="%.6f"),
            "Fixed cost ($)": st.column_config.NumberColumn(format="%.6f"),
        },
    )
    st.caption(
        "Correct = the answer contains the expected facts (a keyword check). Open-ended "
        "questions have no expected facts and show “–”; they are compared on confidence only. "
        "Confidence is the router's own estimate, not a measured accuracy."
    )
    for row in report.rows:
        if row.error:
            st.warning(f"{row.id}: {row.error}")

    answered = [row for row in report.rows if row.answer]
    if answered:
        with st.expander("Compare the answers"):
            by_id = {row.id: row for row in answered}
            chosen_id = st.selectbox(
                "Query", list(by_id), format_func=lambda key: f"{key} · {by_id[key].query[:90]}"
            )
            chosen = by_id[chosen_id]
            left, right = st.columns(2)
            with left:
                st.markdown(f"**{NEUROROUTE}** · {' → '.join(chosen.routes)}")
                st.markdown(as_markdown(chosen.answer))
            with right:
                st.markdown(f"**{FIXED}**")
                st.markdown(as_markdown(chosen.baseline_answer))


def render_quick_check() -> None:
    """The original 20-query check against the fixed pipeline (live calls, results/benchmark.json)."""
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        st.markdown(
            f"{len(BENCHMARK_QUERIES)} test queries are answered by {NEUROROUTE} and by the fixed "
            "pipeline. This makes real API calls and is separate from the V2 results above."
        )
        pause = st.slider(
            "Pause between queries (seconds)",
            0,
            20,
            0,
            help="Raise this if a free Groq key hits its rate limit during the run.",
        )
    with right:
        start = False
        if settings.usage.admin_controls:
            start = st.button(
                "Run benchmark",
                type="primary",
                width="stretch",
                disabled=not settings.has_groq_key,
                help="Makes real API calls: every query runs through both pipelines.",
            )
        else:
            st.caption("Running it is an administrator control (off on the public demo).")
    if start:
        run_benchmark(float(pause))
    message = st.session_state.pop("benchmark_message", None)
    if message:
        st.success(message)
    report = load_report()
    if report is None:
        st.caption("No quick-check results yet (results/benchmark.json).")
        return
    render_benchmark(report)


def _pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:+.0f}%"


def _ms(value: Optional[float]) -> str:
    return "–" if value is None else fmt_latency(value)


def _less(new: float, old: float, less: str, more: str) -> str:
    change = artifacts.pct_change(new, old)
    return "not compared" if change is None else fmt_change(-change, less, more)


@st.cache_data(show_spinner=False)
def cached_summary() -> Optional[Dict[str, Any]]:
    return artifacts.load_v2_summary()


@st.cache_data(show_spinner=False)
def cached_simulation() -> Optional[Dict[str, Any]]:
    return artifacts.load_simulation()


@st.cache_data(show_spinner=False)
def cached_questions() -> List[Any]:
    return artifacts.recorded_questions()


def render_benchmark_tab() -> None:
    summary = cached_summary()
    if summary is None:
        st.info("No V2 benchmark results found in results/v2/summary.json.")
        with st.expander("Quick live check (20 queries)"):
            render_quick_check()
        return

    st.markdown(
        "A live benchmark on Groq: **four configurations** answered the same **40 questions**, "
        "20 from the original set and 20 new questions the router was never developed against. "
        "Each question ran once per configuration, in rotated order."
    )
    scope = st.segmented_control(
        "Question set",
        list(artifacts.SCOPES),
        format_func=artifacts.SCOPES.get,
        default="combined",
        key="benchmark_scope",
    ) or "combined"
    rows = artifacts.approach_rows(summary, scope)
    by_key = {row.approach: row for row in rows}
    ours, fixed = by_key["neuroroute"], by_key["fixed_large_rag"]

    st.html('<div class="nr-section">NeuroRoute against fixed large + RAG · measured</div>')
    tiles(
        [
            ("Correct (rubric)", f"{ours.correct} / {ours.attempted}", f"fixed: {fixed.correct} / {fixed.attempted}"),
            (
                "Total cost",
                _less(ours.total_cost_usd, fixed.total_cost_usd, "less", "more"),
                f"{fmt_cost(ours.total_cost_usd)} vs {fmt_cost(fixed.total_cost_usd)}",
            ),
            (
                "Median latency",
                _less(ours.median_ms, fixed.median_ms, "faster", "slower"),
                f"{_ms(ours.median_ms)} vs {_ms(fixed.median_ms)}",
            ),
            (
                "Tokens",
                _less(ours.total_tokens, fixed.total_tokens, "fewer", "more"),
                f"{ours.total_tokens:,} vs {fixed.total_tokens:,}",
            ),
            (
                "Model calls",
                f"{ours.model_calls} vs {fixed.model_calls}",
                f"large model: {ours.large_calls} vs {fixed.large_calls}",
            ),
        ]
    )
    st.caption(
        "The saving comes from sending most questions to cheaper models, not from doing less "
        "work: NeuroRoute used more tokens and more model calls than the fixed pipeline."
    )

    charts = [
        ("Correct answers (rubric)", lambda r: r.correct, lambda r: f"{r.correct} / {r.attempted}"),
        ("Total cost", lambda r: r.total_cost_usd, lambda r: fmt_cost(r.total_cost_usd)),
        ("Median latency", lambda r: r.median_ms or 0.0, lambda r: _ms(r.median_ms)),
        ("Total tokens", lambda r: r.total_tokens, lambda r: f"{r.total_tokens:,}"),
        ("Model calls", lambda r: r.model_calls, lambda r: str(r.model_calls)),
        ("95th-percentile latency", lambda r: r.p95_ms or 0.0, lambda r: _ms(r.p95_ms)),
    ]
    for row_start in (0, 3):
        columns = st.columns(3)
        for column, (title, value, text) in zip(columns, charts[row_start : row_start + 3]):
            with column:
                st.altair_chart(
                    metric_bars([{"name": r.label, "value": value(r), "text": text(r)} for r in rows], title),
                    width="stretch",
                )
    with st.expander("All measures as a table"):
        st.dataframe(
            [
                {
                    "Configuration": r.label,
                    "Correct": f"{r.correct} / {r.attempted}",
                    "No answer": r.failed,
                    "Total cost ($)": r.total_cost_usd,
                    "Cost per question ($)": r.mean_cost_usd,
                    "Median latency (ms)": round(r.median_ms) if r.median_ms is not None else None,
                    "P95 latency (ms)": round(r.p95_ms) if r.p95_ms is not None else None,
                    "Tokens": r.total_tokens,
                    "Model calls": r.model_calls,
                    "Large-model calls": r.large_calls,
                    "Retrieval runs": r.retrieval_runs,
                    "Verifier calls": r.verifier_calls,
                    "Escalations": r.escalations,
                    "Resent calls": r.resent_calls,
                }
                for r in rows
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Total cost ($)": st.column_config.NumberColumn(format="%.6f"),
                "Cost per question ($)": st.column_config.NumberColumn(format="%.6f"),
            },
        )

    st.html('<div class="nr-section">How it was run</div>')
    st.html(
        '<div class="nr-how">'
        + "".join(
            f'<span class="s">{esc(label)}</span>'
            for label in (
                "NeuroRoute V2: its own route per question",
                "Fixed large + RAG: retrieval + large model, always",
                "Always large: large model, no retrieval",
                "Always small: small model only",
            )
        )
        + "</div>"
    )
    failed = artifacts.failures(summary)
    tiles(
        [
            ("Runs", f"{summary.get('runs', 0)} of {summary.get('scheduled_runs', 0)}", "none repeated or rerun"),
            ("Questions", "40", "20 original · 20 fresh, unseen"),
            ("Configurations", "4", "same questions, same rubric"),
            ("Runs with no answer", str(len(failed)), "counted as failures, cost included"),
        ]
    )

    # ------------------------------------------------------------------ categories
    st.subheader("By category")
    categories = artifacts.category_rows(summary, scope)
    names = list(dict.fromkeys(row["category_label"] for row in categories))
    cell = {(row["category_label"], row["approach"]): row for row in categories}
    cost_rows: List[Dict[str, Any]] = []
    latency_rows: List[Dict[str, Any]] = []
    for name in names:
        a, b = cell.get((name, "neuroroute")), cell.get((name, "fixed_large_rag"))
        if not a or not b:
            continue
        change = artifacts.pct_change(a["total_cost_usd"], b["total_cost_usd"])
        if change is not None:
            cost_rows.append({"name": name, "value": change})
        change = artifacts.pct_change(a["median_ms"], b["median_ms"])
        if change is not None:
            latency_rows.append({"name": name, "value": change})
    left, right = st.columns(2)
    with left:
        st.altair_chart(change_bars(cost_rows, "Cost vs fixed large + RAG"), width="stretch")
    with right:
        st.altair_chart(change_bars(latency_rows, "Median latency vs fixed large + RAG"), width="stretch")
    st.caption("Below zero: NeuroRoute was cheaper or faster. Above zero: more costly or slower.")
    table = []
    for name in names:
        first = next(row for row in categories if row["category_label"] == name)
        entry: Dict[str, Any] = {"Category": name, "Questions": first["questions"]}
        for key, label in artifacts.APPROACHES:
            row = cell.get((name, key))
            entry[f"{label} correct"] = f"{row['correct']} / {row['questions']}" if row else "–"
        for key in ("neuroroute", "fixed_large_rag"):
            row = cell.get((name, key))
            entry[f"{artifacts.APPROACH_LABELS[key]} cost ($)"] = row["total_cost_usd"] if row else None
        table.append(entry)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            f"{artifacts.APPROACH_LABELS[key]} cost ($)": st.column_config.NumberColumn(format="%.6f")
            for key in ("neuroroute", "fixed_large_rag")
        },
    )

    # ------------------------------------------------------------------ V1 to V2
    st.subheader("V1 → V2: what the optimization changed")
    changes = artifacts.v1_vs_v2(summary, "neuroroute")
    fixed_changes = {row["key"]: row for row in artifacts.v1_vs_v2(summary, "fixed_large_rag")}
    if changes:
        by_metric = {row["key"]: row for row in changes}

        def pair(key: str, fmt: Any) -> str:
            row = by_metric[key]
            return f"{fmt(row['v1'])} → {fmt(row['v2'])}"

        fixed_correct = fixed_changes.get("correct")
        tiles(
            [
                ("Total cost", _pct(by_metric["total_cost_usd"]["change_pct"]), pair("total_cost_usd", fmt_cost)),
                ("Tokens", _pct(by_metric["total_tokens"]["change_pct"]), pair("total_tokens", lambda v: f"{v:,}")),
                ("Model calls", pair("model_calls", str), f"large model: {pair('large_model_calls', str)}"),
                ("Escalations", pair("escalations", str), f"verifier runs: {pair('verifier_runs', str)}"),
                (
                    "Correct (of 20)",
                    pair("correct", str),
                    f"fixed baseline: {fixed_correct['v1']} → {fixed_correct['v2']}" if fixed_correct else "",
                ),
            ]
        )
        st.caption(
            f"Original 20 questions only (V1 ran on {artifacts.v1_generated_at(summary)}; the fresh set "
            "did not exist then). The unchanged fixed baseline also moved between the two days, so a "
            "change of one or two correct answers is within run-to-run variation."
        )
        st.altair_chart(
            change_bars(
                [
                    {"name": row["metric"], "value": row["change_pct"]}
                    for row in changes
                    if row["change_pct"] is not None and row["key"] not in ("correct", "failed_calls")
                ],
                "NeuroRoute V2 against V1 · original set",
            ),
            width="stretch",
        )

    # ------------------------------------------------------------------ marks and audit
    st.subheader("Rubric marks and manual audit")
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Raw rubric marks**, frozen before the run and unchanged")
        st.dataframe(
            [
                {"Configuration": r.label, "Correct": f"{r.correct} / {r.attempted}", "No answer": r.failed}
                for r in artifacts.approach_rows(summary, "combined")
            ],
            hide_index=True,
            width="stretch",
        )
    with right:
        st.markdown("**Manual audit findings**, a reading of the answers; no mark was changed")
        st.html(
            '<ul class="nr-why">'
            + "".join(
                f"<li><b>{esc(item['Question'])} · {esc(item['Configuration'])}</b> (rubric: "
                f"{esc(item['Rubric mark'].lower())}). {esc(item['Audit reading'])} "
                f"<i>Effect: {esc(item['Effect'].lower())}.</i></li>"
                for item in artifacts.AUDIT_FINDINGS
            )
            + "</ul>"
        )
    st.caption(
        "Read with the audit, NeuroRoute and fixed large + RAG are level over the 40 questions: 38 of the "
        "other 39 questions each (F09 read as correct, B14 left aside). This shows similar accuracy "
        "at about half the cost on these questions, not that NeuroRoute is more accurate."
    )

    # ------------------------------------------------------------------ routing quality
    routing = artifacts.routing_checks(summary, scope)
    if routing:
        st.subheader("Routing decisions, checked against expectations")

        def score(key: str) -> Tuple[str, str]:
            part = routing.get(key) or {}
            wrong = part.get("wrong") or []
            note = ("off on " + ", ".join(wrong)) if wrong else "no misses"
            return f"{part.get('right', 0)} / {part.get('scored', 0)}", note

        tiles(
            [
                ("Complexity level", *score("level")),
                ("Retrieval decision", *score("retrieval")),
                ("Risk level", *score("risk")),
                ("Calculator", *score("tool")),
                ("Verifier calls", str(routing.get("verifier_runs", 0)), "changed no outcome in this run"),
            ]
        )

    # ------------------------------------------------------------------ limitations
    st.subheader("Limits of this evidence")
    st.html('<ul class="nr-why">' + "".join(f"<li>{esc(text)}</li>" for text in artifacts.LIMITATIONS) + "</ul>")
    if failed:
        with st.expander(f"Runs with no answer ({len(failed)})"):
            st.dataframe(failed, hide_index=True, width="stretch")
    st.caption(
        "Sources: results/v2/summary.json, benchmark_report.md and analyst_notes.md; V1 files in "
        "results/v1_baseline. Every figure on this tab is measured; none is estimated."
    )

    # ------------------------------------------------------------------ replay
    st.subheader("Replay a recorded run")
    st.caption(
        "Pick a question to see NeuroRoute's recorded V2 run in the same execution view as a live "
        "query. No API call is made."
    )
    questions = cached_questions()
    if questions:
        chosen = st.selectbox(
            "Recorded question",
            range(len(questions)),
            format_func=lambda index: questions[index].title[:140],
            key="replay_question",
        )
        run = artifacts.load_recorded_run(questions[chosen])
        if run is not None:
            mark = "✓ correct" if run.correct else "✗ wrong"
            missing = f" · missing: {', '.join(run.facts_missing)}" if run.facts_missing else ""
            st.markdown(
                f"**{run.question.query_id}** · {artifacts.SET_LABELS.get(run.question.set_name, '')} set · "
                f"rubric mark: **{mark}**{as_markdown(missing) if missing else ''}"
            )
            render_result(run.response, recorded=True, scope_name="the sample documents")

    with st.expander("Quick live check (20 queries, makes API calls)"):
        render_quick_check()


# --------------------------------------------------------------------------- #
# Tab 3: self-optimization
# --------------------------------------------------------------------------- #


def render_optimization_tab(enabled: bool) -> None:
    st.markdown(
        "With **Learn from past queries** on (Playground → Advanced configuration), the router records what each route cost "
        "and how it went, as numbers only, and makes small, bounded changes to later routes."
    )
    st.html(
        '<ul class="nr-why">'
        "<li><b>Sets aside a failing model</b> after repeated errors, and tries it again later.</li>"
        "<li><b>Corrects latency estimates</b> from measured call times.</li>"
        "<li><b>May start a kind of query on a neighbouring model</b> when history shows the "
        "first choice keeps escalating, or that a cheaper one copes.</li>"
        "<li><b>Never weakens</b> high-risk handling, mandatory verification, retrieval or budgets.</li>"
        "</ul>"
    )

    st.subheader("This session")
    response: Optional[FinalResponse] = st.session_state.get("response")
    decision = response.feedback if response is not None else None
    if not enabled:
        st.info("Learning from past queries is off (the default). Routes come from the rules alone.")
    elif decision is None:
        st.caption("Run a query with learning on to see whether history changed its route.")
    else:
        badge = ("good", "Feedback changed the route") if decision.influenced else ("", "Rules decided; history checked, no change")
        st.html(f'<span class="nr-badge {badge[0]}">{esc(badge[1])}</span>')
        st.markdown(f"Last query: _{esc(response.query[:160])}_")
        left, right = st.columns(2)

        def describe(choice: Any) -> str:
            model = f"{choice.tier.value} model" if choice.tier else "no model"
            extras = [x for x, on in (("retrieval", choice.retrieval), ("verifier", choice.verifier)) if on]
            return f"{model}" + (f" + {' + '.join(extras)}" if extras else "")

        left.html(
            f'<div class="nr-stage"><div class="n">Rule-based route</div><div class="h">{esc(decision.original.route_name)}</div>'
            f'<div class="d">{esc(describe(decision.original))}</div></div>'
        )
        right.html(
            f'<div class="nr-stage {"good" if decision.influenced else ""}"><div class="n">Route used</div>'
            f'<div class="h">{esc(decision.adjusted.route_name)}</div><div class="d">{esc(describe(decision.adjusted))}</div></div>'
        )
        st.markdown(f"**Reason.** {as_markdown(decision.reason)}")
    if enabled:
        render_history(enabled_here=enabled)
    st.caption(
        "Reliability scores and “accepted” rates are the router's own heuristic check. Only answers "
        "a person marked correct or wrong count as verified."
    )

    st.subheader("Simulation results")
    simulation = cached_simulation()
    if simulation is None:
        st.caption("No simulation saved (results/feedback_sim/simulation.json).")
        return
    st.html(
        '<div class="nr-sim"><b>SIMULATED · NOT LIVE MEASUREMENTS.</b> The real router ran with '
        "simulated models, retrieval and clock; no model provider was called. These numbers show "
        "how the feedback layer behaves in controlled conditions, not what it saves in production.</div>"
    )
    rows = artifacts.simulation_rows(simulation)
    short = {
        "stable": "Stable (control)",
        "outage": "Model outage",
        "slowdown": "Model slowdown",
        "small_drift": "Small model drifts",
        "noisy": "Noisy signals",
        "explore_cost": "Cheaper model (opt-in)",
    }
    for row in rows:
        row["short"] = short.get(row["name"], row["title"])
    left, right = st.columns(2)
    with left:
        st.altair_chart(
            change_bars(
                [{"name": row["short"], "value": row["cost_change_pct"] or 0.0} for row in rows],
                "Simulated cost with feedback vs rules alone",
            ),
            width="stretch",
        )
    with right:
        st.altair_chart(
            change_bars(
                [{"name": row["short"], "value": row["latency_change_pct"] or 0.0} for row in rows],
                "Simulated mean latency with feedback vs rules alone",
            ),
            width="stretch",
        )

    def arrow(pair: Tuple[float, float], digits: int = 1) -> str:
        return f"{pair[0]:.{digits}f} → {pair[1]:.{digits}f}"

    st.dataframe(
        [
            {
                "Scenario": row["short"],
                "Failed calls": arrow(row["failed_calls"]),
                "Escalations": arrow(row["escalations"]),
                "Over latency budget": arrow(row["over_budget"]),
                "Simulated correct (%)": arrow(row["correct_pct"]),
                "Routes changed": f"{row['adjusted_queries']:.1f}",
                "What the scenario does": row["title"] + ". " + row["description"],
            }
            for row in rows
        ],
        hide_index=True,
        width="stretch",
    )
    first = rows[0] if rows else None
    st.caption(
        (f"Means over {first['seeds']} seeds × {first['queries']} queries per scenario; rules alone → with feedback. " if first else "")
        + "“Simulated correct” is the simulator's own ground truth, not a measured accuracy. "
        "Full report: results/feedback_sim/report.md."
    )


# --------------------------------------------------------------------------- #
# Tab 4: models and routes
# --------------------------------------------------------------------------- #


_STEP_NAMES: Dict[NodeType, str] = {
    NodeType.RETRIEVAL: "retrieval",
    NodeType.TOOL: "tool",
    NodeType.MODEL: "model",
    NodeType.VERIFIER: "verifier",
}


def render_models_tab() -> None:
    st.subheader("Model tiers")
    st.dataframe(
        [
            {
                "Tier": tier.value,
                "Model": settings.get_model(tier).model_id,
                "Input $/1M tokens": settings.get_model(tier).input_price_per_m,
                "Output $/1M tokens": settings.get_model(tier).output_price_per_m,
                "Tokens/sec": settings.get_model(tier).tokens_per_second,
                "Est. latency, 300-token answer (ms)": round(
                    settings.get_model(tier).estimate_latency_ms(300)
                ),
            }
            for tier in TIER_ORDER
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(f"Fixed pipeline used for comparison: retrieval + {settings.baseline.tier.value} model.")

    st.subheader("Route templates")
    st.dataframe(
        [
            {
                "Route": template.name.value,
                "Steps": " → ".join(
                    (step.tier.value + " " if step.tier else "")
                    + (step.tool_name or _STEP_NAMES[step.node_type])
                    for step in template.steps
                ),
                "Used for": template.typical_use,
            }
            for template in ROUTE_TEMPLATES.values()
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "The router starts from a template and adapts it to the query, so other "
        "combinations (for example “medium+verifier” after an escalation) also occur."
    )

    st.subheader("Thresholds and budget")
    tiles(
        [
            ("Simple up to", f"{settings.complexity.simple_max:.2f}", "complexity score"),
            ("Moderate up to", f"{settings.complexity.moderate_max:.2f}", "above this is complex"),
            ("Confidence bar", f"{settings.confidence.accept:.2f}", f"{settings.confidence.accept_high_risk:.2f} for high-risk queries"),
            ("Max escalations", str(settings.budget.max_escalations), "per query"),
            ("Cost budget", fmt_cost(settings.budget.max_cost_usd), "per query"),
            ("Latency budget", fmt_latency(settings.budget.max_latency_ms), "per query"),
        ]
    )


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

_WORDMARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 28 28" fill="none">'
    '<path d="M6 14H13.5M13.5 14L22.5 6.5M13.5 14H22.5M13.5 14L22.5 21.5" stroke="#ffffff" '
    'stroke-width="1.6" stroke-linecap="round" opacity=".55"/>'
    '<circle cx="5" cy="14" r="2.5" fill="#ffffff"/>'
    '<circle cx="13.5" cy="14" r="3.2" fill="#ffffff"/>'
    '<circle cx="22.5" cy="6.5" r="2.2" fill="#171717" stroke="#ffffff" stroke-width="1.4"/>'
    '<circle cx="22.5" cy="14" r="2.5" fill="#ffffff"/>'
    '<circle cx="22.5" cy="21.5" r="2.2" fill="#171717" stroke="#ffffff" stroke-width="1.4"/>'
    "</svg>"
)
#: The mark as an image: st.html strips inline SVG elements.
WORDMARK = (
    '<img alt="" width="24" height="24" src="data:image/svg+xml;base64,'
    + base64.b64encode(_WORDMARK_SVG.encode("ascii")).decode("ascii")
    + '">'
)


def render_header() -> None:
    """Wordmark, and whether live inference is available and how much of it is left."""
    allowance = get_guard().allowance(get_session_id())
    usage = settings.usage
    if allowance.live and allowance.can_ask:
        pill, word = "good", "Online"
        left = allowance.session_queries_left
        meta = (
            f"Live inference · {left} of {usage.session_max_queries} questions left this session"
            if left is not None
            else "Live inference"
        )
    elif allowance.live:
        pill, word = "warning", "Online · limit reached"
        meta = "Recorded results and replays still available"
    elif settings.has_groq_key:
        pill, word = "warning", "Paused"
        meta = "Live inference unavailable · recorded results still available"
    else:
        pill, word = "off", "Recorded mode"
        meta = "No provider key · recorded benchmark and replays only"
    st.html(
        '<div class="nr-header"><div class="nr-brand">'
        f'<div class="nr-mark">{WORDMARK}</div>'
        '<div><p class="nr-word">Neuro<span>Route</span></p>'
        '<p class="nr-sub">Intelligent Inference Orchestration</p></div></div>'
        f'<div class="nr-status"><span class="nr-pill {pill}"><i></i>{esc(word)}</span>'
        f'<span class="m">{esc(meta)}</span></div></div>'
    )


render_header()

if not settings.has_groq_key:
    st.info(
        "Live inference is off: no GROQ_API_KEY is configured. The recorded live benchmark, "
        "replays of its runs and the simulation work without one. To run your own questions, "
        "set GROQ_API_KEY (in `.env` locally, or as an environment variable on the server) and "
        "restart the dashboard."
    )

route_tab, benchmark_tab, optimization_tab, models_tab = st.tabs(
    ["Playground", "Competitive benchmark", "Self-optimization", "Models and routes"]
)
with route_tab:
    feedback_choice = render_route_tab()
with benchmark_tab:
    render_benchmark_tab()
with optimization_tab:
    render_optimization_tab(feedback_choice)
with models_tab:
    render_models_tab()
