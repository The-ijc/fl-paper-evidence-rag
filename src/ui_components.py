"""Presentation components for the FL-LLM Gradio research interface."""

from __future__ import annotations

from html import escape
import re
from typing import Any


REASON_LABELS = {
    "hybrid_rank": "Hybrid Rank",
    "hybrid_fill": "Hybrid Fill",
    "entity_coverage": "Entity Coverage",
    "semantic": "Semantic Match",
    "direct_algorithm_source": "Direct Source",
    "diversity_fill": "Diversity Fill",
}

TOPIC_QUERIES = (
    (
        "Personalization",
        "How do personalized federated learning methods balance global and local objectives?",
        "Local objectives, fairness, and client-specific adaptation.",
    ),
    (
        "Model Heterogeneity",
        "What is model-heterogeneous federated learning?",
        "Knowledge transfer across clients with different architectures.",
    ),
    (
        "Federated Foundation Models",
        "How can LoRA be used in federated learning?",
        "Parameter-efficient adaptation of large shared models.",
    ),
)


def _safe(value: Any) -> str:
    return escape(str(value if value is not None else ""), quote=True)


def _text_html(value: Any) -> str:
    return _safe(value).replace("\n", "<br>")


def _summary_html(value: Any, evidence_count: int) -> str:
    escaped = _text_html(value)

    def render_citation(match: re.Match[str]) -> str:
        evidence_number = int(match.group(1))
        if not 1 <= evidence_number <= evidence_count:
            return match.group(0)
        return (
            '<span class="citation-badge" '
            f'title="Evidence {evidence_number:02d}">[E{evidence_number}]</span>'
        )

    return re.sub(r"\[E([1-9]\d*)\]", render_citation, escaped)


def _reason_label(reason: Any) -> str:
    raw = str(reason or "semantic")
    return REASON_LABELS.get(raw, raw.replace("_", " ").title())


def _relevance(source: dict[str, Any]) -> float:
    # Hybrid final scores combine ranking signals. Dense score is the
    # interpretable normalized semantic relevance when it is available.
    raw_score = source.get("dense_score", source.get("score", 0.0))
    try:
        value = float(raw_score) * 100.0
    except (TypeError, ValueError):
        value = 0.0
    return max(0.0, min(value, 100.0))


def render_pipeline(state: str) -> str:
    complete = state == "complete"
    state_class = "pipeline-complete" if complete else "pipeline-processing"
    state_label = "Evidence Ready" if complete else "Searching 100 papers"
    nodes = (
        ("01", "Question"),
        ("02", "Dense + BM25"),
        ("03", "RRF"),
        ("04", "Evidence Ranking"),
        ("05", "Evidence"),
    )
    node_html = "".join(
        f'<div class="pipeline-node" style="--step:{index}">'
        f'<span class="pipeline-index">{number}</span>'
        f'<span class="pipeline-label">{label}</span>'
        "</div>"
        for index, (number, label) in enumerate(nodes)
    )
    return f"""
    <section class="pipeline-shell {state_class}" aria-label="Retrieval processing visualization">
      <div class="pipeline-heading">
        <div>
          <span class="section-kicker">RETRIEVAL PIPELINE</span>
          <h2>{state_label}</h2>
        </div>
        <span class="pipeline-mode">PROCESS VISUALIZATION</span>
      </div>
      <div class="pipeline-track">
        <div class="pipeline-line"><span></span></div>
        {node_html}
      </div>
      <div class="processing-message" aria-live="polite">
        <span>Scanning literature</span>
        <span>Matching methods</span>
        <span>Ranking evidence</span>
      </div>
    </section>
    """


def render_initial(message: str | None = None) -> str:
    notice = ""
    if message:
        notice = (
            '<div class="inline-notice" role="status">'
            '<span class="notice-mark">!</span>'
            f"<span>{_safe(message)}</span></div>"
        )
    cards = "".join(
        f"""
        <button class="topic-card" type="button" data-query="{_safe(query)}">
          <span class="topic-arrow" aria-hidden="true">&nearr;</span>
          <span class="topic-title">{_safe(title)}</span>
          <span class="topic-copy">{_safe(copy)}</span>
        </button>
        """
        for title, query, copy in TOPIC_QUERIES
    )
    return f"""
    <div class="initial-state state-enter">
      {notice}
      <section class="explore-shell">
        <div class="graph-motif" aria-hidden="true">
          <span class="graph-line line-a"></span>
          <span class="graph-line line-b"></span>
          <span class="graph-line line-c"></span>
          <span class="graph-node node-a"></span>
          <span class="graph-node node-b"></span>
          <span class="graph-node node-c"></span>
          <span class="graph-node node-d"></span>
          <span class="graph-node node-e"></span>
        </div>
        <div class="section-heading">
          <div>
            <span class="section-kicker">DISCOVERY PATHS</span>
            <h2>Explore the literature</h2>
          </div>
          <p>Select a topic to place a research question in the command bar.</p>
        </div>
        <div class="topic-grid">{cards}</div>
      </section>
    </div>
    """


def render_processing() -> str:
    return f'<div class="processing-state state-enter">{render_pipeline("processing")}</div>'


def render_evidence_card(source: dict[str, Any], rank: int) -> str:
    title = source.get("title") or source.get("source_file") or "Untitled paper"
    filename = source.get("source_file") or "Source unavailable"
    page = source.get("page", "-")
    reason = _reason_label(source.get("selection_reason"))
    evidence = str(source.get("text") or "No evidence text available.").strip()
    relevance = _relevance(source)
    preview_limit = 560
    preview = evidence if len(evidence) <= preview_limit else evidence[:preview_limit].rstrip() + "..."
    detail = ""
    if len(evidence) > preview_limit:
        detail = f"""
        <details class="evidence-details">
          <summary>
            <span class="label-open">View Full Evidence</span>
            <span class="label-close">Collapse Evidence</span>
            <span class="details-chevron" aria-hidden="true">+</span>
          </summary>
          <div class="full-evidence">{_text_html(evidence)}</div>
        </details>
        """
    return f"""
    <article class="evidence-card reveal-card" style="--delay:{rank * 90}ms">
      <div class="card-accent"></div>
      <div class="rank-marker">{rank:02d}</div>
      <div class="evidence-card-body">
        <div class="evidence-title-row">
          <div>
            <span class="card-eyebrow">PAPER EVIDENCE</span>
            <h3>{_safe(title)}</h3>
          </div>
          <span class="reason-badge">{_safe(reason)}</span>
        </div>
        <div class="metadata-row">
          <span>Page {_safe(page)}</span><i></i>
          <span>{relevance:.1f}% Relevance</span><i></i>
          <span>{_safe(reason)}</span>
        </div>
        <div class="relevance-track" aria-label="{relevance:.1f}% relevance">
          <span class="relevance-fill" style="--relevance:{relevance:.1f}%"></span>
        </div>
        <p class="evidence-snippet">{_text_html(preview)}</p>
        {detail}
        <div class="source-row">
          <span class="source-label">SOURCE PDF</span>
          <span class="source-file">{_safe(filename)}</span>
          <span class="source-page">Page {_safe(page)}</span>
        </div>
      </div>
    </article>
    """


def render_result(
    result: dict[str, Any],
    generation_pending: bool = False,
    generation_error: str | None = None,
) -> str:
    sources = list(result.get("sources") or [])
    sufficient = result.get("evidence_status") == "sufficient"
    status_class = "status-sufficient" if sufficient else "status-insufficient"
    status_title = "Evidence Sufficient" if sufficient else "Insufficient Evidence"
    status_mark = "&#10003;" if sufficient else "!"
    if sufficient:
        status_copy = f"{len(sources)} supporting sources retrieved"
    else:
        status_copy = "The retrieved papers do not provide enough direct support."

    cards = "".join(
        render_evidence_card(source, rank)
        for rank, source in enumerate(sources, start=1)
    )
    if not cards:
        cards = (
            '<div class="no-evidence">No paper evidence was returned for this question.</div>'
        )

    if generation_pending:
        summary_content = """
        <div class="generation-wait" role="status" aria-live="polite">
          <span class="generation-spinner" aria-hidden="true"></span>
          <div>
            <strong>Generating evidence-grounded summary with Qwen2.5 7B...</strong>
            <p>Evidence retrieval is complete. The local generator is now reviewing the sources above.</p>
          </div>
        </div>
        """
    elif generation_error:
        summary_content = f"""
        <div class="generation-error" role="alert">
          <span class="summary-empty-mark">!</span>
          <div>
            <strong>Local generator unavailable.</strong>
            <p>{_safe(generation_error)}</p>
          </div>
        </div>
        """
    elif sufficient:
        summary_body = _summary_html(
            result.get("answer") or "No summary was returned.",
            len(sources),
        )
        summary_content = f'<div class="summary-body">{summary_body}</div>'
    else:
        summary_content = """
        <div class="summary-empty">
          <span class="summary-empty-mark">!</span>
          <div>
            <strong>No research summary generated.</strong>
            <p>Evidence is related but not sufficiently direct for a reliable local summary.</p>
          </div>
        </div>
        """

    return f"""
    <div class="result-shell state-enter" data-result-state="{'sufficient' if sufficient else 'insufficient'}">
      {render_pipeline("complete")}
      <section class="status-bar {status_class}">
        <span class="status-icon" aria-hidden="true">{status_mark}</span>
        <div>
          <span class="status-label">EVIDENCE STATUS</span>
          <h2>{status_title}</h2>
          <p>{_safe(status_copy)}</p>
        </div>
      </section>

      <section class="evidence-section">
        <div class="section-heading evidence-heading">
          <div>
            <span class="section-kicker">PRIMARY OUTPUT</span>
            <h2>Retrieved Evidence</h2>
            <p>Paper-grounded evidence retrieved for this question.</p>
          </div>
          <span class="source-count">{len(sources)} source{'s' if len(sources) != 1 else ''}</span>
        </div>
        <div class="evidence-list">{cards}</div>
      </section>

      <section class="summary-section scroll-reveal">
        <div class="section-heading summary-heading">
          <div>
            <span class="section-kicker">EVIDENCE-DERIVED OUTPUT</span>
            <h2>{'Generating Research Summary' if generation_pending else 'Experimental Research Summary'}</h2>
            <p>{'Evidence is ready while the local model generates.' if generation_pending else 'Generated from the retrieved evidence above.'}</p>
          </div>
          <span class="experimental-badge">EXPERIMENTAL</span>
        </div>
        <div class="summary-card">{summary_content}</div>
        <p class="trust-note">Verify important claims against the paper evidence above.</p>
      </section>
    </div>
    """


def render_error(
    title: str = "Unable to retrieve evidence.",
    message: str = (
        "Something went wrong while processing this question. "
        "Review the question and try again."
    ),
) -> str:
    return f"""
    <div class="error-state state-enter" role="alert">
      <div class="error-mark">!</div>
      <span class="section-kicker">RETRIEVAL UNAVAILABLE</span>
      <h2>{_safe(title)}</h2>
      <p>{_safe(message)}</p>
    </div>
    """


BACKGROUND_HTML = """
<div class="ambient-background" aria-hidden="true">
  <div class="technical-grid"></div>
  <div class="aurora-layer"></div>
  <div class="noise-layer"></div>
</div>
"""


HEADER_HTML = """
<header class="product-header">
  <a class="brand-lockup" href="#top" aria-label="FL-LLM home">
    <span class="brand-symbol"><i></i></span>
    <span>FL&ndash;LLM</span>
  </a>
  <div class="header-meta">
    <span><b></b>100 Papers</span>
    <span class="generator-meta">Qwen2.5 7B &middot; Local</span>
    <span class="prototype-meta">Research Prototype</span>
  </div>
</header>
"""


HERO_HTML = """
<section class="hero" id="top">
  <div class="hero-parallax">
    <div class="hero-kicker hero-enter enter-1"><span></span>FEDERATED LEARNING INTELLIGENCE</div>
    <h1 class="hero-enter enter-2">FL<span>&ndash;</span>LLM</h1>
    <p class="hero-subtitle hero-enter enter-3">Evidence-First Research Assistant<br>for Federated Learning Papers</p>
    <p class="hero-manifesto hero-enter enter-4">Search the literature. Inspect the evidence. Trace every claim.</p>
    <div class="stats-grid hero-enter enter-5" aria-label="Knowledge base statistics">
      <div class="stat"><strong data-count="100">100</strong><span>Papers</span></div>
      <div class="stat"><strong data-count="20">20</strong><span>Research Topics</span></div>
      <div class="stat"><strong data-count="7000" data-display="7K">7K</strong><span>Evidence Chunks</span></div>
      <div class="stat"><strong>Hybrid</strong><span>Retrieval</span></div>
    </div>
  </div>
</section>
"""


FOOTER_HTML = """
<footer class="product-footer">
  <div><strong>FL&ndash;LLM</strong><span>Evidence-first Federated Learning Research Prototype</span></div>
  <p>100 Papers &middot; 20 Topics &middot; Hybrid Retrieval</p>
  <small>Experimental summaries should be verified against paper evidence.</small>
</footer>
"""


APP_CSS = r"""
/* Variables */
:root {
  --bg: #050812;
  --surface: rgba(13, 19, 36, 0.76);
  --surface-2: rgba(17, 25, 45, 0.88);
  --border: rgba(151, 171, 214, 0.16);
  --text: #edf3ff;
  --muted: #94a3bf;
  --accent: #63a7ff;
  --accent-2: #9b7cff;
  --cyan: #56d8e8;
  --success: #55d6ad;
  --warning: #e9b866;
  --danger: #ef8c8c;
  --shadow: 0 24px 80px rgba(0, 0, 0, 0.38);
  --content: 1180px;
}

/* Page */
html { scroll-behavior: smooth; background: var(--bg); }
body {
  margin: 0;
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  letter-spacing: 0 !important;
}
.gradio-container {
  width: 100% !important;
  max-width: none !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 24px !important;
  overflow: hidden !important;
  background: transparent !important;
  color: var(--text) !important;
}
.gradio-container .contain { max-width: none !important; }
footer:not(.product-footer) { display: none !important; }
.app-shell { position: relative; z-index: 2; }
.main-column {
  width: min(var(--content), 100%);
  margin: 0 auto;
  gap: 0 !important;
}

/* Background */
.ambient-background { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: 0; background: var(--bg); }
.technical-grid {
  position: absolute; inset: 0;
  background-image: linear-gradient(rgba(111, 141, 195, .035) 1px, transparent 1px), linear-gradient(90deg, rgba(111, 141, 195, .035) 1px, transparent 1px);
  background-size: 54px 54px;
  mask-image: linear-gradient(to bottom, black 0%, rgba(0,0,0,.45) 66%, transparent 100%);
}
.aurora-layer {
  position: absolute; inset: -28%;
  background:
    radial-gradient(ellipse at 18% 24%, rgba(40, 116, 255, .28), transparent 31%),
    radial-gradient(ellipse at 73% 18%, rgba(132, 72, 246, .22), transparent 29%),
    radial-gradient(ellipse at 57% 67%, rgba(24, 173, 190, .12), transparent 34%);
  filter: blur(42px);
  opacity: .84;
  animation: auroraDrift 24s ease-in-out infinite alternate;
}
.noise-layer {
  position: absolute; inset: 0; opacity: .025;
  background-image: repeating-radial-gradient(circle at 20% 30%, rgba(255,255,255,.8) 0 .45px, transparent .6px 4px);
  background-size: 9px 9px;
}

/* Header */
.product-header {
  position: relative; z-index: 10;
  width: min(var(--content), 100%); height: 74px; margin: 0 auto;
  display: flex; align-items: center; justify-content: space-between;
  border-bottom: 1px solid rgba(163, 183, 224, .1);
}
.brand-lockup { display: inline-flex; align-items: center; gap: 11px; color: var(--text) !important; text-decoration: none !important; font-size: 16px; font-weight: 720; }
.brand-symbol { width: 25px; height: 25px; display: grid; place-items: center; border: 1px solid rgba(105, 179, 255, .52); transform: rotate(45deg); box-shadow: 0 0 24px rgba(78, 155, 255, .22); }
.brand-symbol i { display: block; width: 7px; height: 7px; background: linear-gradient(135deg, var(--cyan), var(--accent-2)); }
.header-meta { display: flex; align-items: center; gap: 24px; color: var(--muted); font-size: 12px; text-transform: uppercase; }
.header-meta span { display: inline-flex; align-items: center; gap: 8px; }
.header-meta b { width: 6px; height: 6px; background: var(--success); border-radius: 50%; box-shadow: 0 0 12px rgba(85,214,173,.75); }

/* Hero */
.hero { position: relative; padding: 58px 0 30px; text-align: center; }
.hero-parallax { will-change: transform; }
.hero-kicker { display: inline-flex; align-items: center; gap: 9px; color: #a7badb; font-size: 11px; font-weight: 720; letter-spacing: 2.2px !important; }
.hero-kicker span { width: 24px; height: 1px; background: linear-gradient(90deg, var(--cyan), transparent); }
.hero h1 { margin: 12px 0 5px; color: var(--text); font-size: 76px; line-height: .98; font-weight: 790; letter-spacing: 0 !important; text-shadow: 0 4px 45px rgba(93,143,255,.18); }
.hero h1 span { color: #78b9ff; }
.hero-subtitle { margin: 16px auto 0; color: #d4def1; font-size: 22px; line-height: 1.38; font-weight: 520; }
.hero-manifesto { margin: 14px 0 0; color: var(--muted); font-size: 14px; }
.stats-grid { width: min(720px, 100%); margin: 32px auto 0; display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid rgba(156,178,220,.12); background: rgba(9,14,27,.44); backdrop-filter: blur(16px); border-radius: 8px; overflow: hidden; }
.stat { min-height: 74px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px; border-right: 1px solid rgba(156,178,220,.1); }
.stat:last-child { border-right: 0; }
.stat strong { color: #eaf3ff; font-size: 23px; line-height: 1; font-variant-numeric: tabular-nums; }
.stat span { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px !important; }
.hero-enter { opacity: 0; filter: blur(8px); transform: translateY(14px); animation: heroReveal 650ms cubic-bezier(.2,.75,.25,1) forwards; }
.enter-1 { animation-delay: 80ms; } .enter-2 { animation-delay: 160ms; } .enter-3 { animation-delay: 240ms; } .enter-4 { animation-delay: 320ms; } .enter-5 { animation-delay: 410ms; }

/* Search */
#search-shell {
  position: relative; z-index: 5; margin: 0 auto 20px !important; padding: 1px !important;
  border: 0 !important; border-radius: 22px !important; overflow: hidden;
  background: linear-gradient(120deg, rgba(96,183,255,.62), rgba(145,104,255,.36), rgba(82,217,211,.34));
  box-shadow: 0 25px 78px rgba(0,0,0,.38), 0 0 50px rgba(65,121,255,.08);
  transition: box-shadow 220ms ease, transform 220ms ease;
}
#search-shell::after { content: ""; position: absolute; inset: 1px; z-index: 0; border-radius: 21px; background: radial-gradient(420px circle at var(--mx, 50%) var(--my, 50%), rgba(104,173,255,.17), transparent 58%), rgba(8,13,26,.88); backdrop-filter: blur(24px); pointer-events: none; }
#search-shell:focus-within { box-shadow: 0 28px 90px rgba(0,0,0,.45), 0 0 58px rgba(72,145,255,.16); }
#search-shell > * { position: relative; z-index: 1; }
#search-shell > #search-shell { width: 100% !important; max-width: none !important; margin: 0 !important; padding: 0 !important; border: 0 !important; border-radius: inherit !important; background: transparent !important; box-shadow: none !important; overflow: visible !important; }
#search-shell > #search-shell::after { display: none !important; }
#search-shell > #search-shell > .styler { width: 100% !important; max-width: none !important; flex: 1 1 auto !important; margin: 0 !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }
#search-shell .form { width: 100% !important; max-width: none !important; margin: 0 !important; padding: 0 !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }
#search-shell .search-inner { width: 100% !important; max-width: none !important; padding: 18px 18px 8px !important; gap: 12px !important; display: flex !important; flex-flow: row nowrap !important; align-items: center !important; background: transparent !important; }
#search-shell .search-inner > *:first-child { flex: 1 1 auto !important; min-width: 0 !important; }
#research-query { width: 100% !important; flex: 1 1 auto !important; min-width: 0 !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }
#research-query > label, #research-query .container, #research-query .wrap, #research-query .block, #research-query textarea { background: transparent !important; border: 0 !important; box-shadow: none !important; }
#research-query textarea { min-height: 64px !important; padding: 17px 18px !important; color: var(--text) !important; font-size: 17px !important; line-height: 1.45 !important; resize: none !important; }
#research-query textarea::placeholder { color: #6f7f9d !important; }
#search-button { align-self: center; flex: 0 0 184px !important; width: 184px !important; max-width: 184px !important; min-width: 184px !important; height: 54px !important; border: 1px solid rgba(151,199,255,.35) !important; border-radius: 8px !important; background: linear-gradient(115deg, #377fe7, #7457dc) !important; color: #f4f8ff !important; font-size: 14px !important; font-weight: 700 !important; box-shadow: 0 12px 28px rgba(54,105,223,.27), inset 0 1px 0 rgba(255,255,255,.18) !important; transition: transform 180ms ease, box-shadow 180ms ease !important; }
#search-button:hover { transform: translateY(-2px); box-shadow: 0 15px 35px rgba(62,117,237,.36), inset 0 1px 0 rgba(255,255,255,.22) !important; }
#search-button:active { transform: translateY(0); }
#search-button[disabled] { opacity: .72; cursor: wait; transform: none; }
#search-button.client-pending { font-size: 0 !important; }
#search-button.client-pending::after { content: "Searching..."; font-size: 14px; }
#search-button.client-pending:not(:disabled) { font-size: 14px !important; }
#search-button.client-pending:not(:disabled)::after { display: none; }
#search-shell .search-footer { width: 100% !important; max-width: none !important; padding: 0 18px 16px !important; display: flex !important; flex-flow: row nowrap !important; align-items: center !important; background: transparent !important; }
.depth-control { flex: 0 0 auto !important; min-width: 210px !important; border: 0 !important; background: transparent !important; padding: 0 !important; }
.depth-control > label > span { color: var(--muted) !important; font-size: 10px !important; text-transform: uppercase; }
.depth-control .wrap { background: rgba(255,255,255,.035) !important; border: 1px solid var(--border) !important; border-radius: 7px !important; }
.depth-control label { color: #bfcae0 !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }
.depth-control label:hover { background: rgba(118,160,231,.08) !important; }
.depth-control input { accent-color: #5d9df4; }
#clear-button { max-width: 84px !important; min-width: 84px !important; border-radius: 7px !important; background: transparent !important; border: 1px solid var(--border) !important; color: var(--muted) !important; }
.empty-shake { animation: subtleShake 280ms ease; }

/* Chips */
.try-row { margin: 5px 0 34px !important; align-items: center !important; gap: 8px !important; flex-wrap: wrap !important; }
.try-label { flex: 0 0 auto !important; min-width: 72px !important; color: #7f90ad; font-size: 11px; text-transform: uppercase; letter-spacing: 1.2px !important; }
.query-chip { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; padding: 7px 11px !important; border: 1px solid rgba(145,169,214,.13) !important; border-radius: 999px !important; background: rgba(12,19,35,.52) !important; color: #9facc3 !important; font-size: 11px !important; font-weight: 530 !important; box-shadow: none !important; transition: transform 180ms ease, border-color 180ms ease, color 180ms ease !important; }
.query-chip:hover { transform: translateY(-2px); color: #dbe7fb !important; border-color: rgba(102,170,255,.35) !important; }

/* Shared sections */
#research-output { width: 100%; }
.section-kicker { display: block; margin-bottom: 7px; color: #7caaf1; font-size: 10px; font-weight: 760; letter-spacing: 1.6px !important; }
.section-heading { display: flex; align-items: flex-end; justify-content: space-between; gap: 30px; margin-bottom: 20px; }
.section-heading h2, .pipeline-heading h2, .status-bar h2, .error-state h2 { margin: 0; color: var(--text); font-size: 24px; line-height: 1.2; letter-spacing: 0 !important; }
.section-heading p { max-width: 430px; margin: 0; color: var(--muted); font-size: 13px; line-height: 1.55; }
.state-enter { animation: stateReveal 500ms ease both; }
.inline-notice { display: flex; align-items: center; gap: 10px; margin: 0 0 14px; padding: 12px 15px; border: 1px solid rgba(233,184,102,.28); border-radius: 8px; background: rgba(95,69,27,.18); color: #efc77f; font-size: 13px; }
.notice-mark { width: 22px; height: 22px; display: grid; place-items: center; border: 1px solid currentColor; border-radius: 50%; font-weight: 800; }

/* Empty state */
.explore-shell { position: relative; padding: 34px; border: 1px solid rgba(149,170,210,.11); border-radius: 8px; background: linear-gradient(145deg, rgba(12,18,34,.6), rgba(9,14,27,.4)); overflow: hidden; }
.topic-grid { position: relative; z-index: 2; display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.topic-card { position: relative; min-height: 138px; padding: 22px; display: flex; flex-direction: column; align-items: flex-start; text-align: left; border: 1px solid rgba(155,179,223,.13); border-radius: 8px; background: rgba(15,23,42,.68); color: var(--text); cursor: pointer; box-shadow: inset 0 1px 0 rgba(255,255,255,.025); transition: transform 200ms ease, border-color 200ms ease, background 200ms ease; }
.topic-card:hover { transform: translateY(-3px); border-color: rgba(99,167,255,.37); background: rgba(18,28,50,.82); }
.topic-arrow { position: absolute; top: 16px; right: 18px; color: #7384a3; font-size: 16px; }
.topic-title { margin-top: 18px; color: #e5edfa; font-size: 15px; font-weight: 680; }
.topic-copy { margin-top: 9px; color: var(--muted); font-size: 12px; line-height: 1.5; }
.graph-motif { position: absolute; inset: 0; opacity: .34; pointer-events: none; }
.graph-node { position: absolute; width: 5px; height: 5px; border: 1px solid rgba(91,182,232,.7); border-radius: 50%; box-shadow: 0 0 15px rgba(86,216,232,.24); animation: nodeFloat 7s ease-in-out infinite alternate; }
.node-a { left: 8%; top: 26%; } .node-b { left: 32%; top: 14%; animation-delay: -2s; } .node-c { right: 28%; top: 28%; animation-delay: -4s; } .node-d { right: 8%; top: 13%; animation-delay: -1s; } .node-e { left: 53%; bottom: 12%; animation-delay: -3s; }
.graph-line { position: absolute; height: 1px; transform-origin: left center; background: linear-gradient(90deg, transparent, rgba(93,145,212,.18), transparent); }
.line-a { width: 38%; left: 7%; top: 29%; transform: rotate(-5deg); } .line-b { width: 43%; left: 31%; top: 18%; transform: rotate(12deg); } .line-c { width: 35%; right: 6%; top: 26%; transform: rotate(-18deg); }

/* Pipeline */
.pipeline-shell { margin: 8px 0 28px; padding: 25px 27px 23px; border: 1px solid rgba(132,160,213,.14); border-radius: 8px; background: rgba(8,14,27,.72); box-shadow: var(--shadow); overflow: hidden; }
.pipeline-heading { display: flex; align-items: center; justify-content: space-between; gap: 20px; }
.pipeline-mode { padding: 6px 9px; border: 1px solid rgba(125,155,205,.16); border-radius: 5px; color: #8ea0bc !important; font-size: 9px; letter-spacing: 1px !important; }
.pipeline-track { position: relative; display: grid; grid-template-columns: repeat(5, 1fr); margin-top: 24px; }
.pipeline-line { position: absolute; left: 8%; right: 8%; top: 16px; height: 1px; overflow: hidden; background: rgba(116,145,196,.18); }
.pipeline-line span { display: block; width: 25%; height: 100%; background: linear-gradient(90deg, transparent, var(--cyan), var(--accent-2), transparent); filter: drop-shadow(0 0 5px var(--accent)); }
.pipeline-processing .pipeline-line span { animation: flowLine 2.6s linear infinite; }
.pipeline-complete .pipeline-line span { width: 100%; background: linear-gradient(90deg, var(--accent), var(--cyan), var(--success)); animation: completeLine 650ms ease both; }
.pipeline-node { position: relative; z-index: 2; display: flex; flex-direction: column; align-items: center; gap: 9px; color: #71809a; }
.pipeline-index { width: 32px; height: 32px; display: grid; place-items: center; border: 1px solid rgba(125,154,207,.2); border-radius: 50%; background: #0b1222; font-size: 9px; font-weight: 760; }
.pipeline-label { color: inherit !important; font-size: 11px; text-align: center; }
.pipeline-processing .pipeline-node { animation: pipelinePulse 2.6s ease-in-out infinite; animation-delay: calc(var(--step) * 320ms); }
.pipeline-complete .pipeline-node { color: #b9c9e3; animation: nodeComplete 380ms ease both; animation-delay: calc(var(--step) * 70ms); }
.pipeline-complete .pipeline-index { color: var(--success) !important; border-color: rgba(85,214,173,.55); box-shadow: 0 0 18px rgba(85,214,173,.16); }
.processing-message { position: relative; height: 18px; margin-top: 17px; overflow: hidden; text-align: center; color: var(--muted); font-size: 11px; }
.processing-message span { position: absolute; inset: 0; opacity: 0; animation: processingCopy 4.8s infinite; }
.processing-message span:nth-child(2) { animation-delay: 1.6s; } .processing-message span:nth-child(3) { animation-delay: 3.2s; }
.pipeline-complete .processing-message { display: none; }

/* Status */
.status-bar { display: flex; align-items: center; gap: 18px; margin-bottom: 34px; padding: 20px 23px; border: 1px solid; border-radius: 8px; animation: statusReveal 520ms ease both; }
.status-icon { flex: 0 0 auto; width: 42px; height: 42px; display: grid; place-items: center; border: 1px solid currentColor; border-radius: 50%; font-size: 18px; font-weight: 800; }
.status-label { font-size: 9px; font-weight: 760; letter-spacing: 1.4px !important; }
.status-bar h2 { margin-top: 2px; font-size: 20px; }
.status-bar p { margin: 4px 0 0; color: #aebbd0; font-size: 12px; }
.status-sufficient { color: var(--success); border-color: rgba(85,214,173,.28); background: linear-gradient(90deg, rgba(31,100,82,.23), rgba(13,31,37,.54)); box-shadow: 0 0 38px rgba(85,214,173,.07); }
.status-insufficient { color: var(--warning); border-color: rgba(233,184,102,.3); background: linear-gradient(90deg, rgba(102,71,24,.24), rgba(33,27,22,.56)); box-shadow: 0 0 38px rgba(233,184,102,.06); }
.status-sufficient .status-icon, .status-sufficient .status-label { color: var(--success) !important; }
.status-insufficient .status-icon, .status-insufficient .status-label { color: var(--warning) !important; }

/* Evidence */
.evidence-section { margin-bottom: 42px; }
.source-count { flex: 0 0 auto; padding: 7px 10px; border: 1px solid rgba(102,173,255,.22); border-radius: 6px; background: rgba(62,118,195,.1); color: #a9c9f4; font-size: 11px; }
.evidence-heading p, .summary-heading p { margin-top: 6px; }
.evidence-list { display: grid; gap: 14px; }
.evidence-card { position: relative; display: grid; grid-template-columns: 68px 1fr; border: 1px solid rgba(148,172,218,.16); border-radius: 20px; background: linear-gradient(145deg, rgba(16,24,44,.9), rgba(9,15,29,.83)); box-shadow: 0 16px 48px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.025); overflow: hidden; opacity: 0; transform: translateY(18px); filter: blur(5px); animation: cardReveal 560ms ease forwards; animation-delay: var(--delay); transition: transform 220ms ease, border-color 220ms ease, box-shadow 220ms ease; }
.evidence-card:hover { transform: translateY(-3px); border-color: rgba(105,170,255,.38); box-shadow: 0 22px 60px rgba(0,0,0,.31), 0 0 28px rgba(69,129,226,.07); }
.card-accent { position: absolute; inset: 0 0 auto; height: 1px; background: linear-gradient(90deg, transparent, rgba(91,177,255,.7), rgba(153,109,255,.5), transparent); opacity: .7; }
.rank-marker { display: flex; align-items: flex-start; justify-content: center; padding-top: 27px; border-right: 1px solid rgba(147,171,215,.1); color: transparent; background: linear-gradient(180deg, #74bdff, #9a7fff); background-clip: text; font-size: 21px; font-weight: 800; }
.evidence-card-body { min-width: 0; padding: 25px 27px 20px; }
.evidence-title-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 20px; }
.card-eyebrow { display: block; margin-bottom: 6px; color: #6f85a8; font-size: 9px; font-weight: 760; letter-spacing: 1.4px !important; }
.evidence-title-row h3 { max-width: 790px; margin: 0; color: #e9f0fc; font-size: 17px; line-height: 1.38; font-weight: 670; overflow-wrap: anywhere; }
.reason-badge { flex: 0 0 auto; padding: 6px 8px; border: 1px solid rgba(120,166,230,.22); border-radius: 5px; background: rgba(56,105,176,.1); color: #9ec5ef; font-size: 9px; font-weight: 700; text-transform: uppercase; }
.metadata-row { display: flex; align-items: center; flex-wrap: wrap; gap: 9px; margin-top: 12px; color: #8f9db4; font-size: 11px; }
.metadata-row span { color: #8f9db4 !important; }
.metadata-row i { width: 3px; height: 3px; border-radius: 50%; background: #4f607c; }
.relevance-track { position: relative; height: 2px; margin: 17px 0 18px; background: rgba(115,143,193,.13); overflow: visible; }
.relevance-fill { display: block; width: 0; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); box-shadow: 0 0 10px rgba(105,144,255,.5); animation: relevanceGrow 720ms ease-out forwards; animation-delay: calc(var(--delay) + 180ms); }
.evidence-snippet, .full-evidence { margin: 0; color: #b9c5d8; font-size: 13px; line-height: 1.72; overflow-wrap: anywhere; }
.evidence-details { margin-top: 13px; }
.evidence-details summary { width: fit-content; display: flex; align-items: center; gap: 8px; list-style: none; color: #8cbcff; font-size: 11px; font-weight: 650; cursor: pointer; user-select: none; }
.evidence-details summary span { color: #8cbcff !important; }
.evidence-details summary::-webkit-details-marker { display: none; }
.label-close { display: none; }
.evidence-details[open] .label-open { display: none; }
.evidence-details[open] .label-close { display: inline; }
.details-chevron { transition: transform 220ms ease; }
.evidence-details[open] .details-chevron { transform: rotate(45deg); }
.full-evidence { margin-top: 14px; padding: 16px 18px; border-left: 2px solid rgba(99,167,255,.3); background: rgba(4,8,17,.32); animation: detailsReveal 260ms ease both; }
.source-row { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 11px; margin-top: 20px; padding-top: 14px; border-top: 1px solid rgba(142,165,207,.09); color: #71809a; font-size: 10px; }
.source-label { color: #7f90ac !important; font-weight: 760; letter-spacing: 1px !important; }
.source-file { min-width: 0; overflow: hidden; color: #8796af !important; text-overflow: ellipsis; white-space: nowrap; }
.source-page { color: #9aa8bf !important; }
.no-evidence { padding: 28px; border: 1px solid var(--border); border-radius: 8px; color: var(--muted); text-align: center; }

/* Summary */
.summary-section { margin: 0 auto 52px; }
.experimental-badge { padding: 6px 9px; border: 1px solid rgba(158,131,229,.24); border-radius: 5px; color: #ad9be4; font-size: 9px; font-weight: 760; letter-spacing: 1px !important; }
.summary-card { padding: 25px 27px; border: 1px solid rgba(142,161,199,.12); border-radius: 8px; background: rgba(12,18,32,.64); box-shadow: 0 15px 45px rgba(0,0,0,.18); }
.summary-body { color: #c4cede; font-size: 14px; line-height: 1.75; overflow-wrap: anywhere; }
.citation-badge { display: inline-flex; align-items: center; margin: 0 2px; padding: 1px 5px; border: 1px solid rgba(118,161,242,.32); border-radius: 4px; background: linear-gradient(120deg, rgba(57,125,220,.18), rgba(122,82,211,.16)); color: #a9caff !important; font-size: .82em; font-weight: 720; line-height: 1.45; vertical-align: .08em; white-space: nowrap; }
.summary-empty { display: flex; align-items: center; gap: 15px; color: var(--warning); }
.summary-empty-mark { width: 34px; height: 34px; display: grid; place-items: center; border: 1px solid currentColor; border-radius: 50%; font-weight: 800; }
.summary-empty strong { color: #e9c98f; font-size: 14px; }
.summary-empty p { margin: 5px 0 0; color: #a99b84; font-size: 12px; }
.generation-wait, .generation-error { display: flex; align-items: center; gap: 15px; }
.generation-wait strong, .generation-error strong { color: #dfe9fa; font-size: 14px; }
.generation-wait p, .generation-error p { margin: 5px 0 0; color: #8f9db5; font-size: 12px; }
.generation-spinner { flex: 0 0 auto; width: 28px; height: 28px; border: 2px solid rgba(99,167,255,.18); border-top-color: var(--accent); border-radius: 50%; animation: generatorSpin 850ms linear infinite; }
.generation-error { color: var(--danger); }
.trust-note { margin: 11px 2px 0; color: #687792; font-size: 10px; }
.scroll-reveal { animation: summaryReveal 620ms ease 380ms both; }

/* Error */
.error-state { margin: 8px 0 36px; padding: 38px; border: 1px solid rgba(239,140,140,.23); border-radius: 8px; background: rgba(70,32,37,.22); text-align: center; }
.error-mark { width: 42px; height: 42px; margin: 0 auto 15px; display: grid; place-items: center; border: 1px solid rgba(239,140,140,.6); border-radius: 50%; color: #efaaaa; font-weight: 800; }
.error-state p { margin: 9px auto 0; max-width: 470px; color: #ad9aa3; font-size: 13px; }

/* Footer */
.product-footer { width: min(var(--content), 100%); margin: 38px auto 0; padding: 30px 0 38px; display: grid; grid-template-columns: 1fr auto; gap: 7px 25px; border-top: 1px solid rgba(145,166,205,.1); color: #71809a !important; }
.product-footer div { display: flex; align-items: baseline; gap: 14px; }
.product-footer strong { color: #a9b9d3 !important; font-size: 13px; }
.product-footer span, .product-footer p, .product-footer small { font-size: 10px; }
.product-footer span, .product-footer p, .product-footer small { color: #71809a !important; }
.product-footer p { margin: 0; text-align: right; }
.product-footer small { grid-column: 1 / -1; }

/* Animations */
@keyframes heroReveal { to { opacity: 1; filter: blur(0); transform: translateY(0); } }
@keyframes stateReveal { from { opacity: 0; transform: translateY(12px); filter: blur(4px); } to { opacity: 1; transform: none; filter: none; } }
@keyframes auroraDrift { 0% { transform: translate3d(-1%,0,0) rotate(-2deg) scale(1); } 55% { transform: translate3d(2%,1%,0) rotate(1deg) scale(1.04); } 100% { transform: translate3d(0,-2%,0) rotate(3deg) scale(1.02); } }
@keyframes nodeFloat { to { transform: translate3d(2px,-4px,0); opacity: .72; } }
@keyframes flowLine { from { transform: translateX(-110%); } to { transform: translateX(410%); } }
@keyframes completeLine { from { width: 0; } to { width: 100%; } }
@keyframes pipelinePulse { 0%,100% { color: #71809a; } 35% { color: #c5d7f1; } }
@keyframes nodeComplete { from { opacity: .35; transform: translateY(4px); } to { opacity: 1; transform: none; } }
@keyframes processingCopy { 0%,28% { opacity: 1; transform: translateY(0); } 33%,100% { opacity: 0; transform: translateY(-5px); } }
@keyframes statusReveal { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: none; } }
@keyframes cardReveal { to { opacity: 1; transform: none; filter: blur(0); } }
@keyframes relevanceGrow { from { width: 0; } to { width: var(--relevance); } }
@keyframes detailsReveal { from { opacity: 0; transform: translateY(-4px); } to { opacity: 1; transform: none; } }
@keyframes summaryReveal { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes subtleShake { 0%,100% { transform: translateX(0); } 35% { transform: translateX(-3px); } 70% { transform: translateX(3px); } }
@keyframes generatorSpin { to { transform: rotate(360deg); } }

/* Responsive */
@media (max-width: 900px) {
  .gradio-container { padding: 0 18px !important; }
  .hero { padding-top: 44px; }
  .hero h1 { font-size: 62px; }
  #search-shell .search-inner { flex-flow: column nowrap !important; }
  #search-button { flex: 0 0 54px !important; width: 100% !important; max-width: none !important; }
  .topic-grid { grid-template-columns: 1fr; }
  .pipeline-track { grid-template-columns: 1fr; gap: 12px; margin-top: 20px; }
  .pipeline-line { left: 16px; right: auto; top: 16px; bottom: 16px; width: 1px; height: auto; }
  .pipeline-line span { width: 100%; height: 25%; }
  .pipeline-processing .pipeline-line span { animation: flowLineVertical 2.6s linear infinite; }
  .pipeline-complete .pipeline-line span { width: 100%; height: 100%; animation: completeLineVertical 650ms ease both; }
  .pipeline-node { flex-direction: row; justify-content: flex-start; }
  .pipeline-label { text-align: left; }
  @keyframes flowLineVertical { from { transform: translateY(-110%); } to { transform: translateY(410%); } }
  @keyframes completeLineVertical { from { height: 0; } to { height: 100%; } }
}
@media (max-width: 650px) {
  .gradio-container { padding: 0 13px !important; }
  .product-header { height: 62px; }
  .header-meta { gap: 0; font-size: 10px; white-space: nowrap; }
  .header-meta > span:first-child { display: none; }
  .header-meta .prototype-meta { display: none; }
  .hero { padding: 38px 0 24px; }
  .hero h1 { font-size: 52px; }
  .hero-subtitle { font-size: 17px; }
  .hero-manifesto { font-size: 12px; }
  .stats-grid { grid-template-columns: repeat(2, 1fr); }
  .stat:nth-child(2) { border-right: 0; }
  .stat:nth-child(-n+2) { border-bottom: 1px solid rgba(156,178,220,.1); }
  #search-shell { border-radius: 16px !important; }
  #search-shell::after { border-radius: 15px; background: rgba(8,13,26,.9); }
  #search-shell .search-inner { padding: 10px 10px 4px !important; }
  #research-query textarea { padding: 13px 11px !important; font-size: 15px !important; }
  #search-shell .search-footer { padding: 0 10px 10px !important; flex-wrap: wrap !important; }
  .depth-control { min-width: 100% !important; }
  #clear-button { width: 100% !important; max-width: none !important; }
  .try-row { margin-bottom: 26px !important; }
  .try-label { width: 100%; }
  .explore-shell, .pipeline-shell { padding: 22px 18px; }
  .section-heading, .pipeline-heading, .evidence-title-row { align-items: flex-start; flex-direction: column; gap: 12px; }
  .pipeline-mode { display: none; }
  .evidence-card { grid-template-columns: 46px 1fr; border-radius: 14px; }
  .evidence-card-body { padding: 20px 17px 17px; }
  .rank-marker { padding-top: 22px; font-size: 16px; }
  .reason-badge { align-self: flex-start; }
  .source-row { grid-template-columns: 1fr auto; }
  .source-label { grid-column: 1 / -1; }
  .summary-card { padding: 20px 18px; }
  .product-footer { grid-template-columns: 1fr; }
  .product-footer div { flex-direction: column; gap: 3px; }
  .product-footer p { text-align: left; }
}

/* Reduced Motion */
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; }
  .hero-enter, .evidence-card, .scroll-reveal { opacity: 1 !important; transform: none !important; filter: none !important; }
  .relevance-fill { width: var(--relevance) !important; }
  .aurora-layer { transform: none !important; }
}
"""


APP_JS = r"""
() => {
  if (window.__flLlmUiReady) return;
  window.__flLlmUiReady = true;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const setQuery = (query) => {
    const textarea = document.querySelector('#research-query textarea');
    if (!textarea) return;
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
    setter.call(textarea, query);
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    textarea.focus();
    document.querySelector('#search-shell')?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'center' });
  };

  document.addEventListener('click', (event) => {
    const topic = event.target.closest('[data-query]');
    if (topic) setQuery(topic.dataset.query || '');
  });

  const attachSpotlight = () => {
    const shell = document.querySelector('#search-shell');
    if (!shell || shell.dataset.spotlightReady || window.matchMedia('(pointer: coarse)').matches) return;
    shell.dataset.spotlightReady = '1';
    let frame = 0;
    shell.addEventListener('pointermove', (event) => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const rect = shell.getBoundingClientRect();
        shell.style.setProperty('--mx', `${event.clientX - rect.left}px`);
        shell.style.setProperty('--my', `${event.clientY - rect.top}px`);
      });
    });
  };

  const countUp = () => {
    document.querySelectorAll('[data-count]').forEach((node) => {
      if (node.dataset.counted) return;
      node.dataset.counted = '1';
      const target = Number(node.dataset.count);
      const display = node.dataset.display;
      if (reduced) { node.textContent = display || target.toLocaleString(); return; }
      const start = performance.now();
      const duration = 850;
      const tick = (now) => {
        const progress = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const value = Math.round(target * eased);
        node.textContent = display && progress === 1 ? display : value.toLocaleString();
        if (progress < 1) requestAnimationFrame(tick);
      };
      node.textContent = '0';
      requestAnimationFrame(tick);
    });
  };

  const hero = document.querySelector('.hero-parallax');
  if (hero && !reduced && !window.matchMedia('(pointer: coarse)').matches) {
    document.addEventListener('pointermove', (event) => {
      const x = (event.clientX / innerWidth - .5) * 3;
      const y = (event.clientY / innerHeight - .5) * 2;
      hero.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    });
  }

  const syncSearchButton = () => {
    const output = document.querySelector('#research-output');
    const button = document.querySelector('#search-button');
    const finished = output?.querySelector('.result-shell, .error-state, .initial-state');
    if (button?.classList.contains('client-pending') && finished) {
      button.classList.remove('client-pending');
      button.disabled = false;
    }
  };

  const observer = new MutationObserver(() => {
    attachSpotlight();
    syncSearchButton();
  });
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['disabled']
  });
  setTimeout(() => { attachSpotlight(); countUp(); syncSearchButton(); }, 80);
}
"""


SEARCH_START_JS = r"""
(question, topK) => {
  const shell = document.querySelector('#search-shell');
  const output = document.querySelector('#research-output');
  const searchButton = document.querySelector('#search-button');
  if (!(question || '').trim()) {
    shell?.classList.remove('empty-shake');
    void shell?.offsetWidth;
    shell?.classList.add('empty-shake');
  } else {
    const outputBody = output?.querySelector('.html-container .prose');
    if (outputBody) outputBody.innerHTML = `__PROCESSING_HTML__`;
    if (searchButton) {
      searchButton.disabled = true;
      searchButton.classList.add('client-pending');
    }
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    setTimeout(() => output?.scrollIntoView({
      behavior: reduced ? 'auto' : 'smooth',
      block: 'start'
    }), 60);
  }
  return [question, topK];
}
""".replace("__PROCESSING_HTML__", render_processing().replace("`", "\\`"))
