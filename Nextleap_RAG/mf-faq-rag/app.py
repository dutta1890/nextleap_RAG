"""Step 8 — UI (Streamlit). Architecture §6.3 (FR16–FR18).

Welcome line + exactly three example questions + persistent notice
"Facts-only. No investment advice." Answer + single citation + as-of line.
Collapsed expander — retrieval trace (chunks, scores, URLs, synthetic flags).
Provider selector from providers.available(). Disclaimer snippet reused
verbatim in the README.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from ask import answer  # noqa: E402
from config import load  # noqa: E402
from providers.base import available_providers  # noqa: E402

cfg = load()

# Disclaimer snippet (FR17 — reused verbatim in README).
DISCLAIMER = (
    "Facts-only. No investment advice. This assistant answers factual questions "
    "about HDFC Mutual Fund schemes from a dated source corpus only. It does not "
    "provide investment advice, recommendations, suitability verdicts, returns, "
    "CAGR, projections, tax computations, or live data (NAV/AUM). Every answer "
    "cites exactly one source. Each query is answered independently (no memory). "
    "Personal data (PAN, Aadhaar, folio, phone, email, OTP) is refused before "
    "retrieval and never stored."
)

EXAMPLES = [
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the exit load of HDFC ELSS Tax Saver Fund?",
    "How do I download my consolidated account statement (CAS)?",
]

st.set_page_config(page_title="MF FAQ Assistant (RAG)", page_icon=":page_facing_up:")

st.title("Mutual Fund FAQ Assistant (RAG)")
st.caption("Factual answers about HDFC Mutual Fund schemes, each with one source citation.")

# Persistent notice (FR16).
st.info("**Facts-only. No investment advice.**", icon=":material/insights:")

# Disclaimer (FR17).
with st.expander("Disclaimer", expanded=False):
    st.write(DISCLAIMER)

# Example questions (FR16 — exactly three).
st.subheader("Try asking")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(ex, key=f"ex_{i}", use_container_width=True):
        st.session_state["query"] = ex

# Query input.
query = st.text_input(
    "Your question",
    value=st.session_state.get("query", ""),
    placeholder="e.g. What is the expense ratio of HDFC Flexi Cap Direct Growth?",
    key="query_input",
)

# Provider selector (from providers.available()).
providers = available_providers()
if providers:
    provider = st.selectbox(
        "LLM provider", providers,
        index=providers.index("groq") if "groq" in providers else 0,
        disabled=True,  # Groq is the implemented/tested provider; others registered when key present
        help="Only providers with an API key present are listed.",
    )
else:
    st.warning("No LLM provider API key found (.env). Answers will use the templated fallback.")
    provider = None

if st.button("Ask", type="primary", use_container_width=True) and query.strip():
    with st.spinner("Retrieving and generating..."):
        result = answer(query.strip())

    route = result.get("route")

    # Render answer.
    if route == "factual":
        st.subheader("Answer")
        st.write(result["answer_body"])
        if result.get("citation_url"):
            st.markdown(f"**Source:** {result['citation_url']}")
        if result.get("source_as_of"):
            st.markdown(f"*Last updated from sources: {result['source_as_of']}*")
    elif route == "clarify":
        st.subheader("Clarification needed")
        st.write(result["message"])
    else:
        st.subheader("Refused")
        st.write(result["message"])

    # Retrieval trace (FR18 — collapsed by default).
    with st.expander("Retrieval trace (expanded below shows chunks, scores, URLs)", expanded=False):
        retrieval = result.get("retrieval", {})
        candidates = retrieval.get("candidates", [])
        st.markdown(f"**Route:** {route}")
        st.markdown(f"**Best score:** {retrieval.get('best_score')}  |  **Threshold:** {retrieval.get('threshold')}")
        st.markdown(f"**Not in sources:** {retrieval.get('not_in_sources')}")
        st.markdown(f"**Validation:** {result.get('validation', {})}")
        if candidates:
            st.markdown("**Candidates:**")
            for c in candidates:
                st.markdown(
                    f"- `{c.get('chunk_id')}` — score {c.get('score', 0):.3f} — "
                    f"{c.get('source_url') or 'n/a'} "
                    f"({'synthetic' if c.get('synthetic') else 'real'})"
                )
        else:
            st.markdown("*No candidates retrieved.*")

    st.markdown(f"*[trace written to {cfg.paths.traces}/]*")

st.divider()
st.markdown(
    "Built per PRD/architecture: each pipeline stage (ingest → load → chunk → "
    "embed → index → retrieve+generate → UI) writes a durable, inspectable artifact."
)
