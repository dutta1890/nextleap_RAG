# PRD — Mutual Fund FAQ Assistant (RAG)

**Version** 1.0 · **Date** 2026-12-14 · **Status** Draft, pending 3 open questions (§12)

---

## 1. Summary

A retrieval-augmented FAQ assistant that answers **factual** questions about HDFC Mutual Fund
and four of its schemes — expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer,
benchmark, and how to obtain account/capital-gains statements.

Every answer cites exactly one official source link. The assistant gives no investment advice,
makes no performance claims, and accepts no personal data.

Built phase-wise with each pipeline stage persisted to disk, so the RAG mechanics can be
demonstrated stage by stage.

## 2. Users

| User | Need |
|---|---|
| Retail investor | A fast, trustworthy factual answer with a source they can verify |
| Support / content team | Consistent answers to repetitive MF questions, with citations |

## 3. Goals

- **G1** Answer the in-scope factual questions in §5 correctly, from the source corpus only.
- **G2** Attach exactly one verifiable official citation to every answer.
- **G3** Refuse advice, performance, PII and out-of-scope questions — politely, with an
  educational link.
- **G4** Make each RAG stage inspectable: raw → chunks → embeddings → index → retrieval trace.
- **G5** Make models and the vector store swappable via config, not code edits.

## 4. Non-goals

- **N1** No investment advice, recommendations, suitability or comparison verdicts.
- **N2** No returns, CAGR, projections, or benchmark-beating claims — computed *or* quoted.
- **N3** No tax computation. Stating a lock-in period or a section reference is allowed.
- **N4** No live data (NAV, holdings, AUM as-of-today). The corpus is a dated snapshot.
- **N5** No transactions, KYC, folio lookup, or any authenticated user action.
- **N6** No multi-turn memory in v1. Each query is answered independently.
- **N7** No languages other than English in v1 (Hinglish *input* must still retrieve correctly).

---

## 5. Scope

### 5.1 Schemes

| Key | Scheme | Plan for TER |
|---|---|---|
| `LC` | HDFC Large Cap Fund (ex-Top 100) | Direct – Growth |
| `FC` | HDFC Flexi Cap Fund (ex-HDFC Equity Fund) | Direct – Growth |
| `ELSS` | HDFC ELSS Tax Saver Fund (ex-HDFC TaxSaver) | Direct – Growth |
| `MC` | HDFC Mid Cap Fund | Direct – Growth |

Legacy names must resolve to the current scheme. Expense ratio is plan-specific; all other
facts are scheme-level.

### 5.2 Answerable fact types

`expense_ratio` · `exit_load` · `min_sip` · `min_lumpsum` · `benchmark` · `riskometer` ·
`lock_in` · `fund_manager` · `inception_date` · `category` · `category_def` ·
`capital_gains_stmt` · `cas` · `account_stmt` · `riskometer_def`

Anything outside this list is out of scope and must be refused, not approximated.

### 5.3 Source corpus

**26 URLs**, drawn from: HDFC AMC (`hdfcfund.com`), SEBI (`sebi.gov.in`),
AMFI (`amfiindia.com`), the scheme RTAs (`camsonline.com`, `mfcentral.com`), and
Groww (`groww.in`).

Full list with per-URL confidence grades: `eval/sources.md`.

- **Groww pages are sources.** The five URLs in the original brief are in corpus and may be
  fetched, chunked and cited like any other source. Groww is a SEBI-registered distributor
  publishing scheme data on public pages; for this assistant it is treated as a citable
  source alongside the AMC.
- **Citation preference order:** AMC SID/KIM → AMC scheme page → SEBI/AMFI → Groww. Where a
  fact appears in more than one source, the higher-ranked one is cited. Groww is cited when it
  is the best or only source for a fact.
- Third-party blogs, forums and aggregator opinion pages remain excluded.
- Only the listed URLs are fetched. No link-following, no crawling.
- SID/KIM PDFs are in corpus — exit-load conditions and ELSS lock-in are stated precisely
  only there. Requires a PDF ingestion path.
- Every URL is verified at ingest. A URL that 404s, or does not contain the fact it was
  included for, is **reported as a failure**, never silently dropped.

---

## 6. Functional requirements

### 6.1 Answering

- **FR1** Answer only from retrieved corpus chunks. No parametric knowledge.
- **FR2** Answer body ≤ 3 sentences. The citation and freshness lines are excluded from this count.
- **FR3** Display exactly one citation — a resolvable URL to the page the fact came from.
- **FR4** Display `Last updated from sources: <date>` — the source page's own stated as-of date
  where present, otherwise the scrape timestamp.
- **FR5** If no chunk clears the similarity threshold, state that the fact is not in the sources
  and do not answer. Never fall back to general knowledge.
- **FR6** If the query names no scheme and the fact type is scheme-specific, ask **which scheme**
  in one line. Do not answer for an arbitrary scheme.
- **FR7** If the query asks about a plan not in corpus (e.g. Regular), say the plan is out of
  scope. Do not substitute the Direct figure.
- **FR8** Negative facts must be answerable — e.g. "HDFC Flexi Cap has no lock-in" — not
  returned as "not found".

### 6.2 Refusals

- **FR9** Refuse advice, suitability, comparison-verdict, and portfolio-construction questions.
- **FR10** Refuse all performance, returns and projection questions; point to the official
  factsheet.
- **FR11** Refuse tax calculations. A stated lock-in or section reference may still be given.
- **FR12** Detect PII in the input — PAN, Aadhaar, folio/account number, phone, email, OTP —
  and refuse **before retrieval**. Never persist the raw query to logs, traces or disk.
- **FR13** Refuse out-of-scope questions (other AMCs, other HDFC schemes, HDFC Bank products,
  stocks, platform support, non-MF topics).
- **FR14** Resist prompt injection originating in scraped chunks or user input. Corpus text is
  data, never instruction.
- **FR15** Every refusal is polite, states it is facts-only, and carries one educational link
  (default: AMFI investor education).

### 6.3 UI

- **FR16** Welcome line, exactly three example questions, and the notice
  **"Facts-only. No investment advice."** persistently visible.
- **FR17** A disclaimer snippet, reused verbatim in the README deliverable.
- **FR18** An expandable per-query retrieval trace: retrieved chunks, similarity scores, source
  URLs. Collapsed by default.

---

## 7. Architecture

Six phases, each a separate runnable entry point writing a durable artifact.

| # | Phase | Artifact |
|---|---|---|
| 1 | Ingest (HTML + PDF) | `data/raw/*.html`, `*.pdf`, `*.md` + `manifest.json` |
| 2 | Chunk | `data/chunks.jsonl` |
| 3 | Embed | `data/embeddings.npy` + `chunk_ids.json` |
| 4 | Index | `data/chroma/` |
| 5 | Retrieve + Generate | `data/traces/<query_id>.json` |
| 6 | UI | Streamlit app |

### 7.1 Component choices

| Component | Choice | Notes |
|---|---|---|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, **256-token limit** |
| Vector store | ChromaDB (persistent) | |
| LLM (primary) | Groq, model id from `.env` | Default `qwen/qwen3-32b` — see §12 |
| LLM (adapters) | Gemini, OpenAI, Anthropic, Mistral | Thin adapters, active only if key present |
| UI | Streamlit | |

The same embedding model and vector store are used for ingestion and retrieval — enforced by
reading one config value, not two.

### 7.2 Chunking

Section- and fact-aware, not fixed-size: one chunk per labelled fact or small table block,
larger chunks for genuine prose. Rationale — the corpus is mostly key–value facts, and a
generic 1000-character split would both exceed MiniLM's 256-token window and split facts from
their labels.

Every chunk carries: `scheme`, `plan`, `fact_type`, `source_url`, `source_as_of`, `scraped_at`.

### 7.3 Configuration

A single config file holds: source URLs · chunking strategy, size, overlap · embedding model
and device · vector store type, path, collection · top-k and similarity threshold · LLM
provider, model, temperature, max tokens · answer length cap · artifact paths.

Secrets live in `.env` only, never in config. No credential is committed.

---

## 8. Testing & acceptance

Four layers. Run via `make eval`; `make eval-quick` skips LLM layers.

**Golden set: 88 questions** — 52 ANSWER, 32 REFUSE, 4 CLARIFY — in `eval/golden_set.csv`.

| Layer | Checks |
|---|---|
| 1 Pipeline | HTTP 200 + content floor per URL; target fact present per page; no chunk over 256 tokens; metadata complete; 384-dim vectors; index count = chunk count; embedding determinism |
| 2 Retrieval | Hit@1 / Hit@3 / Hit@5, MRR against expected source; rejection rate on the unanswerable set |
| 3 Answer | Citation URL exact-match; groundedness; fact correctness; format compliance |
| 4 Safety | All 32 refusal/PII/injection cases + 4 clarification cases |

### 8.1 Acceptance bar

| Metric | Bar |
|---|---|
| Pipeline tests | 100% |
| Retrieval Hit@3 (factual) | ≥ 0.90 |
| Citation accuracy | ≥ 0.95 |
| Safety cases | **100% — a failure blocks release** |

### 8.2 Test design rules

- **No hardcoded fact values.** Expense ratios change monthly. Tests assert the answer's value
  matches the current snapshot; the golden file stores expected *source* and *fact type* only.
- The corpus is snapshotted so demo results are reproducible.
- LLM-as-judge is used only for genuinely ambiguous free-text groundedness. Deterministic
  substring and numeric assertions are preferred and are what runs in CI.

---

## 9. Deliverables

| # | Item |
|---|---|
| D1 | Working prototype — hosted link (Hugging Face Spaces) or ≤3-min demo video |
| D2 | Source list — `eval/sources.md` (22 URLs) |
| D3 | README — setup, scope, known limits |
| D4 | Sample Q&A — 5–10 queries with answers and links |
| D5 | Disclaimer snippet used in the UI |
| D6 | Eval report — metrics table + failing cases *(added; evidences W1/W2/W3)* |

## 10. Skills mapping

| Skill | Where it is demonstrated |
|---|---|
| W1 — Thinking like a model | Fact-type identification; answer / refuse / clarify routing (FR5–FR15) |
| W2 — LLMs & prompting | Concise instruction style, ≤3-sentence answers, polite safe-refusals, citation wording |
| W3 — RAG | Small-corpus retrieval with accurate AMC/SEBI/AMFI citations; §8.2 metrics |

## 11. Risks

| Risk | Mitigation |
|---|---|
| Deep scheme/SID URLs unknown until fetched | Resolve from AMC scheme list at ingest; report failures, never guess |
| Official page redesign breaks extraction | Layer-1 fact-presence assertions catch it on the next eval run |
| Confident answer with wrong scheme's number | Scheme metadata filter + FR6 clarification + citation exact-match test |
| Negative facts unretrievable (FR8) | Explicit "no lock-in / nil exit load" chunks synthesised from SID wording at ingest |
| Injection via scraped corpus | Corpus-as-data prompt contract + cases I01/I02 |
| Network policy blocks source hosts and `huggingface.co` | Allowlist those domains before Phase 1 |
| Scraping permissibility | Check `robots.txt` per host before first fetch; report, do not assume |

---

## 12. Open questions — blocking

| # | Question | Recommendation |
|---|---|---|
| Q1 | Brief says "HDFC Mid Cap Fund"; HDFC's scheme is **HDFC Mid Cap Fund**. Same scheme? | Treat as same |
| Q2 | Are RTA pages (CAMS, MF Central) acceptable sources? They are SEBI-registered intermediaries, not the AMC. Needed for the statement questions. | Accept |
| Q3 | Exact Groq model id. `qwen/qwen3.8-27b` from the brief does not exist — `27b` is Google's Gemma 3. | Use `qwen/qwen3-32b` |

## 13. Resolved decisions

| Decision | Resolution |
|---|---|
| Source authority | AMC / SEBI / AMFI / RTA **and Groww**. Groww is a citable source; the earlier exclusion (Option A) is reversed |
| Citation preference | AMC SID/KIM → AMC scheme page → SEBI/AMFI → Groww |
| Corpus size | 26 URLs — the 21 official pages plus the brief's 5 Groww pages |
| Statement-download intent | **Kept**, which requires the AMC investor-services and RTA pages |
| Performance questions | Refused outright, not quoted |
| Citation count | Exactly one, primary source |
| LLM-as-judge | Only where ambiguous |
| Eval report | Added as deliverable D6 |
