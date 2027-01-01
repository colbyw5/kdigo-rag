# Design

The main design choices and the evidence behind them. The README covers what the system does; [EVALUATION.md](EVALUATION.md) covers how it is measured.

## Scope

A study aid for learning what guidelines recommend, not a clinical decision tool. Answers come only from the indexed text: KDIGO CKD 2024, AKI/AKD 2026 (public review draft), Glomerular Diseases 2021, Blood Pressure in CKD 2021, and ADA Standards of Care 2026 sections 9–11.

## Ingestion and chunking

- **Docling for layout, the PDF text layer for recommendations.** Docling keeps tables and figures out of paragraph text. Where its reading order cuts a boxed recommendation, the PyMuPDF text layer supplies it, but only when that copy appears verbatim in the PDF.
- **One chunk per recommendation or practice point,** carrying its number and grade so answers can cite it exactly. The pattern `Recommendation|Practice Point N.N…:` was checked by reading all four KDIGO PDFs: BP numbers are X.Y, CKD and Glomerular X.Y.Z, and AKI mixes both. ADA ends a recommendation with a bare A/B/C/E grade, so each source declares its own patterns in a profile.
- **Narrative packing: "absorb", not fixed windows.** Segments of 30 words or more stay their own chunk, and only shorter fragments join a neighbour. This was measured against greedy 250-word windows:
  - Greedy windows cleared the fragments but buried a standalone bullet. One BP question's gold passages fell from 2 of the top 5 to 0, in 3 of 3 grading runs.
  - Absorb kept that bullet and still cut fragments from 1,623 to 60.
  - Pooled grader precision couldn't separate the options (0.68, 0.72, 0.70, all within grader noise), so the choice rested on reading the top-5 results.
  - Greedy is still available as `narrative_packing="greedy"`.
- **Deduplicate before packing.** Once packed with different neighbours, a duplicate no longer looks like one. The near-duplicate threshold (0.95 similarity) was set from real pairs: true duplicates score 0.99–1.00, while clinically distinct pairs score 0.61 (CKD Rec 3.7.1 vs 3.7.3) and 0.84, and must both survive.
- **Fix mis-decoded font glyphs per publisher.** Kidney International PDFs decode `‡` for `≥` and `£` for `≤`, so "ACR ‡ 30 mg/g" was in the index. The mapping is per source because `¼` really is one quarter elsewhere.
- **Text stays verbatim.** Figure text is indexed as extracted, in layout order, not rewritten by a model. Reference lists are filtered out. The onboarding scorecard flags tables with merged or mostly empty cells for review.

## Retrieval and grading

- Voyage `voyage-4` embeddings in an embedded Chroma store. Each search returns the top 5 passages (`retrieve_k`; a retrieve-10 variant is under evaluation).
- Claude Sonnet 5 grades each passage independently for relevance. A passage that fails to grade counts as not relevant, so one malformed response can't crash a run. If nothing survives, the question is rewritten once and searched again.
- **Grader precision is too noisy to decide index changes.** On identical inputs it moves by about ±1 chunk per question (±2 pooled). Index and chunking decisions are therefore made on deterministic retrieval scores (tier 1), and grader deltas are read against that noise.

## Generation

- **"Not covered" is enforced in code.** Asked in the prompt to decline when given no passages, the model still stated ESA hemoglobin targets and tolvaptan dosing from its own knowledge, and out-of-scope questions were declined correctly only 20% of the time. Now, when no passage survives grading, a fixed response names the guidelines searched and the model is never called. That alone raised correct declines to 80% on dev; the prompt rules below took it to 100%.
- **Prompt rules target failures the judge found:**
  - keep recommendation strength exactly as written;
  - add no examples or rationales;
  - say guidelines "agree" only when passages from each say so;
  - never stretch a recommendation to a population it doesn't cover.
- **Grades are explained with the same organization's table,** always included as a reference passage, because KDIGO's 1B and ADA's B mean different things. CKD Table 45 extracts with merged cells that read "B = Low", which would ground a wrong explanation, so the BP guideline's clean copy is used instead.
- **Each answer sees only its own turn's passages.** A follow-up is condensed into a standalone question for retrieval and answering. A rewritten query is used only for retrieval, never for the answer.

## Memory

- **Memory holds facts about the user, not about patients:** their role, expertise and recurring topics, used to set the depth of explanation. The first design stored per-patient clinical facts. It was changed before being built, because that edges toward health-record data and isn't what a study aid needs.
- **Memory is kept separately for each `user_id`.** The Streamlit app creates a new ID for every browser session, so what one visitor says never shapes another visitor's answers. A test checks this.
- API clients should always send a `user_id`: requests without one share a `"default"` memory.

## Evaluation

- **Gold evidence is an anchor in the source text** (a recommendation number, caption or verbatim phrase), not a chunk ID, so labels survive re-chunking. `eval-verify` checks that every anchor exists in the index.
- **Dev and held-out splits.** The first 8 questions are all in dev, because they informed the chunking decisions above. The rest were assigned by a seeded, stratified draw. See EVALUATION.md for how often held-out has been viewed.
- **Tiers:**
  1. Deterministic retrieval scores.
  2. Whether the gold passages survive grading.
  3. An Opus 5.5 judge: a different model from the generator, judging support by the passages only.
- **The judge is not told whether a question is in scope.** It must tell from the passages whether the answer should decline. The gold label is used only in code, when scoring abstention.
- **The judge is tested against planted errors,** fabricated recommendations and altered clinical numbers, and must flag them.
- **Model responses are cached by request,** so reruns pay only for calls whose request changed. Each run reports how many calls were replayed.

## Deployment

`docker compose` runs the LangGraph API server (Postgres for threads and memory, Redis for streaming) and the Streamlit UI. The API image installs only what the served graph imports. Docling and PyMuPDF are in the `ingest` extra, which keeps them out of the image.
