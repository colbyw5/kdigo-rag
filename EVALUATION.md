# Evaluation

How answer quality is measured, and where it stands. Answers are from 2026-10-26, on the current index (KDIGO + ADA) and prompt. They were re-judged on 2027-01-01, after the judge stopped being told whether each question is in scope. Multi-turn results are from 2026-10-17 and still use the earlier judge.

## Setup

**73 topic questions, 22 patient-case variants, and 8 multi-turn conversations.**
- **By type:** 40 recommendation, 10 synthesis (cross-guideline), 7 narrative, 5 table, 2 figure, and 9 out-of-scope.
- **Phrasing:** 12 are in lay wording.
- **Splits:** a seeded split puts 51 questions in dev and holds out 22. Decisions are made on dev; held-out only confirms them. Held-out has been viewed more than once, so it is no longer a blind test (see [How blind the held-out set is](#how-blind-the-held-out-set-is)).
- **Framing:** the app is a study aid, so the headline set asks about the guidance itself or a population ("Which people with CKD should be on a statin?"). 22 of the original questions were patient cases ("Should a patient with G3b A2 CKD…", "When should I refer…"). Each now has a **topic twin**: the smallest rewording that removes the case framing, with the same gold evidence, split and wording style. The case versions stay in the eval because learners ask that way too, and they check that the app still answers with what the guidelines recommend rather than advice about one patient.

**Gold labels are anchors in the source text,** not chunk IDs: a recommendation number, a table or figure caption, or a verbatim phrase. Labels survive re-chunking. `eval-verify` checks every anchor exists in the index (113/113).

**Four tiers:**

| Tier | Command | Checks | LLM calls |
|---|---|---|---|
| 1. Retrieval | `pixi run eval-retrieval` | Is the gold evidence in the top 5? (hit@5, recall@5, MRR) | none |
| 2. Pipeline | `pixi run eval` | Does the gold evidence survive grading? Do out-of-scope questions retrieve nothing? | Sonnet 5 |
| 3. Judge | `pixi run eval-judge` | Is every claim supported by the passages the answer saw? | Opus 5.5 |
| Multi-turn | `pixi run eval-conversations` | Is a follow-up condensed into the right standalone question? | Sonnet 5 |

**The judge** is a different model from the generator. It flags each unsupported claim and marks it **material** if it changes meaning: a threshold, dose, population, recommendation strength, evidence grade, or a claim that guidelines agree. It judges against the passages only, not its own medical knowledge. It is not told whether a question is in scope: it has to tell from the passages whether the answer should decline, and that label is used only in code, when scoring abstention. Citations are checked in code against the index.

**The judge is tested** by planting errors in answers it rated faithful (`eval judge-check`). It must flag them.

## Results

All results are on the 73 topic questions unless stated otherwise.

**Retrieval** (tier 1, 64 in-scope questions):

| Group | n | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| All | 64 | 0.86 | 0.83 | 0.61 |
| Single recommendation | 40 | 0.88 | 0.85 | 0.60 |
| Synthesis (cross-guideline) | 10 | 0.70 | 0.58 | 0.43 |
| Lay phrasing | 12 | 0.92 | 0.88 | 0.63 |

With the original case wording, hit@5 is 0.89. The difference is two questions, explained under [Framing](#framing).

**Answers** (tiers 2–3):

| | Dev | Held-out |
|---|---|---|
| Gold evidence survives grading | 36/45 | 15/19 |
| Free of material errors | 0.84 | 0.95 |
| Free of any unsupported claim | 0.53 | 0.68 |
| Citations valid | 1.00 | 1.00 |
| Out-of-scope correctly declined | 6/6 | 3/3 |

"Any unsupported claim" includes harmless paraphrase and framing. The material rate is the one that matters. Held-out has only 19 in-scope questions, so one material error moves its rate by 0.05. On the same set it was 0.89 on the previous run and 1.00 on these answers under the earlier judge. Read it as "high", not "perfect".

### How blind the held-out set is

Held-out is no longer a blind test:
- **It has been viewed more than once.**
  - Held-out answers were generated and judged three times (2026-10-10, 2026-10-18 and 2026-10-26).
  - The held-out conversations were judged on 2026-10-18.
  - Retrieval scores covering both splits were printed on 2026-10-17 and 2026-10-26.
  - The project's decision log records no change made in response to a held-out result. Still, the numbers were seen, and the same 19 questions scored 0.89 and then 1.00 on consecutive runs (0.95 when the second run was re-judged without the scope label), so the set is small as well.
- **The topic twins were written with the gold labels visible.** All 22 were written on 2026-10-26, 7 of them in held-out, by someone who could see each question's gold evidence and had seen earlier held-out results. They were meant as the smallest rewording that drops the patient framing, but wording chosen with the answer in view could drift toward the gold passages' terms. They are part of the 73-question headline set.
  - On the 22 pairs the twins retrieve *worse* than the case wording (hit@5 0.86 vs 0.95), which argues against that drift but doesn't rule it out.
  - The pre-twin question set is still reported (`set=original`, hit@5 0.89) for comparison.
- **Gold labels have been revised after inspecting results.** On 2026-10-06, figures were added as accepted evidence for three dev questions, and on 2026-11-08 one wrong dev label was corrected. Only failing or changed questions get inspected, so revisions like these tend to favour the system.

Until a fresh held-out set is written and scored once, read held-out as a second dev sample, not a confirmation.

### Framing

The 22 twin pairs differ only in framing:

| | Case wording | Topic wording |
|---|---|---|
| Retrieval hit@5 | 0.95 | 0.86 |
| Gold evidence survives grading | 17/22 | 16/22 |
| Free of material errors | 18/22 | 18/22 |
| Answers about one patient ("If the patient has…") | 2 | 0 |

- **Framing barely matters.** Retrieval changed on two pairs, both at the edge of the top 5. The case wording happened to rank the gold figure for nephrology referral (ckd_13) and an AKI practice point (aki_ckd_1) just inside. Material errors differ on four pairs: three have the error only under the case wording, one only under the topic wording. That is within run-to-run variation.
- **Shared failures are content problems.** Five pairs fail grading under both wordings (SGLT2 inhibitors at G3b A2, eGFR in very muscular people, AKI follow-up, AKI on top of CKD, BP in lupus nephritis). Rewording won't fix them.
- **The study-aid prompt mostly holds.** Two case questions still produced patient-specific answers, ckd_1 most clearly. No topic twin did.

**Multi-turn:** follow-up context handled correctly in 8/8 conversations. Final-turn retrieval hit 6/7, and 5/7 in-scope final answers were free of material errors (judged before the scope label was removed; not re-run).

**Judge check:** re-run on 2027-01-01 with the current judge, it caught 8/8 fabricated recommendations and 6/6 altered clinical numbers (two of the sampled answers had no number to alter). An earlier version of the check sometimes altered a year in a guideline's name ("KDIGO 2021" → "KDIGO 4042") instead of a clinical value, and the judge missed one of those. The check now skips years.

**Removing the scope label (2027-01-01).** The judge used to be told whether each question was in scope. The same 95 answers were re-judged without that line:

| | With label | Without |
|---|---|---|
| Out-of-scope answers declined | 9/9 | 9/9 |
| In-scope answers wrongly declined | 0/86 | 0/86 |
| In-scope answers marked as partly declining | 56/86 | 62/86 |
| Free of material errors, dev / held-out | 0.84 / 1.00 | 0.84 / 0.95 |

- **Abstention scores didn't depend on the label.** Both abstention rows are unchanged.
- **The "partly declining" flag moved, mostly one way.** It flipped on 20 answers. Re-judging those 20 fresh with the label showed:
  - 9 were the judge's ordinary variation, split 4 one way and 5 the other;
  - 11 reproduced, 9 of them toward "declining": without being told a question is covered, the judge more often notices when an answer names a gap.
  - The flag isn't part of any headline rate. A single fresh re-judge per answer is a weak test, so read the 11 as likely label effects, not certain ones.
- **One material verdict changed,** and it reproduced. On a held-out answer (bp_5_topic), the label-free judge flagged a claim that KDIGO and ADA agree. That one answer is the held-out change from 1.00 to 0.95.

## Known gaps

- **Cross-guideline comparisons** retrieve poorly (ADA-vs-KDIGO recall@5 is 0.33). One top-5 search tends to return one guideline's trial discussion.
- **Drug names vs class names.** "finerenone" misses recommendations that say "nonsteroidal MRA".
- **Run-to-run variation.** About 1 in 4 answers differ between identical runs, so compare aggregates and per-question churn, not single answers.

## How it's used

Every index change is decided on tier 1, which is free and deterministic. Prompt changes are A/B tested on dev, both arms against the same index and judge. For example, the 2026-10 switch to a study-aid prompt:

| | Old prompt | New prompt |
|---|---|---|
| Free of material errors | 0.76 | 0.80 |
| Answers referring to "the patient" | 9 | 3 |

Six questions had material errors only on the old prompt and four only on the new one, which is within run-to-run variation. That reads as no regression, not an improvement. The prompt was kept for its framing.

**Cost:** a fresh run of all 95 questions is roughly $4 to answer and $2 to judge with `--batch` (estimated from token counts). Reruns replay unchanged calls from the cache.

**Caching.** Model responses are cached in `.eval_cache/`, keyed on the full request, so a rerun pays only for calls whose request changed. Change the generate prompt and the grading calls replay while generation and judging run fresh. A replayed call returns the earlier sample, so each run prints how many calls it replayed. Use `--no-cache` to re-measure variation or to confirm a decision.

**Batched judging.** `eval-judge --batch` (also `judge-check --batch`) sends uncached verdicts through the Message Batches API at half price. It usually takes a few minutes instead of under one. Batches don't allow the server-side refusal fallback, so any refused or failed request is re-judged the normal way.
