# Pre-registration: does the gain follow the evidence? (fixed on 2026-12-09, before any run)

Purpose: test the paper's regime condition on natural text. The condition says the hybrid helps when the evidence for a decision is jointly necessary and spread across agents, and not otherwise. So far the natural-text result (LongBench, round-robin partition, n = 100) is a modest average gain that shrinks on 14B, and HDFS is negative. S5 asks whether that average hides a large gain where the evidence is split and none where it is not.

Everything below was fixed before any result of this test was seen; only machine-specific paths have been removed from the original. No synthetic worlds, no new methods: the hybrid, KVzip and the full-cache team are exactly as in the earlier round-robin LongBench runs (kvteam v0.5.4).

## Data

- Questions: the LongBench `hotpotqa`, `2wikimqa` and `musique` files (200 each).
- Supporting evidence: LongBench drops the annotations, so each question is matched back to its source dev set by exact (normalised) question text: HotpotQA dev distractor (`supporting_facts` titles), 2WikiMultihopQA dev (`supporting_facts` titles), MuSiQue-Ans dev (`paragraphs[*].is_supporting`). LongBench passages start with `Passage N:\n<title>`, so a supporting title maps to a passage index.
- Taken from the official releases or their Hugging Face mirrors.
- Output: `support_<dataset>.jsonl` with `{_id, input, support_idx: [...], matched_titles, n_passages}` plus a match report (questions matched, titles found per question).

**Eligibility (per question, decided after the 30k-token middle cut the bench applies):** at least 2 supporting passages, all of them present in the cut context. Expected 150–190 eligible questions per dataset; if a dataset falls below 100, it is reported but not pooled.

## Manipulation: same question, two placements

Two agents. For every eligible question, three partitions of the same passages:

- **split**: supporting passages alternate across agents (S1 to A, S2 to B, S3 to A, ...).
- **together**: all supporting passages on agent A.
- **round-robin** (reference, as in the paper): passage k to agent k mod 2.

In split and together, distractors fill the agents so that per-agent token totals differ by at most one passage; each agent's passages keep their original LongBench order. Only the placement of the evidence changes, within the same question, so the comparison is paired.

## Arms

- Models: Qwen3-8B and Qwen3-14B.
- Policies: `team_full` (reference), `kvzip` per agent, `hybrid_kvzip`.
- Budgets: 6.25 % and 3.1 % of team tokens (the range where the paper's natural-text claim lives).
- Partitions: split and together on all eligible questions; round-robin only for questions 101–200 (questions 1–100 already existed from the earlier runs), so the paper's table can be redone at n ≈ 200.
- Notes, coordinator, scoring (LongBench qa-F1): unchanged.

## Hypotheses and decision rules (pre-registered)

Let Δ = F1(hybrid) − F1(KVzip) per question, at one budget.

- **H1 (main).** Δ_split − Δ_together > 0. Test: paired bootstrap over questions (10,000 resamples), pooled over the three datasets, per model and budget. H1 holds for a model if the 95 % CI excludes 0 at 3.1 % and the point estimate is positive at 6.25 %.
- **H2.** Per-agent KVzip loses more under split than under together: F1_KVzip(split) < F1_KVzip(together), same test.
- **H3.** The hybrid is robust to placement: |F1_hybrid(split) − F1_hybrid(together)| < .05, or smaller than the H2 drop.
- **Control.** With full caches, split versus together should differ little; any difference there is the coordinator's cost of combining notes, and it is subtracted when reading H2.

What the outcome means for the paper:
- H1 holds on both models: the natural-text section is rebuilt around split versus together; the round-robin average becomes the mixture of the two; HDFS reads as the case the condition predicts.
- H1 holds on 8B only: reported as model-dependent, consistent with the 14B result already in the paper.
- H1 fails: the "jointly necessary" condition is not supported on natural text; the paper says so and narrows its claim to the synthetic regime and the mechanism results. No re-analysis is chosen after seeing the data.

Secondary (descriptive, not tested): selection recall of supporting passages by the hybrid's digest step, per partition (the s23 study measured answer-passage misses without annotations); all-NONE rate; seconds per decision.

## Stage 0 (no GPU, first)

With the support files, re-stratify the existing round-robin rows (round-robin, n = 100) into naturally split and naturally together questions, and compute Δ in each. This is observational (placement is not controlled), so it is a preview, not the test; it also checks the matching before any GPU time is spent. It was recorded in the lab log before the main runs were submitted.

## Code (kvteam v0.5.5)

- `scripts/build_support.py`: matching, eligibility, match report.
- `bench_longbench_team.py`: `--partition {roundrobin,split,together}` and `--support FILE`; a row records the partition, `support_idx` and the owner of every passage.
- Tests: partitions put every supporting passage where intended; per-agent token totals within one passage; round-robin output identical to v0.5.4 on a fixed sample (regression).
