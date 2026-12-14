# Self-assessment — Seminar, CSC13114 / 23KTPM1

Submitted by:

23127166 - Nguyễn Hoàng Đăng

23127260 - Tô Minh Thắng

23127351 - Lê Minh Đức

**Total I claim for the current artifact state: 74 / 100.**

| Criterion                      |     Max | I claim | Evidence and qualification                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------ | ------: | ------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Question and baseline       |      15 |      14 | [REPORT §1–2](REPORT.md#1-question-and-baseline); E0/E1 and E0/E2 differ by the reranker within each pair. Same data, 200 question IDs, candidate fingerprints and request policy. Hosting restarts are disclosed.                                                                                                                                                                                                  |
| 2. Measurement re-runs         |      30 |      25 | [README setup and measurement](README.md#configure-index-and-measure); `python reproduce.py`; both complete [BGE](results/financial-news-reranking-v1/20261213T095659Z-51a76390) and [Qwen](results/financial-news-reranking-v1/20261213T154704Z-9a4fce92) sessions, five runs each, raw responses, median/IQR and offline replay. Clean release-snapshot replay is checked; a new GPU deployment and published clean-clone live run are not claimed. |
| 3. Findings and recommendation | 20 | 18 | [REPORT §3–4](REPORT.md#3-result): measured quality gains, paired p95 cost with units/spread, when not to use the configuration, candidate ceiling, fixed-subset and network/runtime limits. No answer-quality or universal-speed claims. |
| 4. Talk                        |      15 |       0 | [TALK.md](TALK.md) reserves the recording link and member segments. English [slides.html](slides.html) and [slides.pdf](slides.pdf), plus a timed Vietnamese script, are prepared. No recording is available; completed-talk points are not claimed.                                                                                                                                                                                                                                                |
| 5. Sources and facts           |      10 |       8 | [REPORT §6](REPORT.md#6-sources), official links accessed 2026-12-14, model revisions, historical client package records and [provenance](results/evidence/README.md). Historical load and complete runtime attestation per host segment are unavailable.                                                                                                                                                                                |
| 6. AI-LOG.md                   |      10 |       9 | [AI-LOG.md](AI-LOG.md): tool/scope, concrete Changed/Rejected entries, corrections to timing assumptions, resumability and source/version claims, plus verification boundaries.                                                                                                                                                                                                                                     |
| **Total**                      | **100** |  **74** | **14 + 25 + 18 + 0 + 8 + 9 = 74**                                                                                                                                                                                                                                                                                                                                                                                   |


## What I did not manage

The final recording, its public access and actual member timestamps are not available. A fresh live GPU deployment and published clean-clone live run have not been checked. Historical host load and complete per-segment hardware attestation are unavailable. The fixed news-only subset does not establish population generalization or answer-generation quality. Historical metadata was cleaned and disclosed; archived original source is not bundled in this submission.

## What I would do differently

Start with a complete fresh-clone rehearsal and a small pilot measurement. Capture runtime evidence at each restart, retain atomic complete-pair checkpoints, and separate replay from live timing throughout the write-up. Rehearse the recording before assigning talk points.

## Submission naming

The provisional total is 74/100. If unchanged, use `23127166-23127260-23127351_74.zip`, including `.git` and reported raw results. Exclude secrets, virtual environments and local artifacts. Reassess after recording; the ZIP total must equal the six-row table. Publication, registration, submission and the assigned red-team issue remain team actions.
