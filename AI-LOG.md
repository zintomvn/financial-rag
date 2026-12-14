# AI assistance log

## Presentation revision — scientific structure

Changed: aligned the deck and Vietnamese script to eight requested sections; embedded the actual Shantell Sans draw-style font with its OFL license; used white/black diagrams and charts without slide footnotes. The research question is read from REPORT.md. Added offline/online pipeline diagrams and method descriptions to README. Results retain all five-run median/IQR values; the tradeoff chart uses paired p95 deltas. Qwen is described as the best observed tradeoff for this workload, with separate-session and dataset limits retained.

Checked: verified stored study summaries during generation; browser font loading, slide ordering, research-question text and export bounds. No new model inference or measurement is claimed. References remain in README, REPORT and TALK rather than at the bottom of slides.

Tool: OpenAI Codex coding client, terminal, browser and official web documentation. No underlying model identifier is asserted. The team supplied the research goal, IDs and measurement choices.

## 2026-12-14 — Reproduction and portable release

Changed:
- Restored the missing root `reproduce.py` entrypoint. Rewrote README as a complete path from a fresh clone through endpoint configuration, preflight, SQLite/index setup and five-run measurement.
- Replaced the obsolete notebook deployment with `server.py`, selecting model, GPU IDs, memory budget and native endpoint ports. Added loopback HTTP for SSH forwarding while retaining HTTPS for remote origins.
- Consolidated installation manifests into `requirements.txt`, with a Linux marker for the CUDA runtime. Historical client package snapshots remain evidence of what actually ran.
- Added English whiteboard-style HTML/PDF slides, browser PDF export, and the Vietnamese three-member speaking script. A script is not a completed recording.
- Archived obsolete files and unreported attempts outside the submission. Cleaned unused model metadata from the two retained session manifests, recording original manifest hashes and the transformation. Raw measured runs and summaries are unchanged.

Rejected / corrected:
- The assistant previously claimed to add `reproduce.py` although it was missing. A direct execution caught the discrepancy; the entrypoint is now present and must pass an actual replay check.
- The original README skipped the endpoint/index steps needed after cloning. Existing local state concealed this; the instructions now name every preparation command for either treatment.
- Earlier planning underestimated long-running measurement constraints. The team caught this, reduced the disclosed sample to 200 fixed questions and required atomic checkpoints. Historical interrupted attempts are excluded from findings.
- Rejected presenting offline replay as a new GPU timing measurement or comparing separate-session latency as proof of intrinsic model speed.
- Do not claim immutable manifests after cleanup: only measured raw run files and core data/results remain unchanged. Original metadata/source was archived, and this limitation is explicit.

Verification boundaries: replay and local tests can verify stored results and workflow behavior. A fresh GPU measurement, complete historical hardware/load attestation, public release and a publicly accessible recording remain unverified. The final verification output records the checks actually executed for this release.
