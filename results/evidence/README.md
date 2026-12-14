# Evidence and release cleanup

The BGE session `20261213T095659Z-51a76390` and Qwen session `20261213T154704Z-9a4fce92` contain five paired runs each on the same 200 questions.

On 2026-12-14, unused treatment definitions were removed from historical configuration metadata and host labels were generalized. Each manifest records `release_cleanup`, its original manifest SHA-256 and the scope of this transformation; `config_sha256` was recomputed for the cleaned configuration. These are disclosed release derivatives, not byte-identical original manifests.

Measured `runs/` files, raw requests/responses, checkpoints, timing values, rankings, qrels, prepared manifests and result summaries were not changed. Offline replay validates their hashes and recomputes the metrics. Original files and unreported attempts were preserved in the local sibling directory `financial-rag-cleanup-backup-20261214`, outside the submission. The submission does not depend on that backup for replay.

`source_sha256` values identify the original measurement implementation, which was archived outside this release; they are not hashes of the current code. Removed source snapshots and complete physical runtime attestation are not claimed to be bundled. The new Python server and dependency manifest have not produced the historical measurements. New hardware or transport must be measured in a new session with its own baseline.
