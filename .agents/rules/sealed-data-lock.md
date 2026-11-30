---
trigger: always_on
description: "Sealed final-test and raw data deny rules (RANKGUARD_GAP_SWEEP S-02)."
---
# Sealed Data & Raw CSV Access Deny Rules (`S-02`)

1. **Deny `data/sealed/**`:** Never read, list contents, summarize, plot, inspect, or load `data/sealed/**` (or any relocated sealed holdout file via `RANKGUARD_SEALED_TEST_PATH`) until `freeze_manifest.json` is committed and the human lead explicitly signs off on the single evaluation.
2. **Deny `data/raw/**` post-acquisition:** Never read, inspect, summarize, or sample `data/raw/*.csv` after `rankguard acquire` has produced `data/interim/dev.parquet` (`[0, 32950)`), as the raw file contains `[32950, 41188)` final-test labels.
3. **Immutable post-freeze acquisition:** Never pass `allow_invalidate_freeze=True` or `--i-understand-this-invalidates-the-freeze` without explicit human-lead approval.
