# Verified Result Ledgers & Claim Audit

Small JSON summaries and structured claim registries shipped with SHA-256 manifests. Large binary `.npy` hidden-state, logit, and unembedding caches (`~56.7 GB`) as well as raw benchmark corpora (`MRPC`, `PAWS`, `GSM8K`) are excluded via [`.gitignore`](../.gitignore).

## Contents

- [`P04_phase2_quotient/`](P04_phase2_quotient/) — `149` JSON experiment summaries + [`SHA256SUMS`](P04_phase2_quotient/SHA256SUMS)
- [`P04_phase1_content_quotient/`](P04_phase1_content_quotient/) — `8` Phase-1 JSON summaries + [`SHA256SUMS`](P04_phase1_content_quotient/SHA256SUMS)
- [`claim_audit/claims_p04.json`](claim_audit/claims_p04.json) — Structured claim ledger (`35` claims: `C1`–`C33`, `C20b`, `RETRACT-1`)
- [`claim_audit/argument_chain.json`](claim_audit/argument_chain.json) — `24`-claim logical dependency graph

## Integrity Check

```bash
(cd results/P04_phase1_content_quotient && sha256sum -c SHA256SUMS)
(cd results/P04_phase2_quotient && sha256sum -c SHA256SUMS)
```

See [`../docs/CLAIMS_AND_REGISTRY.md`](../docs/CLAIMS_AND_REGISTRY.md) for the human-readable claim table and [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for regenerating unshipped caches.
