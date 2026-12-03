# Formal Verification (`Lean v4.35.0`)

Machine-checked algebraic and differential-geometric identities supporting the paper are formalized in Core Lean 4 (zero `sorry`, zero Mathlib dependencies, standard axioms `propext`, `Classical.choice`, `Quot.sound` only).

## Contents

- [`P04_SubRiemannian.lean`](P04_SubRiemannian.lean) — **58** kernel-checked main theorems (`43` appendix theorems `P04-L1..L16`, `7` future-work theorems `P04-L17..L18`, and `8` audit-closure theorems `P04-L19a..h`)
- [`lean-toolchain`](lean-toolchain) — Pinned Lean toolchain (`leanprover/lean4:v4.35.0`)
- [`lakefile.toml`](lakefile.toml) & [`lake-manifest.json`](lake-manifest.json) — Lake build configuration
- [`lean4_verification_report.json`](lean4_verification_report.json) — Machine-generated theorem and axiom report

## Verification

```bash
# Direct kernel check (from repo root)
lean -j 1 -DwarningAsError=true formal/P04_SubRiemannian.lean

# Or build via Lake (from formal/)
lake build
```

See [`../docs/FORMAL_VERIFICATION.md`](../docs/FORMAL_VERIFICATION.md) for the complete theorem inventory and Lean-to-$\mathbb{R}$ transfer notes.
