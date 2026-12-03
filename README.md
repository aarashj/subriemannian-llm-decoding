<div align="center">

<h1>Sub-Riemannian Geometry of LLM Decoding</h1>

**Non-Involutive Fisher Bundles and Bracket Steering**

Arash Jakfar · [Paper (PDF)](paper/manuscript.pdf) · [Lean 4 Proofs](formal/README.md) · [Scripts](scripts/README.md) · [Results](results/README.md) · [Docs](docs/README.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24797744.svg)](https://doi.org/10.5281/zenodo.24797744)
[![CI](https://github.com/aarashj/subriemannian-llm-decoding/actions/workflows/ci.yml/badge.svg)](https://github.com/aarashj/subriemannian-llm-decoding/actions/workflows/ci.yml)
[![Lean v4.35.0](https://img.shields.io/badge/Lean_4-v4.35.0_%7C_58_theorems_%7C_0_sorry-2ea44f.svg)](formal/README.md)
[![Python 3.10-3.13](https://img.shields.io/badge/Python-3.10--3.13-3776AB.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## What This Paper Is About

At the final step of every decoding pass, a language model condenses a high-dimensional hidden state into a next-token probability distribution. Much of interpretability reads this readout as a static belief, leaving open a deeper geometric question: which directions in hidden space genuinely move the model's decision, and how do those active directions connect across neighboring states?

Pulling the output Fisher metric back onto the hidden-state sphere reveals that local sensitivity concentrates inside a remarkably thin active subspace, while almost all orthogonal directions remain momentarily silent. Across diverse architectures and text domains, these local active planes consistently fail to close into smooth surfaces: alternating steps along the strongest output-changing directions twist out of the plane into a fresh direction—the signature of a **sub-Riemannian** geometry with coherent local holonomy rather than a flat manifold. Far from being noise, this Lie-bracket twist acts as a causally effective steering channel that shifts next-token decisions much more strongly than standard global contrast vectors, while the entropy-guided steering field itself behaves largely as a smooth downhill potential flow. All empirical findings are reported transparently as exploratory measurements—distinguishing cross-family geometry from deeper single-model interventions—alongside machine-checked formal proofs of the underlying algebraic identities.

<p align="center">
  <img src="assets/geometry_overview.png" alt="Sub-Riemannian decoding geometry schematic" width="760">
</p>

## Quick Start

```bash
git clone https://github.com/aarashj/subriemannian-llm-decoding.git
cd subriemannian-llm-decoding
pip install -e ".[dev]"

# Verify Lean 4 proofs, SHA-256 checksums, and CPU smoke tests
lean -j 1 -DwarningAsError=true formal/P04_SubRiemannian.lean
pytest -v tests/
```

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`paper/manuscript.pdf`](paper/manuscript.pdf) | Compiled paper PDF |
| [`formal/`](formal/README.md) | Lean `v4.35.0` formal proofs (`58` theorems, `0` `sorry`) and Lake configuration |
| [`scripts/`](scripts/README.md) | Experiment, extraction, steering, and reproduction commands |
| [`src/token_topology/`](src/token_topology/) | Shared runtime (`config`, `hardware`, `steering_utils`, `connection_audit`, `extraction/`) |
| [`results/`](results/README.md) | SHA-256-verified JSON result ledgers and claim registry |
| [`tests/`](tests/) | Fast CPU smoke tests (`pytest -v tests/`) |
| [`docs/`](docs/README.md) | Reproducibility guide, formal verification index, preregistrations, and audit notes |

## Citation

Please cite this work via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@misc{jakfar2026subriemannian,
  author       = {Jakfar, Arash},
  title        = {Sub-Riemannian Geometry of LLM Decoding: Non-Involutive Fisher Bundles and Bracket Steering},
  year         = {2026},
  doi          = {10.5281/zenodo.24797744},
  url          = {https://github.com/aarashj/subriemannian-llm-decoding},
  howpublished = {Code, Lean 4 formalization, and verified artifact release}
}
```
