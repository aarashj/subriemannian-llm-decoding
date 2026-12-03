"""Prepare the P04 benchmark text indices locally from public HuggingFace datasets.

Generates without bundling raw corpus copies in the repository:
  1. results/paraphrase_classes/mrpc_texts.json   (5,344 texts, 2,753 positive pairs)
  2. results/paraphrase_classes/paws_texts.json   (5,787 texts, 3,000 positive pairs)
  3. data/gsm8k_sample_100.json                   (100 test questions via gsm8k_sample_100_indices.json)

Usage:
  python scripts/p04_prepare_datasets.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PC_OUT = ROOT / "results" / "paraphrase_classes"
DATA_DIR = ROOT / "data"


def _dedup_pairs(texts: list[str], pairmap: list[tuple[str, str]]) -> dict:
    uniq = list(dict.fromkeys(texts))
    idx = {t: i for i, t in enumerate(uniq)}
    pairs = [[idx[a], idx[b]] for a, b in pairmap if a in idx and b in idx]
    return {"texts": uniq, "pairs": pairs}


def iter_mrpc_positive_pairs(
    splits: tuple[str, ...] = ("train", "validation"),
) -> tuple[list[tuple[str, str]], int]:
    """Load positive MRPC sentence pairs from SetFit/mrpc (compatible with datasets 5.x)."""
    from datasets import load_dataset

    pairmap: list[tuple[str, str]] = []
    total_rows = 0
    for split in splits:
        ds = load_dataset("SetFit/mrpc", split=split)
        total_rows += len(ds)
        for r in ds:
            if r["label"] == 1:
                pairmap.append((r["text1"], r["text2"]))
    return pairmap, total_rows


def _load_paws_train():
    """Load google-research-datasets/paws labeled_final train split robustly."""
    from datasets import load_dataset

    parquet_rel = "labeled_final/train-00000-of-00001.parquet"
    try:
        return load_dataset(
            "google-research-datasets/paws",
            data_files={"train": parquet_rel},
            split="train",
        )
    except Exception:
        # Recover if a local HF snapshot pointer is corrupted or 0 bytes on Windows.
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory() as td:
            pq_path = hf_hub_download(
                "google-research-datasets/paws",
                parquet_rel,
                repo_type="dataset",
                local_dir=td,
                force_download=True,
            )
            return load_dataset(
                "parquet",
                data_files={"train": pq_path},
                split="train",
                cache_dir=td,
            ).to_list()


def iter_paws_positive_pairs(
    max_pairs: int | None = None,
) -> tuple[list[tuple[str, str]], int]:
    """Load positive PAWS labeled_final train pairs, optionally capped at max_pairs."""
    ds = _load_paws_train()
    pairmap: list[tuple[str, str]] = []
    total_rows = len(ds)
    for r in ds:
        if r["label"] == 1:
            pairmap.append((r["sentence1"], r["sentence2"]))
            if max_pairs is not None and len(pairmap) >= max_pairs:
                break
    return pairmap, total_rows


def _write_paraphrase_index(out: Path, pairmap: list[tuple[str, str]]) -> Path:
    texts = [t for a, b in pairmap for t in (a, b)]
    out.parent.mkdir(parents=True, exist_ok=True)
    obj = _dedup_pairs(texts, pairmap)
    out.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    print(f"{out.name}: {len(obj['texts'])} texts, {len(obj['pairs'])} pairs -> {out}")
    return out


def build_mrpc_texts(out_dir: Path = PC_OUT) -> Path:
    """Materialize MRPC unique texts and positive pair indices without shipping raw text."""
    pairmap, _ = iter_mrpc_positive_pairs(("train", "validation"))
    return _write_paraphrase_index(out_dir / "mrpc_texts.json", pairmap)


def build_paws_texts(out_dir: Path = PC_OUT, max_pairs: int = 3000) -> Path:
    """Materialize PAWS unique texts and positive pair indices without shipping raw text."""
    pairmap, _ = iter_paws_positive_pairs(max_pairs=max_pairs)
    return _write_paraphrase_index(out_dir / "paws_texts.json", pairmap)


def build_gsm8k_sample(data_dir: Path = DATA_DIR) -> Path:
    from datasets import load_dataset

    spec = json.loads((data_dir / "gsm8k_sample_100_indices.json").read_text(encoding="utf-8"))
    ds = load_dataset(spec["dataset"], spec["config"], split=spec["split"])
    rows = [
        {
            "question": ds[idx]["question"],
            "answer": ds[idx]["answer"],
            "gsm8k_index": int(idx),
        }
        for idx in spec["indices"]
    ]
    out = data_dir / "gsm8k_sample_100.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"gsm8k_sample_100.json: {len(rows)} questions -> {out}")
    return out


def main() -> None:
    build_mrpc_texts()
    build_paws_texts()
    build_gsm8k_sample()


if __name__ == "__main__":
    main()
