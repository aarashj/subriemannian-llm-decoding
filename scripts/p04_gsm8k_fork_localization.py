"""P04 C33: GSM8K reasoning-fork localization of the vortex index (Bellman-Hodge axis 5).

Measures, on DeepSeek-R1-Distill-Llama-8B (pinned revision, cached weights), for 100 GSM8K
test questions with greedy chain-of-thought rollouts, whether the vortex index
kappa_23 = (lam_3/lam_2)/(1 - lam_3/lam_2) and the local top-64 entropy H concentrate at
reasoning-fork tokens. Fork tokens = sentence-initial discourse markers
{wait, however, alternatively, actually, instead, but, let} and newline steps; arithmetic
operator tokens {+ - * / = ( )} are tracked separately. A second, descriptive question-level
analysis compares mean/max kappa_23 and H between solved and unsolved questions.

Convention: p = softmax(W_U @ h_last) with the pre-final-LN last-layer hidden state, exactly
as the cached (h, p, W_U) triples (P04-D-018b); per-step stats are computed inside the
generation hook (float32, top-64, tangent-projected svdvals, torch-only), so ~6 scalars per
step are stored. The true emitted token comes from the model itself.

Design (2026-11-06 v2, per Nutzer-Vorgabe effektiv/incrementell/robust):
  * efficient: torch-only per-step stats (no numpy in the hook), svdvals instead of full SVD,
    generation stops 20 tokens after the "####" answer marker (no 2048 truncation),
    two shards on both GPUs (--gpu 0/1, --lo/--hi).
  * incremental: per-question JSONL checkpoint per shard; resume skips questions already
    checkpointed; --merge combines both shards into the final JSON + flat .npy.
  * robust: try/except per question (errors are checkpointed), progress prints, per-question
    trace text stored for verification.

Usage:
  .venv/Scripts/python.exe scripts/p04_gsm8k_fork_localization.py --gpu 0 --lo 0 --hi 50
  .venv/Scripts/python.exe scripts/p04_gsm8k_fork_localization.py --gpu 1 --lo 50 --hi 100
  .venv/Scripts/python.exe scripts/p04_gsm8k_fork_localization.py --merge

Output: results/P04_phase2_quotient/gsm8k_fork_checkpoint_<lo>-<hi>.jsonl (per shard)
        results/P04_phase2_quotient/gsm8k_fork_localization.json + gsm8k_fork_steps.npy (merge)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.steering_utils import get_final_norm, local_fisher_from_pre_state

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
MAX_NEW = 2048
M_TOP = 64
STOP_MARGIN = 20  # tokens generated after "####" before stopping

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
REVISION = "6a6f4aa4197940add57724a7707d069478df56b1"  # pinned in mrpc_*_manifest.json (2026-11-04)

FORK_MARKERS = ("wait", "however", "alternatively", "actually", "instead", "but", "let")
OPERATOR_CHARS = set("+-*/=()")


class StopAfterHash(torch.nn.Module):
    def __init__(self, tokenizer, margin: int = STOP_MARGIN):
        super().__init__()
        self.tokenizer = tokenizer
        self.margin = margin

    def forward(self, input_ids: torch.LongTensor, scores, **kwargs) -> bool:
        ids = input_ids[0]
        tail = ids[-40:]
        text = self.tokenizer.decode(tail, skip_special_tokens=True)
        if "####" not in text:
            return False
        after = text.split("####", 1)[1]
        n_after = len(self.tokenizer.encode(after, add_special_tokens=False))
        return n_after >= self.margin


def answer_of(text: str) -> float | None:
    m = re.search(r"####\s*(-?\d+(?:[.,]\d+)?)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    m = re.search(r"\\boxed\{\s*(-?\d+(?:[.,]\d+)?)\s*\}", text)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", text)
    return float(nums[-1].replace(",", "")) if nums else None


def gold_of(answer_field: str) -> float | None:
    m = re.search(r"####\s*(-?\d+(?:[.,]\d+)?)", answer_field)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", answer_field)
    return float(nums[-1].replace(",", "")) if nums else None


def load_gsm8k_sample() -> list[dict]:
    sample_path = ROOT / "data" / "gsm8k_sample_100.json"
    if sample_path.exists():
        return json.loads(sample_path.read_text(encoding="utf-8"))
    from p04_prepare_datasets import build_gsm8k_sample

    build_gsm8k_sample(ROOT / "data")
    return json.loads(sample_path.read_text(encoding="utf-8"))


def run_shard(gpu: int, lo: int, hi: int) -> None:
    t0 = time.time()
    qs = load_gsm8k_sample()
    ckpt_path = OUT / f"gsm8k_fork_checkpoint_{lo}-{hi}.jsonl"
    done = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["q"])

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=False)
    # physical GPU is selected via CUDA_VISIBLE_DEVICES at launch; always use ordinal 0 here
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=0)
    model = bundle.model
    final_norm = get_final_norm(model)
    tok = bundle.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = model.device
    WU = model.lm_head.weight.detach().float().to(dev)  # (V, d)

    def make_hook(rec: list):
        def hook(mod, inp, out):
            h_last = out.float()[:, -1, :]  # (1, d) pre-final-norm decoder output
            st = local_fisher_from_pre_state(h_last, WU, final_norm, m_top=M_TOP, r_act=1)
            lam = st["S"][0].double() ** 2
            lam2 = lam[1] if lam.shape[0] > 1 else torch.zeros((), dtype=torch.float64, device=dev)
            lam3 = lam[2] if lam.shape[0] > 2 else torch.zeros((), dtype=torch.float64, device=dev)
            rho32 = lam3 / (lam2 + 1e-30)
            kappa23 = torch.where(rho32 < 1.0, rho32 / (1.0 - rho32 + 1e-12), torch.zeros_like(rho32))
            pm = st["topv"][0].double()
            H = st["H"][0]
            margin = st["delta12"][0]
            r_eff = (lam.sum() ** 2) / ((lam ** 2).sum() + 1e-30)
            rec.append([float(kappa23), float(H), float(margin), float(pm[0]), float(r_eff),
                        int(st["topi"][0, 0].item())])
            return out
        return hook

    with ckpt_path.open("a", encoding="utf-8") as f:
        for qi in range(lo, min(hi, len(qs))):
            if qi in done:
                continue
            q = qs[qi]
            try:
                msgs = [
                    {"role": "system", "content": "You are a helpful math assistant. Solve the problem step by step and end with the final numeric answer in the exact format '#### <number>'."},
                    {"role": "user", "content": q["question"]},
                ]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(prompt, return_tensors="pt").to(dev)
                rec: list = []
                handle = bundle.decoder_layers[-1].register_forward_hook(make_hook(rec))
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
                                         pad_token_id=tok.pad_token_id, use_cache=True,
                                         stopping_criteria=torch.nn.ModuleList([StopAfterHash(tok)]))
                handle.remove()
                toks = gen[0, enc["input_ids"].shape[1]:]
                texts = [tok.decode([int(t)]) for t in toks]
                trace = tok.decode(toks, skip_special_tokens=True)
                pred = answer_of(trace)
                gold = gold_of(q["answer"])
                solved = (pred is not None and gold is not None and abs(pred - gold) < 1e-6)
                steps = []
                for j, (r, tx) in enumerate(zip(rec, texts)):
                    tl = tx.strip().lower()
                    steps.append([j, 1.0 if (tl in FORK_MARKERS or tx == "\n") else 0.0,
                                  1.0 if tx.strip() in OPERATOR_CHARS else 0.0,
                                  r[0], r[1], r[2], r[3], r[4]])
                row = {"q": qi, "n_steps": len(steps), "solved": solved, "pred": pred, "gold": gold,
                       "mean_kappa23": float(np.mean([s[3] for s in steps])) if steps else 0.0,
                       "max_kappa23": float(np.max([s[3] for s in steps])) if steps else 0.0,
                       "mean_H": float(np.mean([s[4] for s in steps])) if steps else 0.0,
                       "trace": trace, "steps": steps, "error": None}
            except Exception as e:  # robust: checkpoint the error, continue
                row = {"q": qi, "n_steps": 0, "solved": False, "pred": None, "gold": gold_of(q["answer"]),
                       "mean_kappa23": 0.0, "max_kappa23": 0.0, "mean_H": 0.0, "trace": "",
                       "steps": [], "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (qi + 1) % 10 == 0:
                print(f"gpu{gpu} q {qi+1}/{hi} ({time.time()-t0:.0f}s)", flush=True)
    print(f"gpu{gpu} shard {lo}-{hi} done in {time.time()-t0:.0f}s", flush=True)


def merge() -> None:
    t0 = time.time()
    rows = []
    for ck in sorted(OUT.glob("gsm8k_fork_checkpoint_*.jsonl")):
        for line in ck.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("error"):
                    print(f"WARN q {r['q']} error: {r['error']}")
                rows.append(r)
    rows.sort(key=lambda r: r["q"])
    all_steps = []
    for r in rows:
        for s in r["steps"]:
            all_steps.append([r["q"], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    arr = np.array(all_steps, dtype=np.float64)
    kappa, H, fork = arr[:, 4], arr[:, 5], arr[:, 2].astype(bool)
    op = arr[:, 3].astype(bool)
    qids = arr[:, 0].astype(int)
    n_fork = int(fork.sum())
    obs_contrast = float(kappa[fork].mean() - kappa[~fork].mean()) if n_fork and (~fork).sum() else 0.0
    obs_contrast_H = float(H[fork].mean() - H[~fork].mean()) if n_fork and (~fork).sum() else 0.0
    q90 = float(np.quantile(kappa, 0.9))
    frac_top_fork = float((kappa[fork] >= q90).mean()) if n_fork else 0.0
    frac_top_nonfork = float((kappa[~fork] >= q90).mean()) if (~fork).sum() else 0.0
    op_contrast = float(kappa[op].mean() - kappa[~op].mean()) if op.sum() and (~op).sum() else 0.0
    rng = np.random.default_rng(SEED + 31)
    nulls = []
    for _ in range(2000):
        shuf = fork.copy()
        for q in np.unique(qids):
            m = qids == q
            shuf[m] = rng.permutation(shuf[m])
        if shuf.sum() and (~shuf).sum():
            nulls.append(float(kappa[shuf].mean() - kappa[~shuf].mean()))
    nulls = np.array(nulls)
    z_contrast = float((obs_contrast - nulls.mean()) / (nulls.std() + 1e-12))

    solved = np.array([r["solved"] for r in rows], dtype=bool)
    mean_k = np.array([r["mean_kappa23"] for r in rows])
    max_k = np.array([r["max_kappa23"] for r in rows])
    mean_h = np.array([r["mean_H"] for r in rows])
    diff_k = float(mean_k[solved].mean() - mean_k[~solved].mean()) if solved.any() and (~solved).any() else 0.0
    diff_h = float(mean_h[solved].mean() - mean_h[~solved].mean()) if solved.any() and (~solved).any() else 0.0
    perm_diffs = []
    for _ in range(5000):
        sh = rng.permutation(solved)
        if sh.any() and (~sh).any():
            perm_diffs.append(float(mean_k[sh].mean() - mean_k[~sh].mean()))
    perm_diffs = np.array(perm_diffs)
    z_solved = float((diff_k - perm_diffs.mean()) / (perm_diffs.std() + 1e-12))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_gsm8k_fork_localization.py",
        "spec": "C33: do kappa_23 vortices and local entropy concentrate at reasoning-fork tokens in greedy GSM8K rollouts (R1-Distill-8B)?",
        "model": MODEL, "revision": REVISION, "precision": "bfloat16",
        "n_questions": len(rows), "n_error": int(sum(1 for r in rows if r.get("error"))),
        "max_new_tokens": MAX_NEW, "stop_margin": STOP_MARGIN,
        "prompt_format": "chat template (system: 'solve step by step, end with #### <number>')",
        "gpus": "0+1 (shards 0-50/50-100)",
        "convention": "p = softmax(lm_head(final_norm(h_pre))), pulled back to T_{h_pre} via J_N(h_pre)^T",
        "fork_markers": list(FORK_MARKERS) + ["<newline>"],
        "fork_concentration": {
            "n_steps_total": int(len(all_steps)),
            "fork_rate": round(float(fork.mean()), 4), "n_fork": n_fork,
            "mean_kappa23_fork": round(float(kappa[fork].mean()), 4) if n_fork else None,
            "mean_kappa23_nonfork": round(float(kappa[~fork].mean()), 4) if (~fork).sum() else None,
            "contrast_fork_minus_nonfork": round(obs_contrast, 4),
            "contrast_z_vs_stratified_shuffle": round(z_contrast, 2),
            "mean_H_fork": round(float(H[fork].mean()), 4) if n_fork else None,
            "mean_H_nonfork": round(float(H[~fork].mean()), 4) if (~fork).sum() else None,
            "H_contrast": round(obs_contrast_H, 4),
            "frac_kappa23_ge_q90_at_fork": round(frac_top_fork, 4),
            "frac_kappa23_ge_q90_at_nonfork": round(frac_top_nonfork, 4),
            "kappa23_q90": round(q90, 4),
            "operator_token_contrast": round(op_contrast, 4),
        },
        "solved_vs_unsolved": {
            "solved_rate": round(float(solved.mean()), 3),
            "mean_kappa23_solved": round(float(mean_k[solved].mean()), 4) if solved.any() else None,
            "mean_kappa23_unsolved": round(float(mean_k[~solved].mean()), 4) if (~solved).any() else None,
            "diff_mean_kappa23": round(diff_k, 4),
            "diff_z_vs_permutation": round(z_solved, 2),
            "mean_H_solved": round(float(mean_h[solved].mean()), 4) if solved.any() else None,
            "mean_H_unsolved": round(float(mean_h[~solved].mean()), 4) if (~solved).any() else None,
            "diff_mean_H": round(diff_h, 4),
        },
        "per_question": [{k: r[k] for k in ("q", "n_steps", "solved", "pred", "gold",
                                           "mean_kappa23", "max_kappa23", "mean_H", "error")} for r in rows],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT / "gsm8k_fork_localization.json"
    steps_path = OUT / "gsm8k_fork_steps.npy"
    np.save(steps_path, arr)
    result["sha256_steps"] = hashlib.sha256(steps_path.read_bytes()).hexdigest()
    result["sha256_script"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("fork_concentration", "solved_vs_unsolved", "elapsed_sec")},
                     indent=1, ensure_ascii=False), flush=True)


def derive_h_z() -> None:
    """Derive the missing solved-vs-unsolved permutation z for the H contrast.

    The merge step computed diff_z_vs_permutation for kappa_23 only (z = -0.77);
    the H contrast (diff_mean_H = -0.2557, z = -4.92) was cited in claim C33 but
    never persisted. Replays the EXACT rng stream of merge() (SEED+31, fork-shuffle
    loop first, then 5000 solved permutations) from the stored .npy + per_question
    rows, so the derived z is the value the original run would have produced.
    """
    data = json.load(open(OUT / "gsm8k_fork_localization.json", encoding="utf-8"))
    arr = np.load(OUT / "gsm8k_fork_steps.npy")
    qids = arr[:, 0].astype(int)
    fork = arr[:, 2].astype(bool)
    rows = data["per_question"]
    solved = np.array([r["solved"] for r in rows], dtype=bool)
    mean_h = np.array([r["mean_H"] for r in rows])
    diff_h = float(mean_h[solved].mean() - mean_h[~solved].mean())
    stored_diff = data["solved_vs_unsolved"]["diff_mean_H"]
    assert abs(diff_h - stored_diff) < 5e-5, f"per_question diff {diff_h} != stored {stored_diff}"
    rng = np.random.default_rng(SEED + 31)
    for _ in range(2000):  # replay the fork-shuffle loop exactly (advances the stream)
        shuf = fork.copy()
        for q in np.unique(qids):
            m = qids == q
            shuf[m] = rng.permutation(shuf[m])
        if not (shuf.sum() and (~shuf).sum()):
            pass
    perm_diffs_h = []
    for _ in range(5000):
        sh = rng.permutation(solved)
        if sh.any() and (~sh).any():
            perm_diffs_h.append(float(mean_h[sh].mean() - mean_h[~sh].mean()))
    perm_diffs_h = np.array(perm_diffs_h)
    z_h = float((diff_h - perm_diffs_h.mean()) / (perm_diffs_h.std() + 1e-12))
    data["solved_vs_unsolved"]["diff_z_H_vs_permutation"] = round(z_h, 2)
    data.setdefault("derived_fields", []).append({
        "field": "solved_vs_unsolved.diff_z_H_vs_permutation",
        "script": "scripts/p04_gsm8k_fork_localization.py --derive-h-z",
        "method": "same permutation procedure as diff_z_vs_permutation (5000 permutations of solved, "
                  "rng stream replayed identically from gsm8k_fork_steps.npy)",
        "derived_from": "gsm8k_fork_localization.json per_question rows (mean_H, solved)",
    })
    out_path = OUT / "gsm8k_fork_localization.json"
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"diff_mean_H={diff_h:.4f}  z_H={z_h:.4f} (stored as {round(z_h, 2)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=100)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--derive-h-z", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge()
    elif args.derive_h_z:
        derive_h_z()
    else:
        run_shard(args.gpu, args.lo, args.hi)
