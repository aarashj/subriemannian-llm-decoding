"""Per-model calibration: which unembedding variant reproduces the cached TRUE logits.

For each model: load the cached raw logits (p04_extract_logits.py chain, pre-softmax)
and the pre-norm hlast state at the same row; compare softmax(manual logits) against
the true p for two variants:
  raw:   logits = h_hat @ W_U^T
  gain:  logits = h_hat @ (W_U * diag(g))^T   (g = final norm weight, if the model has one)
(global scales cancel in the softmax). Extract the final-norm gain g from the pinned
safetensors snapshot (lazy, no model load). Output: per-model decision + gains.

Empirical finding 2026-11-05: pinned MiniCPM5-2B (LlamaForCausalLM, transformers 5.20.2)
computes logits = lm_head(h_pre) WITHOUT the final RMSNorm -> 'raw' is correct there.

Output: results/P04_phase2_quotient/unembed_variant_calibration.json
        results/P04_phase2_quotient/rmsnorm_gain_<slug>.npy (+ manifest) per model
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_hf_hub_dir, resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103

NORM_KEYS = [
    "model.norm.weight", "model.model.norm.weight", "ln_f.weight",
    "final_layer_norm.weight", "model.final_layernorm.weight",
    "model.decoder.final_layer_norm.weight", "gpt_neox.final_layer_norm.weight",
    "transformer.ln_f.weight", "model.model.final_layernorm.weight",
    "model.encoder.final_layer_norm.weight",
]

MODELS = {
    "qwen2.5_0.5b": "Qwen/Qwen2.5-0.5B",
    "qwen2.5_1.5b": "Qwen/Qwen2.5-1.5B",
    "qwen2.5_3b": "Qwen/Qwen2.5-3B",
    "glm_edge_1.5b": "THUDM/glm-edge-1.5b-chat",
    "tinyllama_1.1b": "TinyLlama/TinyLlama_v1.1",
    "ds_r1_llama_8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "smollm2_1.7b": "HuggingFaceTB/SmolLM2-1.7B",
    "opt_1.3b": "facebook/opt-1.3b",
    "mistral_7b": "mistralai/Mistral-7B-v0.1",
    "pythia_1.4b": "EleutherAI/pythia-1.4b",
    "gpt2_medium": "openai-community/gpt2-medium",
    "minicpm5_2b": "openbmb/MiniCPM5-2B",
}

HLAST = {
    "qwen2.5_0.5b": "mrpc_Qwen_Qwen2.5-0.5B_hlast.npy",
    "qwen2.5_1.5b": "mrpc_Qwen_Qwen2.5-1.5B_hlast.npy",
    "qwen2.5_3b": "mrpc_Qwen_Qwen2.5-3B_hlast.npy",
    "glm_edge_1.5b": "mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy",
    "tinyllama_1.1b": "mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy",
    "ds_r1_llama_8b": "mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy",
    "smollm2_1.7b": "mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy",
    "opt_1.3b": "mrpc_facebook_opt-1.3b_hlast.npy",
    "mistral_7b": "mrpc_mistralai_Mistral-7B-v0.1_hlast.npy",
    "pythia_1.4b": "mrpc_EleutherAI_pythia-1.4b_hlast.npy",
    "gpt2_medium": "mrpc_openai-community_gpt2-medium_hlast.npy",
    "minicpm5_2b": "mrpc_openbmb_MiniCPM5-2B_hlast.npy",
}

YLOG = {
    **{s: f"mrpc_{s}_y.npy" for s in MODELS if s != "minicpm5_2b"},
    "minicpm5_2b": "mrpc_minicpm5_2b_y.npy",
}


def find_snapshot(model_name: str) -> Path:
    hub = resolve_hf_hub_dir(model_name) / ("models--" + model_name.replace("/", "--"))
    snaps = sorted((hub / "snapshots").iterdir())
    return snaps[-1]


def load_norm_gain(snap: Path) -> tuple[np.ndarray, np.ndarray | None, str] | None:
    idxp = snap / "model.safetensors.index.json"
    if idxp.exists():
        idx = json.load(open(idxp, encoding="utf-8"))
        key = next((k for k in NORM_KEYS if k in idx["weight_map"]), None)
        if key is None:
            return None
        fname = idx["weight_map"][key]
        bkey = key[:-len(".weight")] + ".bias"
        bfname = idx["weight_map"].get(bkey)
    else:
        binp = snap / "pytorch_model.bin"
        if binp.exists():
            import torch
            try:
                sd = torch.load(binp, map_location="cpu", mmap=True, weights_only=True)
            except Exception:
                sd = torch.load(binp, map_location="cpu", weights_only=True)
            key = next((k for k in NORM_KEYS if k in sd), None)
            if key is None:
                return None
            g = sd[key].float().numpy()
            bkey = key[:-len(".weight")] + ".bias"
            bias = sd[bkey].float().numpy() if bkey in sd else None
            return g, bias, key
        from safetensors import safe_open
        sf = snap / "model.safetensors"
        fname = "model.safetensors"
        with safe_open(sf, framework="pt") as f:
            keys_all = list(f.keys())
        key = next((k for k in NORM_KEYS if k in keys_all), None)
        if key is None:
            return None
        bkey = key[:-len(".weight")] + ".bias"
        bfname = fname if bkey in keys_all else None
    from safetensors import safe_open
    with safe_open(snap / fname, framework="pt") as f:
        g = f.get_tensor(key).float().numpy()
    bias = None
    if bfname is not None:
        with safe_open(snap / bfname, framework="pt") as f:
            bias = f.get_tensor(key[:-len(".weight")] + ".bias").float().numpy()
    return g, bias, key


def softmax_kl(pm_logits: np.ndarray, p_true: np.ndarray) -> float:
    z = pm_logits - pm_logits.max()
    z = np.exp(z)
    pm = z / z.sum()
    return float((p_true * np.log((p_true + 1e-300) / (pm + 1e-300))).sum())


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    idx3 = rng.choice(5344, size=3, replace=False)
    rows = {}
    for slug, model_name in MODELS.items():
        try:
            hlast = np.asarray(np.load(resolve_paraphrase(HLAST[slug]), mmap_mode="r")[:5344], dtype=np.float32)
            ylog = np.load(resolve_paraphrase(YLOG[slug]), mmap_mode="r")
            W = np.load(resolve_phase2(f"W_U_{slug}.npy")).astype(np.float32)
            d = W.shape[1]
            snap = find_snapshot(model_name)
            gres = load_norm_gain(snap)
            g, bias, gkey = gres if gres is not None else (None, None, None)

            kl_raw, kl_gain = [], []
            for i in idx3:
                h = hlast[i].astype(np.float64)
                p_true_logits = ylog[i].astype(np.float64)
                z = np.exp(p_true_logits - p_true_logits.max())
                p_true = z / z.sum()
                # HF out.hidden_states[-1] is ALREADY post-final-norm; W_U @ h matches true logits directly.
                kl_raw.append(softmax_kl(W.astype(np.float64) @ h, p_true))
                if g is not None:
                    # Proper normalized + gained scale sqrt(d): RMSNorm if no bias, LayerNorm if bias present
                    if bias is not None:
                        hc = h - h.mean()
                        std = np.sqrt((hc * hc).mean() + 1e-5)
                        h_normed = (hc / std) * g.astype(np.float64) + bias.astype(np.float64)
                    else:
                        rms = np.sqrt((h * h).mean() + 1e-5)
                        h_normed = (h / rms) * g.astype(np.float64)
                    kl_gain.append(softmax_kl(W.astype(np.float64) @ h_normed, p_true))
            med_raw = float(np.median(kl_raw))
            med_gain = float(np.median(kl_gain)) if kl_gain else None
            variant = "raw" if (med_gain is None or med_raw <= med_gain) else "gain"
            if variant == "gain" and g is not None:
                gout = OUT / f"rmsnorm_gain_{slug}.npy"
                np.save(gout, g.astype(np.float32))
                (OUT / f"rmsnorm_gain_{slug}_manifest.json").write_text(
                    json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "source": str(snap),
                                "snapshot_revision": snap.name, "tensor": gkey,
                                "shape": list(g.shape), "variant_decision": variant,
                                "kl_raw_median": med_raw, "kl_gain_median": med_gain}, indent=2),
                    encoding="utf-8")
            rows[slug] = {"model": model_name, "variant": variant, "kl_raw_median": med_raw,
                          "kl_gain_median": med_gain, "has_final_norm_tensor": gkey is not None,
                          "has_bias": bias is not None, "norm_tensor": gkey, "snapshot": snap.name,
                          "cache_semantics": "post_final_norm (out.hidden_states[-1])" if variant == "raw" else "pre_final_norm"}
            print(f"{slug:16s} variant={variant:4s} KL_raw={med_raw:.2e} KL_gain={med_gain if med_gain is None else round(med_gain, 6)} "
                  f"norm_tensor={gkey} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            rows[slug] = {"model": model_name, "error": str(e)}
            print(f"{slug:16s} ERROR: {e}", flush=True)
    (OUT / "unembed_variant_calibration.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "script": "scripts/p04_unembed_calibration.py",
                    "note": "Calibrates cached hlast (out.hidden_states[-1], already post-final-norm in HF CausalLMs) "
                            "vs hypothetical re-application of final LayerNorm/RMSNorm (including sqrt(d) scale and bias when present).",
                    "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
