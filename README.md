# CurDKV for Long-CoT Reasoning (`curdkv-reasoning`)

Standalone, lightweight implementation and long Chain-of-Thought (CoT) reasoning benchmark for **CurDKV** (NeurIPS 2025, [arXiv:2509.15038](https://arxiv.org/abs/2509.15038) — *Value-Guided KV Compression for LLMs via Approximated CUR Decomposition*) built on top of `kvpress` (`pip install kvpress`).

## Highlights
- **Faithful `CurDKVPress` (`src/curdkv_press.py`)**: Subclasses `kvpress.ScorerPress` implementing Gaussian random projection ($G \in \mathbb{R}^{d \times r}, r=20$), key/value approximate leverage scores ($\ell_j^{(K)} = \|\tilde{K}_j\|_2^2$, $\ell_j^{(V)} = \|\tilde{V}_j\|_2^2$), multiplicative fusion, float32 score accumulation (fp16/bf16 safe), and attention-sink preservation.
- **Long-CoT `ReasoningCurDKVPress` (`src/curdkv_press.py`)**: Targets decoding-phase **repetition loops** and **silent collapse** under multi-round `kvpress.DecodingPress` via:
  1. **Chronological KV order preservation** (`preserve_order=True`) across compression rounds,
  2. **Dual protected zones** (`prompt_anchor_tokens` prefix + `recent_window_size` active CoT tail) with tight-budget safety clamping,
  3. **Median-normalized log-domain K/V fusion** with value emphasis to dampen heavy-tailed norm outlier spikes,
  4. **Gentle exponential recency decay** favoring fresher intermediate derivations.
- **Cross-Platform by Construction**: Runs identically on **Local Mac (Apple Silicon MPS)**, **Kaggle (2× T4)**, **Google Colab (T4/L4/A100)**, and **CPU**. Always defaults to `attn_implementation="sdpa"`, never installs `flash-attn`, never clones `NVIDIA/kvpress`, and guards all CUDA-specific APIs.

## Repository Layout
```text
curdkv-reasoning/
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── __init__.py
│   └── curdkv_press.py
├── experiments/
│   ├── reasoning_probe.py
│   └── plot_results.py
├── notebooks/
│   └── run_on_cloud.ipynb
├── tests/
│   └── test_curdkv_press.py
└── results/
```

## Quickstart

### 1. Local Install (Apple Silicon MPS / Linux CUDA / CPU)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 2. Run Math500 Long-CoT Decoding Probe
```bash
# Quick offline pipeline smoke test (tiny random-weight model, ~15s)
python experiments/reasoning_probe.py \
  --tiny-mock-model --methods baseline curdkv reasoning_curdkv \
  --target-sizes 24 40 --compression-interval 16 --max-new-tokens 64 \
  --run-name smoke_check

# Real Math500 long-CoT probe (runs smoothly on Mac MPS or T4/L4/A100)
python experiments/reasoning_probe.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --methods baseline curdkv reasoning_curdkv streaming_llm knorm \
  --target-sizes 256 512 1024 \
  --compression-interval 128 \
  --num-samples 50 \
  --max-new-tokens 1536 \
  --run-name math500_r1_1p5b

# Generate all 4 diagnostic figures in results/
python experiments/plot_results.py --run-name math500_r1_1p5b
```

### 3. 1-Click Cloud Run (Kaggle 2× T4 / Google Colab)
Open [`notebooks/run_on_cloud.ipynb`](notebooks/run_on_cloud.ipynb) and run all cells — it auto-detects Kaggle/Colab/Local, installs `kvpress` via `pip` without modifying pre-installed PyTorch (and upgrades `fire>=0.7.0` separately on Python 3.13+), runs `pytest`, executes the Math500 sweep with live unbuffered logs + `--resume` checkpointing, and renders all diagnostic plots inline.

#### Parallel 2× T4 Execution on Kaggle
Models `<= 3B` stay on a single GPU by default (pass `--multi-gpu` only when sharding larger models). On Kaggle 2× T4, you can run two independent jobs in parallel on `cuda:0` and `cuda:1` — **always use distinct `--run-name` values** so the two jobs do not overwrite each other's `_traces.jsonl` / `_summary.json` files:
```bash
python -u experiments/reasoning_probe.py --device cuda:0 --run-name math500_gpu0 --resume \
  --methods baseline curdkv curdkv_zones_only curdkv_prop_zones --target-sizes 256 512 1024 &
python -u experiments/reasoning_probe.py --device cuda:1 --run-name math500_gpu1 --resume \
  --methods reasoning_curdkv reasoning_curdkv_prop streaming_llm knorm --target-sizes 256 512 1024 &
wait
```

#### Isolated Ablation Presets
`experiments/reasoning_probe.py` includes isolated ablation presets (all honoring `--no-preserve-order` and explicit CLI overrides such as `--prompt-anchor-ratio`, `--recent-window-ratio`, `--recency-decay`):
- `curdkv_stochastic` — VaSE-inspired ablation resampling a fresh Gaussian projection matrix `G_t` on every eviction step (`resample_projection=True`)
- `curdkv_zones_only` — fixed zones `(32, 64)`, raw `k_lev * v_lev` ranking (`score_smoothing="none"`, `1.0/1.0` weights, `recency_decay=0.0`)
- `curdkv_log_only` — log smoothing (`0.4/0.6` weights), sinks only (`num_sink_tokens=4`), `recency_decay=0.0`
- `curdkv_recency_only` — exponential `recency_decay=0.0005` only, sinks only, raw `1.0/1.0` ranking
- `curdkv_prop_zones` — budget-proportional zones (`prompt_anchor_ratio=0.05`, `recent_window_ratio=0.12`), raw `1.0/1.0` ranking
- `curdkv_prop_stochastic` — budget-proportional zones `(0.05, 0.12)` + resampled `G_t` (`resample_projection=True`), raw `1.0/1.0` ranking
- `curdkv_pp` / `curdkv_pp_stochastic` — dynamic full-prompt pinning (`0..prompt_len-1`, zero extra recent window) + pure CurDKV scoring (deterministic vs. resampled `G_t`), apples-to-apples with `random_pp`
- `random_pp` — *Random Attention* baseline (`arXiv:2609.03430`): full prompt pinned per problem + independent per-KV-head uniform random eviction of generated trace tokens
- `random_prop` — exact `5% + 12%` proportional zone parity with `curdkv_prop_zones` + per-KV-head uniform random middle eviction
- `div_curdkv` — redundancy-aware CurDKV (`DivCurDKVPress`: proportional zones + resampled `G_t` + thresholded unrotated-`V` `future_max` cosine redundancy damping)
- `reasoning_curdkv_prop` — budget-proportional zones `(0.05, 0.12)` + log smoothing + recency decay
