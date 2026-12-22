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
Open [`notebooks/run_on_cloud.ipynb`](notebooks/run_on_cloud.ipynb) and run all cells — it auto-detects Kaggle/Colab/Local, installs `kvpress` via `pip` without modifying pre-installed PyTorch, runs `pytest`, executes the Math500 sweep, and renders all diagnostic plots inline.
