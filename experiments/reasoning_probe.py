#!/usr/bin/env python3
"""Math500 Long-CoT Decoding-Phase KV Compression Benchmark & Failure-Mode Probe.

Evaluates ``CurDKVPress``, ``ReasoningCurDKVPress``, and ``kvpress`` baselines wrapped
in ``kvpress.DecodingPress`` during long Chain-of-Thought (CoT) generation on Math500.

Cross-platform design:
  - Runs identically on Local Mac (Apple Silicon MPS), Kaggle (2x T4), Google Colab
    (T4/L4/A100), and CPU.
  - Always uses ``attn_implementation="sdpa"`` (never requires ``flash-attn``).
  - Guards all CUDA-specific APIs (``bitsandbytes``, ``torch.cuda.Event``, CUDA memory
    stats) behind explicit device checks.

Example usage:
  # Local Mac MPS quick probe with DeepSeek-R1-Distill-Qwen-1.5B
  python experiments/reasoning_probe.py \
      --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
      --methods baseline curdkv reasoning_curdkv streaming_llm \
      --target-sizes 256 512 \
      --num-samples 20 --max-new-tokens 1024

  # Fast offline end-to-end smoke test (no HF download required)
  python experiments/reasoning_probe.py --tiny-mock-model --num-samples 4 \
      --target-sizes 32 --compression-interval 16 --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from kvpress import DecodingPress, KnormPress, RandomPress, StreamingLLMPress
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

# Allow running directly as `python experiments/reasoning_probe.py` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.curdkv_press import (  # noqa: E402
    CurDKVPress,
    DivCurDKVPress,
    ProtectedRandomPress,
    ReasoningCurDKVPress,
)

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    HAS_SYMPY = True
except Exception:
    HAS_SYMPY = False


# ---------------------------------------------------------------------------
# Cross-platform device, dtype, quantization, and timing helpers
# ---------------------------------------------------------------------------


def resolve_device(requested: str = "auto") -> torch.device:
    """Select best available accelerator or honor explicit user request (e.g., ``cuda:0``, ``cuda:1``)."""
    req = requested.strip().lower()
    if req != "auto":
        dev = torch.device(req)
        if dev.type not in ("cuda", "mps", "cpu"):
            raise ValueError(f"Unsupported device={requested!r}. Use auto, cuda, cuda:<idx>, mps, or cpu.")
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    """Pick a safe, fast compute dtype for CUDA (T4/L4/A100), Apple MPS, or CPU."""
    req = requested.lower()
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if req != "auto":
        if req not in mapping:
            raise ValueError(f"Unsupported dtype={requested!r}. Choose from auto, fp16, bf16, fp32.")
        return mapping[req]

    if device.type == "cuda":
        # Prefer bf16 on Ampere/Ada/Hopper (L4/A100), fp16 on Turing (T4)
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def clear_device_cache(device: torch.device) -> None:
    """Release cached allocator memory safely on CUDA, MPS, or CPU."""
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


class DeviceProfiler:
    """Guarded wall-clock timer & peak memory tracker for CUDA (including indexed cuda:N), MPS, and CPU."""

    def __init__(self, device: torch.device):
        self.device = device
        self.elapsed_s: float = 0.0
        self.peak_mem_mb: float = 0.0
        self._start_time: float = 0.0
        self._cuda_device: torch.device | None = None
        self._cuda_start = None
        self._cuda_end = None

    def _resolved_cuda_device(self) -> torch.device:
        if self.device.index is not None:
            return self.device
        return torch.device("cuda", torch.cuda.current_device())

    def __enter__(self) -> "DeviceProfiler":
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._cuda_device = self._resolved_cuda_device()
            torch.cuda.synchronize(self._cuda_device)
            torch.cuda.reset_peak_memory_stats(self._cuda_device)
            with torch.cuda.device(self._cuda_device):
                self._cuda_start = torch.cuda.Event(enable_timing=True)
                self._cuda_end = torch.cuda.Event(enable_timing=True)
                self._cuda_start.record()
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
            self._start_time = time.perf_counter()
        else:
            self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and self._cuda_start is not None
            and self._cuda_device is not None
        ):
            with torch.cuda.device(self._cuda_device):
                self._cuda_end.record()
            torch.cuda.synchronize(self._cuda_device)
            self.elapsed_s = self._cuda_start.elapsed_time(self._cuda_end) / 1000.0
            self.peak_mem_mb = torch.cuda.max_memory_allocated(self._cuda_device) / (1024.0 * 1024.0)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
            self.elapsed_s = time.perf_counter() - self._start_time
            if hasattr(torch.mps, "current_allocated_memory"):
                self.peak_mem_mb = torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
        else:
            self.elapsed_s = time.perf_counter() - self._start_time
            try:
                import psutil

                self.peak_mem_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
            except Exception:
                self.peak_mem_mb = 0.0


# ---------------------------------------------------------------------------
# Press builder
# ---------------------------------------------------------------------------


# Isolated ablation presets for ReasoningCurDKVPress (all respect preserve_order & CLI overrides)
REASONING_CURDKV_PRESETS: dict[str, dict[str, Any]] = {
    "reasoning_curdkv": {
        "prompt_anchor_tokens": 32,
        "recent_window_size": 64,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "score_smoothing": "log",
        "key_weight": 0.4,
        "value_weight": 0.6,
        "recency_decay": 0.0005,
    },
    "curdkv_zones_only": {
        "prompt_anchor_tokens": 32,
        "recent_window_size": 64,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
    },
    "curdkv_log_only": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "score_smoothing": "log",
        "key_weight": 0.4,
        "value_weight": 0.6,
        "recency_decay": 0.0,
    },
    "curdkv_recency_only": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0005,
    },
    "curdkv_prop_zones": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": 0.05,
        "recent_window_ratio": 0.12,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
    },
    "curdkv_prop_stochastic": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": 0.05,
        "recent_window_ratio": 0.12,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
        "resample_projection": True,
    },
    "curdkv_pp": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "pin_full_prompt": True,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
        "resample_projection": False,
    },
    "curdkv_pp_stochastic": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": None,
        "recent_window_ratio": None,
        "pin_full_prompt": True,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
        "resample_projection": True,
    },
    "reasoning_curdkv_prop": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": 0.05,
        "recent_window_ratio": 0.12,
        "score_smoothing": "log",
        "key_weight": 0.4,
        "value_weight": 0.6,
        "recency_decay": 0.0005,
    },
    "div_curdkv": {
        "prompt_anchor_tokens": 0,
        "recent_window_size": 0,
        "prompt_anchor_ratio": 0.05,
        "recent_window_ratio": 0.12,
        "score_smoothing": "none",
        "key_weight": 1.0,
        "value_weight": 1.0,
        "recency_decay": 0.0,
        "resample_projection": True,
        "redundancy_weight": 0.5,
        "redundancy_space": "value",
        "redundancy_mode": "future_max",
        "use_projected_redundancy": False,
        "sim_threshold": 0.80,
        "center_values": False,
    },
}


def build_press(
    method: str,
    *,
    target_size: int,
    compression_interval: int,
    hidden_states_buffer_size: int = 0,
    projection_dim: int = 20,
    num_sink_tokens: int = 4,
    prompt_anchor_tokens: int | None = None,
    recent_window_size: int | None = None,
    prompt_anchor_ratio: float | None = None,
    recent_window_ratio: float | None = None,
    score_smoothing: str | None = None,
    value_weight: float | None = None,
    key_weight: float | None = None,
    recency_decay: float | None = None,
    redundancy_weight: float | None = None,
    redundancy_space: str | None = None,
    redundancy_mode: str | None = None,
    preserve_order: bool = True,
    seed: int = 42,
):
    """Construct a decoding-phase press (or ``None`` for uncompressed baseline).

    For ``reasoning_curdkv`` and its isolated ablation presets, optional keyword
    arguments override preset defaults only when explicitly provided (not ``None``).
    """
    name = method.lower()
    if name == "baseline":
        return None

    if name == "curdkv":
        base = CurDKVPress(
            projection_dim=projection_dim,
            num_sink_tokens=num_sink_tokens,
            leverage_type="kv_product",
            use_random_projection=True,
            preserve_order=preserve_order,
            resample_projection=False,
            seed=seed,
        )
    elif name == "curdkv_stochastic":
        base = CurDKVPress(
            projection_dim=projection_dim,
            num_sink_tokens=num_sink_tokens,
            leverage_type="kv_product",
            use_random_projection=True,
            preserve_order=preserve_order,
            resample_projection=True,
            seed=seed,
        )
    elif name in REASONING_CURDKV_PRESETS:
        cfg = dict(REASONING_CURDKV_PRESETS[name])
        if prompt_anchor_tokens is not None:
            cfg["prompt_anchor_tokens"] = prompt_anchor_tokens
            if prompt_anchor_ratio is None:
                cfg["prompt_anchor_ratio"] = None
        if recent_window_size is not None:
            cfg["recent_window_size"] = recent_window_size
            if recent_window_ratio is None:
                cfg["recent_window_ratio"] = None
        if prompt_anchor_ratio is not None:
            cfg["prompt_anchor_ratio"] = prompt_anchor_ratio
        if recent_window_ratio is not None:
            cfg["recent_window_ratio"] = recent_window_ratio
        if score_smoothing is not None:
            cfg["score_smoothing"] = score_smoothing
        if value_weight is not None:
            cfg["value_weight"] = value_weight
        if key_weight is not None:
            cfg["key_weight"] = key_weight
        if recency_decay is not None:
            cfg["recency_decay"] = recency_decay

        if name == "div_curdkv":
            if redundancy_weight is not None:
                cfg["redundancy_weight"] = redundancy_weight
            if redundancy_space is not None:
                cfg["redundancy_space"] = redundancy_space
            if redundancy_mode is not None:
                cfg["redundancy_mode"] = redundancy_mode
            base = DivCurDKVPress(
                projection_dim=projection_dim,
                num_sink_tokens=num_sink_tokens,
                prompt_anchor_tokens=cfg["prompt_anchor_tokens"],
                recent_window_size=cfg["recent_window_size"],
                prompt_anchor_ratio=cfg["prompt_anchor_ratio"],
                recent_window_ratio=cfg["recent_window_ratio"],
                score_smoothing=cfg["score_smoothing"],  # type: ignore[arg-type]
                value_weight=cfg["value_weight"],
                key_weight=cfg["key_weight"],
                recency_decay=cfg["recency_decay"],
                preserve_order=preserve_order,
                resample_projection=bool(cfg.get("resample_projection", True)),
                redundancy_weight=cfg["redundancy_weight"],
                redundancy_space=cfg["redundancy_space"],  # type: ignore[arg-type]
                redundancy_mode=cfg["redundancy_mode"],  # type: ignore[arg-type]
                use_projected_redundancy=bool(cfg.get("use_projected_redundancy", False)),
                sim_threshold=float(cfg.get("sim_threshold", 0.80)),
                center_values=bool(cfg.get("center_values", False)),
                seed=seed,
            )
        else:
            base = ReasoningCurDKVPress(
                projection_dim=projection_dim,
                num_sink_tokens=num_sink_tokens,
                prompt_anchor_tokens=cfg["prompt_anchor_tokens"],
                recent_window_size=cfg["recent_window_size"],
                prompt_anchor_ratio=cfg["prompt_anchor_ratio"],
                recent_window_ratio=cfg["recent_window_ratio"],
                pin_full_prompt=bool(cfg.get("pin_full_prompt", False)),
                score_smoothing=cfg["score_smoothing"],  # type: ignore[arg-type]
                value_weight=cfg["value_weight"],
                key_weight=cfg["key_weight"],
                recency_decay=cfg["recency_decay"],
                preserve_order=preserve_order,
                resample_projection=bool(cfg.get("resample_projection", False)),
                seed=seed,
            )
    elif name == "random_pp":
        # Random Attention (arXiv:2609.03430): protect full prompt (set dynamically per problem)
        # and evict generated trace tokens uniformly at random per KV head.
        base = ProtectedRandomPress(
            num_sink_tokens=num_sink_tokens,
            prompt_anchor_tokens=0,
            recent_window_size=0,
            prompt_anchor_ratio=None,
            recent_window_ratio=None,
            pin_full_prompt=True,
            preserve_order=preserve_order,
            seed=seed,
        )
    elif name == "random_prop":
        # Exact proportional zone parity with curdkv_prop_zones (5% prefix + 12% tail)
        # + independent per-KV-head uniform random eviction in the middle.
        p_ratio = 0.05 if prompt_anchor_ratio is None else prompt_anchor_ratio
        r_ratio = 0.12 if recent_window_ratio is None else recent_window_ratio
        p_tok = 0 if prompt_anchor_tokens is None else prompt_anchor_tokens
        r_tok = 0 if recent_window_size is None else recent_window_size
        if prompt_anchor_tokens is not None and prompt_anchor_ratio is None:
            p_ratio = None
        if recent_window_size is not None and recent_window_ratio is None:
            r_ratio = None
        base = ProtectedRandomPress(
            num_sink_tokens=num_sink_tokens,
            prompt_anchor_tokens=p_tok,
            recent_window_size=r_tok,
            prompt_anchor_ratio=p_ratio,
            recent_window_ratio=r_ratio,
            preserve_order=preserve_order,
            seed=seed,
        )
    elif name == "knorm":
        base = KnormPress()
    elif name == "streaming_llm":
        base = StreamingLLMPress(n_sink=num_sink_tokens)
    elif name == "random":
        base = RandomPress(seed=seed)
    else:
        valid = ", ".join(
            [
                "baseline",
                "curdkv",
                "curdkv_stochastic",
                *REASONING_CURDKV_PRESETS.keys(),
                "random_pp",
                "random_prop",
                "knorm",
                "streaming_llm",
                "random",
            ]
        )
        raise ValueError(f"Unknown method={method!r}. Choose from: {valid}.")

    return DecodingPress(
        base_press=base,
        compression_interval=compression_interval,
        target_size=target_size,
        hidden_states_buffer_size=hidden_states_buffer_size,
    )


# ---------------------------------------------------------------------------
# Math500 dataset loading, prompt formatting, and grading
# ---------------------------------------------------------------------------

SMOKE_MATH_PROBLEMS = [
    {
        "unique_id": "smoke/0",
        "problem": "Compute the sum of the first 10 positive integers: $1 + 2 + \\dots + 10$.",
        "answer": "55",
        "level": 1,
        "subject": "Algebra",
    },
    {
        "unique_id": "smoke/1",
        "problem": "Solve for $x$: $3x + 7 = 22$.",
        "answer": "5",
        "level": 1,
        "subject": "Algebra",
    },
    {
        "unique_id": "smoke/2",
        "problem": "What is the area of a right triangle with legs of length $6$ and $8$?",
        "answer": "24",
        "level": 1,
        "subject": "Geometry",
    },
    {
        "unique_id": "smoke/3",
        "problem": "Evaluate $\\frac{3}{4} + \\frac{5}{8}$ as a reduced fraction.",
        "answer": "\\frac{11}{8}",
        "level": 2,
        "subject": "Prealgebra",
    },
]


def load_math500(
    num_samples: int = 20,
    seed: int = 42,
    levels: list[int] | None = None,
    use_smoke_problems: bool = False,
) -> list[dict[str, Any]]:
    """Load Math500 problems from HuggingFace (or built-in smoke problems)."""
    if use_smoke_problems:
        return SMOKE_MATH_PROBLEMS[: min(num_samples, len(SMOKE_MATH_PROBLEMS))]

    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [dict(row) for row in ds]
    if levels:
        level_set = set(levels)
        rows = [r for r in rows if int(r.get("level", 0)) in level_set]

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(rows), generator=rng).tolist()
    selected = [rows[i] for i in perm[: min(num_samples, len(rows))]]
    return selected


def format_math_prompt(tokenizer, problem: str) -> str:
    """Format a Math500 question for long-CoT step-by-step reasoning."""
    system_msg = (
        "You are an expert mathematical reasoner. Solve the problem step by step, "
        "showing all intermediate work clearly, and place your final answer inside \\boxed{}."
    )
    user_msg = f"Problem:\n{problem}\n\nSolve step by step and put the final answer in \\boxed{{}}."

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"{system_msg}\n\n{user_msg}\n\nSolution:\n"


def extract_boxed_answer(text: str) -> tuple[str | None, bool]:
    """Extract the last non-empty ``\\boxed{...}`` expression (supporting nested braces).

    Skips empty ``\\boxed{}`` placeholders (e.g., when a model quotes prompt
    instructions mid-CoT). Returns ``(extracted_answer, has_boxed)``, falling back
    to an explicit final-answer regex with ``has_boxed=False`` when no non-empty
    box is present.
    """
    search_end = len(text)
    while search_end > 0:
        idx = text.rfind("\\boxed{", 0, search_end)
        if idx == -1:
            break
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            content = text[start : pos - 1].strip()
            if content:
                return content, True
        search_end = idx

    # Fallback: check for explicit "final answer is ..." phrase
    match = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$.]+)\$?", text, flags=re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        if candidate:
            return candidate, False
    return None, False


def _normalize_math_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "").strip()
    if s.endswith("."):
        s = s[:-1].strip()

    # Strip degree symbols (e.g., 72^\circ, 72^{\circ}, 72\circ, 72°)
    s = re.sub(r"\^\{\s*\\circ\s*\}|\^\\circ|\\circ|\\degree|°", "", s)

    # Strip trailing/attached unit annotations like 15\mbox{ cm}^2 or 10\text{ meters}
    # while preserving pure-text answers (e.g., \text{Monday} -> Monday).
    unit_stripped = re.sub(
        r"\\(?:mbox|text|mathrm|textbf)\{[^{}]*\}(?:\s*\^\s*(?:\{[^{}]*\}|\d+))?",
        "",
        s,
    ).strip()
    if unit_stripped:
        s = unit_stripped
    else:
        s = re.sub(r"\\(?:mbox|text|mathrm|textbf)\{([^{}]*)\}", r"\1", s).strip()

    # Normalize \frac{a}{b} -> (a)/(b) for sympy fallback
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s


def answers_match(pred: str | None, gold: str) -> bool:
    """Compare predicted and ground-truth Math500 answers (string + SymPy equivalence)."""
    if pred is None or not pred.strip():
        return False

    p_norm = _normalize_math_str(pred)
    g_norm = _normalize_math_str(gold)
    if p_norm == g_norm:
        return True

    # Direct float comparison when both parse cleanly as numbers
    try:
        if math.isclose(float(p_norm), float(g_norm), rel_tol=1e-5, abs_tol=1e-6):
            return True
    except Exception:
        pass

    if HAS_SYMPY:
        try:
            transforms = standard_transformations + (implicit_multiplication_application,)
            p_sym = parse_expr(p_norm, transformations=transforms)
            g_sym = parse_expr(g_norm, transformations=transforms)
            diff = sympy.simplify(p_sym - g_sym)
            if diff == 0:
                return True
        except Exception:
            pass
    return False


# ---------------------------------------------------------------------------
# Failure-mode diagnostics: Repetition Loops & Silent Collapse
# ---------------------------------------------------------------------------


@dataclass
class FailureDiagnostics:
    has_boxed: bool
    extracted_answer: str | None
    is_correct: bool
    repetition_loop: bool
    truncated: bool
    silent_collapse: bool
    outcome: str
    unique_4gram_ratio: float
    max_8gram_repeats: int
    tail_loop_detected: bool


def diagnose_generation(
    generated_text: str,
    generated_token_ids: list[int],
    gold_answer: str,
    hit_max_tokens: bool,
) -> FailureDiagnostics:
    """Classify a CoT trace into 5 mutually exclusive outcomes:

    ``correct``, ``wrong_answer``, ``repetition_loop``, ``truncated``, or ``silent_collapse``.

    Thresholds are calibrated for long math CoT where benign algebra phrases naturally
    repeat 4-8 times, whereas true compression-induced loops exhibit tail periodicity,
    ``max_8gram_repeats >= 12``, or collapsed 4-gram diversity (< 0.45).
    """
    extracted, has_boxed = extract_boxed_answer(generated_text)
    is_correct = answers_match(extracted, gold_answer)

    # N-gram repetition metrics on token IDs
    n_tok = len(generated_token_ids)
    if n_tok >= 4:
        grams4 = [tuple(generated_token_ids[i : i + 4]) for i in range(n_tok - 3)]
        unique_4gram_ratio = len(set(grams4)) / max(1, len(grams4))
    else:
        unique_4gram_ratio = 1.0

    if n_tok >= 8:
        grams8 = [tuple(generated_token_ids[i : i + 8]) for i in range(n_tok - 7)]
        max_8gram_repeats = Counter(grams8).most_common(1)[0][1]
    else:
        max_8gram_repeats = 1

    # Tail periodicity check: detect an exact repeating period p in [4..64] at the end of output
    tail_loop_detected = False
    if n_tok >= 24:
        tail = generated_token_ids[-min(n_tok, 256) :]
        for period in range(4, min(65, len(tail) // 3 + 1)):
            if tail[-period:] == tail[-2 * period : -period] == tail[-3 * period : -2 * period]:
                tail_loop_detected = True
                break

    raw_repetition_loop = bool(
        tail_loop_detected
        or max_8gram_repeats >= 12
        or (n_tok >= 64 and unique_4gram_ratio < 0.45)
    )

    # Assign 5 mutually exclusive outcome buckets so summary rates sum cleanly to 100%:
    #   1. correct
    #   2. repetition_loop (true catastrophic loop)
    #   3. wrong_answer (coherent boxed answer or clean non-truncated final answer, wrong value)
    #   4. truncated (ran out of max_new_tokens while still diverse & coherent)
    #   5. silent_collapse (premature EOS without boxed answer, empty/garbled, or low-diversity stall)
    stripped_len = len(generated_text.strip())
    if is_correct:
        outcome = "correct"
    elif raw_repetition_loop:
        outcome = "repetition_loop"
    elif has_boxed or (extracted is not None and not hit_max_tokens and stripped_len >= 16):
        outcome = "wrong_answer"
    elif hit_max_tokens and stripped_len >= 64 and unique_4gram_ratio >= 0.55:
        outcome = "truncated"
    else:
        outcome = "silent_collapse"

    return FailureDiagnostics(
        has_boxed=has_boxed,
        extracted_answer=extracted,
        is_correct=is_correct,
        repetition_loop=(outcome == "repetition_loop"),
        truncated=(outcome == "truncated"),
        silent_collapse=(outcome == "silent_collapse"),
        outcome=outcome,
        unique_4gram_ratio=round(unique_4gram_ratio, 4),
        max_8gram_repeats=int(max_8gram_repeats),
        tail_loop_detected=tail_loop_detected,
    )


# ---------------------------------------------------------------------------
# Model loading (including fast offline tiny mock mode for smoke verification)
# ---------------------------------------------------------------------------


class _TinyWordTokenizer:
    """Minimal deterministic tokenizer used only with ``--tiny-mock-model``."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [2 + (b % (self.vocab_size - 2)) for b in text.encode("utf-8")[:64]]
        if not ids:
            ids = [2]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        vals = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        return " ".join(f"t{int(t)}" for t in vals if not (skip_special_tokens and t in (0, 1)))


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    load_in_4bit: bool = False,
    multi_gpu: bool = False,
    tiny_mock_model: bool = False,
):
    """Load HF model with ``attn_implementation="sdpa"``, single-GPU default, and guarded CUDA-only 4-bit/multi-GPU."""
    if tiny_mock_model:
        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            attn_implementation="sdpa",
        )
        model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
        return model, _TinyWordTokenizer(vocab_size=256)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
    }

    use_auto_shard = bool(multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1)
    if multi_gpu and not use_auto_shard:
        print(f"[warn] --multi-gpu requested but only running single device={device}; ignoring.", flush=True)

    if load_in_4bit:
        if device.type == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                # Gate device_map="auto" strictly on --multi-gpu; keep 4-bit on single target GPU otherwise
                load_kwargs["device_map"] = "auto" if use_auto_shard else {"": device}
            except Exception as exc:
                print(f"[warn] bitsandbytes 4-bit unavailable ({exc}); falling back to {dtype}.", flush=True)
                load_kwargs["dtype"] = dtype
                if use_auto_shard:
                    load_kwargs["device_map"] = "auto"
        else:
            print(f"[warn] --load-in-4bit is CUDA-only; ignoring on device={device.type}.", flush=True)
            load_kwargs["dtype"] = dtype
    else:
        load_kwargs["dtype"] = dtype
        if use_auto_shard:
            load_kwargs["device_map"] = "auto"

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        # Compatibility fallback for older transformers using `torch_dtype`
        if "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if "device_map" not in load_kwargs:
        model = model.to(device)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Checkpointing, resume, and summary aggregation helpers
# ---------------------------------------------------------------------------


def load_existing_traces(traces_path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Load existing JSONL traces, deduplicating by ``(method, target_size, unique_id)`` keeping latest.

    Uses ``JSONDecoder.raw_decode`` so concatenated objects on a single line (e.g., if
    an externally pasted seed file lacked a trailing newline) are recovered cleanly
    while skipping genuinely corrupted/truncated trailing records.
    """
    deduped: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not traces_path.exists():
        return deduped
    decoder = json.JSONDecoder()
    with traces_path.open("r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line:
                continue
            pos = 0
            length = len(line)
            while pos < length:
                while pos < length and line[pos].isspace():
                    pos += 1
                if pos >= length:
                    break
                try:
                    rec, end = decoder.raw_decode(line, pos)
                except json.JSONDecodeError:
                    print(
                        f"[warn] Ignoring truncated/invalid JSONL segment on line {line_no} in {traces_path}",
                        flush=True,
                    )
                    break
                pos = end
                if isinstance(rec, dict) and {"method", "target_size", "unique_id"} <= rec.keys():
                    key = (str(rec["method"]).lower(), int(rec["target_size"]), str(rec["unique_id"]))
                    deduped[key] = rec
    return deduped


def ensure_trailing_newline(path: Path) -> None:
    """Guarantee a non-empty file ends with ``\\n`` before appending new JSONL lines."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as fp:
        fp.seek(-1, 2)
        if fp.read(1) != b"\n":
            fp.write(b"\n")


def summarize_config_records(
    records: list[dict[str, Any]],
    *,
    run_name: str,
    model_name: str,
    device_str: str,
    dtype_str: str,
    method: str,
    target_size: int,
    compression_interval: int,
) -> dict[str, Any]:
    """Compute mutually exclusive outcome rates and efficiency statistics for one ``(method, target_size)``."""
    n = max(1, len(records))
    return {
        "run_name": run_name,
        "model": model_name,
        "device": device_str,
        "dtype": dtype_str,
        "method": method,
        "target_size": target_size,
        "compression_interval": compression_interval,
        "num_samples": len(records),
        "accuracy": round(sum(r["outcome"] == "correct" for r in records) / n, 4),
        "wrong_answer_rate": round(sum(r["outcome"] == "wrong_answer" for r in records) / n, 4),
        "repetition_loop_rate": round(sum(r["outcome"] == "repetition_loop" for r in records) / n, 4),
        "truncated_rate": round(sum(r["outcome"] == "truncated" for r in records) / n, 4),
        "silent_collapse_rate": round(sum(r["outcome"] == "silent_collapse" for r in records) / n, 4),
        "tail_loop_rate": round(sum(r.get("tail_loop_detected", False) for r in records) / n, 4),
        "boxed_rate": round(sum(r.get("has_boxed", False) for r in records) / n, 4),
        "avg_generated_tokens": round(sum(r["generated_tokens"] for r in records) / n, 1),
        "avg_final_kv_len": round(sum(r["final_kv_len"] for r in records) / n, 1),
        "avg_unique_4gram_ratio": round(sum(r["unique_4gram_ratio"] for r in records) / n, 4),
        "avg_tokens_per_sec": round(sum(r["tokens_per_sec"] for r in records) / n, 2),
        "avg_peak_mem_mb": round(sum(r["peak_mem_mb"] for r in records) / n, 2),
    }


def write_combined_summaries(
    records_by_key: dict[tuple[str, int, str], dict[str, Any]],
    ordered_configs: list[tuple[str, int]],
    *,
    summary_json_path: Path,
    summary_csv_path: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Recompute and save ``_summary.json`` and ``_summary.csv`` from all deduplicated traces."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (method, target_size, _uid), rec in records_by_key.items():
        grouped.setdefault((method, target_size), []).append(rec)

    # Preserve requested sweep order first, then append any extra configs already present in resumed JSONL
    config_order: list[tuple[str, int]] = []
    for cfg in ordered_configs:
        if cfg in grouped and cfg not in config_order:
            config_order.append(cfg)
    for cfg in grouped:
        if cfg not in config_order:
            config_order.append(cfg)

    summary_rows: list[dict[str, Any]] = []
    for method, target_size in config_order:
        recs = grouped[(method, target_size)]
        interval = int(recs[-1].get("compression_interval", metadata["compression_interval"]))
        summary_rows.append(
            summarize_config_records(
                recs,
                run_name=metadata["run_name"],
                model_name=metadata["model"],
                device_str=metadata["device"],
                dtype_str=metadata["dtype"],
                method=method,
                target_size=target_size,
                compression_interval=interval,
            )
        )

    payload = {"metadata": metadata, "results": summary_rows}
    summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if summary_rows:
        with summary_csv_path.open("w", newline="", encoding="utf-8") as csv_fp:
            writer = csv.DictWriter(csv_fp, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return payload


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def extract_final_kv_len(past_key_values) -> int:
    """Safely extract final sequence length from HF DynamicCache across transformers versions."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
        layer0 = past_key_values.layers[0]
        if getattr(layer0, "keys", None) is not None and layer0.keys.ndim >= 3:
            return int(layer0.keys.shape[2])
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    return 0


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    if device.type == "cuda" and torch.cuda.is_available() and device.index is not None:
        torch.cuda.set_device(device)
    dtype = resolve_dtype(device, args.dtype)
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_label = "tiny-mock" if args.tiny_mock_model else args.model
    print(
        f"[info] Device={device} | Dtype={dtype} | Attn=sdpa | MultiGPU={args.multi_gpu} | "
        f"Resume={args.resume} | Model={model_label}",
        flush=True,
    )

    model, tokenizer = load_model_and_tokenizer(
        args.model,
        device=device,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        multi_gpu=args.multi_gpu,
        tiny_mock_model=args.tiny_mock_model,
    )

    levels = [int(x) for x in args.levels.split(",") if x.strip()] if args.levels else None
    problems = load_math500(
        num_samples=args.num_samples,
        seed=args.seed,
        levels=levels,
        use_smoke_problems=(args.smoke_test or args.tiny_mock_model),
    )
    print(f"[info] Loaded {len(problems)} Math500 problems.", flush=True)

    # Build (method, target_size) sweep configs; baseline only runs once with target_size=0
    configs: list[tuple[str, int]] = []
    for method in args.methods:
        if method.lower() == "baseline":
            configs.append(("baseline", 0))
        else:
            for t_size in args.target_sizes:
                configs.append((method.lower(), int(t_size)))

    traces_path = results_dir / f"{args.run_name}_traces.jsonl"
    summary_json_path = results_dir / f"{args.run_name}_summary.json"
    summary_csv_path = results_dir / f"{args.run_name}_summary.csv"

    metadata = {
        "run_name": args.run_name,
        "model": model_label,
        "device": str(device),
        "dtype": str(dtype),
        "attn_implementation": "sdpa",
        "max_new_tokens": args.max_new_tokens,
        "do_sample": bool(args.do_sample and args.temperature > 0.0),
        "temperature": args.temperature if args.do_sample else 0.0,
        "top_p": args.top_p if args.do_sample else 1.0,
        "preserve_order": not args.no_preserve_order,
        "compression_interval": args.compression_interval,
        "num_samples": len(problems),
        "seed": args.seed,
    }

    records_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    if args.resume and traces_path.exists():
        records_by_key = load_existing_traces(traces_path)
        print(
            f"[info] Resuming from {traces_path}: loaded {len(records_by_key)} deduplicated completed traces.",
            flush=True,
        )

    # Resolve model input device (supports single indexed GPU and multi-GPU device_map="auto")
    input_device = next(model.parameters()).device
    open_mode = "a" if args.resume else "w"
    if args.resume:
        ensure_trailing_newline(traces_path)

    with traces_path.open(open_mode, encoding="utf-8") as trace_fp:
        for method, target_size in configs:
            label = f"{method}" if method == "baseline" else f"{method}@T{target_size}"
            print(
                f"\n=== Running {label} (interval={args.compression_interval}, max_new={args.max_new_tokens}) ===",
                flush=True,
            )

            press = build_press(
                method,
                target_size=max(target_size, 1),
                compression_interval=args.compression_interval,
                hidden_states_buffer_size=args.hidden_states_buffer_size,
                projection_dim=args.projection_dim,
                num_sink_tokens=args.num_sink_tokens,
                prompt_anchor_tokens=args.prompt_anchor_tokens,
                recent_window_size=args.recent_window_size,
                prompt_anchor_ratio=args.prompt_anchor_ratio,
                recent_window_ratio=args.recent_window_ratio,
                score_smoothing=args.score_smoothing,
                value_weight=args.value_weight,
                key_weight=args.key_weight,
                recency_decay=args.recency_decay,
                redundancy_weight=args.redundancy_weight,
                redundancy_space=args.redundancy_space,
                redundancy_mode=args.redundancy_mode,
                preserve_order=(not args.no_preserve_order),
                seed=args.seed,
            )

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "use_cache": True,
                "return_dict_in_generate": True,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": None if args.tiny_mock_model else tokenizer.eos_token_id,
            }
            if args.do_sample and args.temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p
            else:
                gen_kwargs["do_sample"] = False
                # Clear model default sampling flags so greedy runs emit no warnings
                if getattr(model, "generation_config", None) is not None:
                    model.generation_config.temperature = None
                    model.generation_config.top_p = None

            cfg_records: list[dict[str, Any]] = []
            for idx, item in enumerate(problems):
                uid = str(item.get("unique_id", f"math500/{idx}"))
                rec_key = (method, target_size, uid)

                if args.resume and rec_key in records_by_key:
                    existing = records_by_key[rec_key]
                    cfg_records.append(existing)
                    print(
                        f"  [{idx + 1}/{len(problems)}] {uid} | [resumed] "
                        f"outcome={existing['outcome']:15s} | gen={existing['generated_tokens']:4d} tok | "
                        f"kv={existing['final_kv_len']:4d}",
                        flush=True,
                    )
                    continue

                prompt = format_math_prompt(tokenizer, item["problem"])
                encoded = tokenizer(prompt, return_tensors="pt")
                input_ids = encoded["input_ids"].to(input_device)
                attention_mask = encoded["attention_mask"].to(input_device)
                prompt_len = int(input_ids.shape[1])

                clear_device_cache(device)
                if gen_kwargs["do_sample"]:
                    torch.manual_seed(args.seed + idx)
                target_press = getattr(press, "base_press", press) if press is not None else None
                is_dynamic_prompt_press = (
                    target_press is not None
                    and getattr(target_press, "pin_full_prompt", False)
                    and hasattr(target_press, "set_prompt_length")
                )
                if is_dynamic_prompt_press:
                    target_press.set_prompt_length(prompt_len)
                ctx = press(model) if press is not None else nullcontext()

                try:
                    with DeviceProfiler(device) as prof:
                        with torch.no_grad(), ctx:
                            outputs = model.generate(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                **gen_kwargs,
                            )
                finally:
                    if is_dynamic_prompt_press:
                        target_press.set_prompt_length(0)

                gen_ids_tensor = outputs.sequences[0, prompt_len:].detach().cpu()
                gen_ids = gen_ids_tensor.tolist()
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                final_kv_len = extract_final_kv_len(outputs.past_key_values)
                hit_max = len(gen_ids) >= args.max_new_tokens

                diag = diagnose_generation(
                    generated_text=gen_text,
                    generated_token_ids=gen_ids,
                    gold_answer=str(item["answer"]),
                    hit_max_tokens=hit_max,
                )

                tok_per_s = len(gen_ids) / max(prof.elapsed_s, 1e-6)
                record = {
                    "run_name": args.run_name,
                    "method": method,
                    "target_size": target_size,
                    "compression_interval": args.compression_interval,
                    "sample_idx": idx,
                    "unique_id": uid,
                    "level": item.get("level", None),
                    "subject": item.get("subject", None),
                    "gold_answer": str(item["answer"]),
                    "prompt_tokens": prompt_len,
                    "generated_tokens": len(gen_ids),
                    "final_kv_len": final_kv_len,
                    "hit_max_tokens": hit_max,
                    "elapsed_s": round(prof.elapsed_s, 4),
                    "tokens_per_sec": round(tok_per_s, 2),
                    "peak_mem_mb": round(prof.peak_mem_mb, 2),
                    **asdict(diag),
                    "generated_text_preview": gen_text[:400],
                }
                cfg_records.append(record)
                records_by_key[rec_key] = record
                trace_fp.write(json.dumps(record) + "\n")
                trace_fp.flush()

                print(
                    f"  [{idx + 1}/{len(problems)}] {uid} | "
                    f"outcome={diag.outcome:15s} | gen={len(gen_ids):4d} tok | "
                    f"kv={final_kv_len:4d} | uniq4={diag.unique_4gram_ratio:.2f} | "
                    f"{tok_per_s:5.1f} tok/s",
                    flush=True,
                )

            summary = summarize_config_records(
                cfg_records,
                run_name=args.run_name,
                model_name=model_label,
                device_str=str(device),
                dtype_str=str(dtype),
                method=method,
                target_size=target_size,
                compression_interval=args.compression_interval,
            )
            print(
                f"  --> Summary {label}: acc={summary['accuracy']*100:.1f}%, "
                f"wrong={summary['wrong_answer_rate']*100:.1f}%, "
                f"loop={summary['repetition_loop_rate']*100:.1f}%, "
                f"trunc={summary['truncated_rate']*100:.1f}%, "
                f"collapse={summary['silent_collapse_rate']*100:.1f}%, "
                f"avg_kv={summary['avg_final_kv_len']:.0f}, "
                f"speed={summary['avg_tokens_per_sec']:.1f} tok/s",
                flush=True,
            )

            # Checkpoint combined summaries after every completed (method, target_size) config
            write_combined_summaries(
                records_by_key,
                configs,
                summary_json_path=summary_json_path,
                summary_csv_path=summary_csv_path,
                metadata=metadata,
            )

    payload = write_combined_summaries(
        records_by_key,
        configs,
        summary_json_path=summary_json_path,
        summary_csv_path=summary_csv_path,
        metadata=metadata,
    )

    print(f"\n[done] Saved traces  -> {traces_path}", flush=True)
    print(f"[done] Saved summary -> {summary_json_path}", flush=True)
    print(f"[done] Saved CSV     -> {summary_csv_path}", flush=True)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CurDKVPress and ReasoningCurDKVPress on Math500 long-CoT decoding."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        help="HuggingFace model ID (default: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["baseline", "curdkv", "reasoning_curdkv", "streaming_llm", "knorm"],
        help="Press methods to benchmark.",
    )
    parser.add_argument(
        "--target-sizes",
        nargs="+",
        type=int,
        default=[256, 512],
        help="KV cache target token budgets for DecodingPress.",
    )
    parser.add_argument("--compression-interval", type=int, default=128, help="Steps between compressions.")
    parser.add_argument(
        "--hidden-states-buffer-size",
        type=int,
        default=0,
        help="Buffered hidden states for DecodingPress (0 for zero-overhead norm/CUR scorers).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max CoT decoding tokens per problem.")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of Math500 problems to evaluate.")
    parser.add_argument("--levels", type=str, default="", help="Optional comma-separated Math500 levels (e.g. '1,2,3').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling & CurDKV projection.")

    # Decoding sampling controls
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable nucleus sampling (recommended for DeepSeek-R1 with --temperature 0.6 --top-p 0.95).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (defaults to 0.6 when --do-sample is set, 0.0 for greedy).",
    )
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling threshold (used with --do-sample).")

    # CurDKV / ReasoningCurDKVPress hyperparameters (None = defer to method preset defaults)
    parser.add_argument("--projection-dim", type=int, default=20, help="CurDKV Gaussian projection rank r.")
    parser.add_argument("--num-sink-tokens", type=int, default=4, help="Initial attention sink tokens.")
    parser.add_argument(
        "--prompt-anchor-tokens",
        type=int,
        default=None,
        help="Override protected prefix tokens for ReasoningCurDKV presets.",
    )
    parser.add_argument(
        "--recent-window-size",
        type=int,
        default=None,
        help="Override protected tail tokens for ReasoningCurDKV presets.",
    )
    parser.add_argument(
        "--prompt-anchor-ratio",
        type=float,
        default=None,
        help="Override budget-proportional prefix ratio in [0.0, 1.0] for ReasoningCurDKV presets.",
    )
    parser.add_argument(
        "--recent-window-ratio",
        type=float,
        default=None,
        help="Override budget-proportional tail ratio in [0.0, 1.0] for ReasoningCurDKV presets.",
    )
    parser.add_argument("--score-smoothing", choices=["log", "sqrt", "none"], default=None)
    parser.add_argument("--value-weight", type=float, default=None)
    parser.add_argument("--key-weight", type=float, default=None)
    parser.add_argument("--recency-decay", type=float, default=None)
    parser.add_argument(
        "--redundancy-weight",
        type=float,
        default=None,
        help="Override projected-space redundancy penalty in [0.0, 1.0) for div_curdkv.",
    )
    parser.add_argument(
        "--redundancy-space",
        choices=["key", "value", "kv"],
        default=None,
        help="Override projected representation for div_curdkv redundancy ('key', 'value', 'kv').",
    )
    parser.add_argument(
        "--redundancy-mode",
        choices=["future_max", "mean"],
        default=None,
        help="Override redundancy aggregation mode for div_curdkv ('future_max' or 'mean').",
    )
    parser.add_argument(
        "--no-preserve-order",
        action="store_true",
        help="Ablation: disable chronological index sorting in CurDKVPress and ReasoningCurDKVPress.",
    )

    # Hardware, checkpointing & output controls
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device: auto, cuda, cuda:0, cuda:1, mps, or cpu.",
    )
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Enable 4-bit bitsandbytes quantization on CUDA only (kept on single GPU unless --multi-gpu is set).",
    )
    parser.add_argument(
        "--multi-gpu",
        action="store_true",
        help="Shard model across multiple CUDA GPUs with device_map='auto' (off by default to avoid PCIe overhead for <=3B models).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results/<run_name>_traces.jsonl, skipping completed (method, target_size, unique_id) pairs.",
    )
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--run-name", type=str, default="math500_probe")
    parser.add_argument("--smoke-test", action="store_true", help="Use 4 built-in mini math problems (offline-safe).")
    parser.add_argument(
        "--tiny-mock-model",
        action="store_true",
        help="Use a tiny random-weight Qwen2 model + smoke problems for fast CI/pipeline verification.",
    )
    args = parser.parse_args(argv)
    if args.temperature is None:
        args.temperature = 0.6 if args.do_sample else 0.0
    return args


if __name__ == "__main__":
    run_benchmark(parse_args())
