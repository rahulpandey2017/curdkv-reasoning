"""CurDKV and Long-CoT Reasoning KV-Cache Compression Presses.

Implements:
1. ``CurDKVPress``: Faithful reproduction of CurDKV (NeurIPS 2025, arXiv:2509.15038 —
   *Value-Guided KV Compression for LLMs via Approximated CUR Decomposition*) as a
   ``kvpress.ScorerPress`` subclass.
2. ``ReasoningCurDKVPress``: Long Chain-of-Thought (CoT) decoding-aware variant that
   remediates silent collapse and repetition loops observed under multi-round
   ``DecodingPress`` eviction via:
     - Chronological KV cache order preservation across compression rounds,
     - Protected prompt-anchor prefix + active recency sliding window,
     - Variance-stabilized log-domain K/V leverage fusion with value emphasis,
     - Gentle exponential recency tie-breaking for fresher reasoning steps.

All operations are pure PyTorch (fp32 score accumulation, no CUDA-only calls, no
``flash-attn`` requirement) and run identically on ``cuda``, ``mps``, and ``cpu``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import compute_n_kept

LeverageType = Literal["kv_product", "key", "value", "kv_avg"]
SmoothingType = Literal["log", "sqrt", "none"]
RedundancySpace = Literal["key", "value", "kv"]
RedundancyMode = Literal["future_max", "mean"]


def resolve_protected_spans(
    seq_len: int,
    *,
    num_sink_tokens: int,
    prompt_anchor_tokens: int,
    recent_window_size: int,
    prompt_anchor_ratio: float | None = None,
    recent_window_ratio: float | None = None,
    budget: int | None = None,
) -> tuple[int, int]:
    """Compute safe ``(n_prefix, n_recent)`` protected spans that never exceed ``budget``.

    Shared by ``ReasoningCurDKVPress`` and ``ProtectedRandomPress`` so ``random_prop``
    and ``curdkv_prop_zones`` have identical span rounding and tight-budget clamping.
    """
    effective_budget = seq_len if budget is None else min(seq_len, max(0, budget))
    if effective_budget == 0:
        return 0, 0

    if prompt_anchor_ratio is not None:
        desired_prefix = max(
            num_sink_tokens,
            int(round(effective_budget * prompt_anchor_ratio)),
        )
    else:
        desired_prefix = max(num_sink_tokens, prompt_anchor_tokens)

    if recent_window_ratio is not None:
        desired_recent = int(round(effective_budget * recent_window_ratio))
    else:
        desired_recent = recent_window_size

    if desired_prefix + desired_recent <= effective_budget:
        return desired_prefix, desired_recent

    # Tight budget: guarantee sinks first, then share remaining capacity
    n_sink = min(num_sink_tokens, effective_budget)
    remaining = effective_budget - n_sink
    if remaining == 0:
        return n_sink, 0

    extra_prefix_want = max(0, desired_prefix - n_sink)
    total_want = extra_prefix_want + desired_recent
    if total_want == 0:
        return n_sink, 0

    n_recent = min(desired_recent, int(round(remaining * (desired_recent / total_want))))
    n_extra_prefix = min(extra_prefix_want, remaining - n_recent)
    return n_sink + n_extra_prefix, n_recent


@dataclass
class CurDKVPress(ScorerPress):
    """Approximated CUR Decomposition KV-cache compression (NeurIPS 2025).

    Faithfully implements CurDKV (arXiv:2509.15038, Algorithm 1):
      1. Sample Gaussian random projection :math:`G \\in \\mathbb{R}^{d \\times r}`
         with :math:`G_{ij} \\sim \\mathcal{N}(0, 1/r)`.
      2. Project cached keys and values: :math:`\\tilde{K} = K G`, :math:`\\tilde{V} = V G`.
      3. Compute approximate row leverage scores:
         :math:`\\ell_j^{(K)} = \\|\\tilde{K}_j\\|_2^2`,
         :math:`\\ell_j^{(V)} = \\|\\tilde{V}_j\\|_2^2`.
      4. Combine scores (default multiplicative :math:`\\ell_j^{(KV)} = \\ell_j^{(K)} \\cdot \\ell_j^{(V)}`),
         normalize into a probability distribution over sequence positions, and protect
         the initial ``num_sink_tokens`` attention sinks.

    Score accumulation is promoted to at least ``float32`` to prevent ``float16``
    overflow and ``bfloat16`` score ties while leaving cached KV tensors in their
    original dtype.

    Parameters
    ----------
    compression_ratio : float, default=0.0
        Fraction of KV pairs to evict. Automatically overridden when wrapped by
        ``kvpress.DecodingPress``.
    projection_dim : int, default=20
        Low-rank Gaussian projection dimension ``r`` (paper default: 20).
    num_sink_tokens : int, default=4
        Number of initial attention-sink tokens always preserved.
    leverage_type : {"kv_product", "key", "value", "kv_avg"}, default="kv_product"
        How key and value leverage scores are combined.
    use_random_projection : bool, default=True
        If True, project K and V with a Gaussian matrix ``G`` of shape ``(d, r)``
        per paper Algorithm 1. Set False to compute full-dimension squared norms.
    use_local_normalization : bool, default=False
        If True, normalize key and value leverage scores within contiguous local
        blocks of size ``local_window_size`` prior to combining.
    local_window_size : int, default=16
        Block size when ``use_local_normalization=True``.
    seed : int | None, default=None
        Optional RNG seed for deterministic Gaussian projection across devices
        (``cuda``, ``mps``, ``cpu``). When set, the projection matrix is cached per
        ``(head_dim, layer_idx, device, dtype)`` to avoid repeated host-to-device syncs.
    preserve_order : bool, default=True
        Sort selected token indices chronologically before gathering keys and values
        so multi-round ``DecodingPress`` preserves prefix/sequence alignment. Set
        ``False`` to ablate against unsorted ``ScorerPress`` top-k gathering.
    resample_projection : bool, default=False
        If True, bypass ``_proj_cache`` and sample a fresh Gaussian projection matrix
        :math:`G_t` on every eviction call using a dedicated per-layer ``torch.Generator``
        (VaSE-inspired stochastic projection ablation; never mutates global RNG state).
    eps : float, default=1e-8
        Numerical stability epsilon for normalization denominators.
    """

    compression_ratio: float = 0.0
    projection_dim: int = 20
    num_sink_tokens: int = 4
    leverage_type: LeverageType = "kv_product"
    use_random_projection: bool = True
    use_local_normalization: bool = False
    local_window_size: int = 16
    seed: int | None = None
    preserve_order: bool = True
    resample_projection: bool = False
    eps: float = 1e-8
    _proj_cache: dict[tuple[int, int | None, torch.device, torch.dtype], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False
    )
    _step_generators: dict[int | None, torch.Generator] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self):
        super().__post_init__()
        if self.projection_dim <= 0:
            raise ValueError(f"projection_dim must be > 0, got {self.projection_dim}")
        if self.num_sink_tokens < 0:
            raise ValueError(f"num_sink_tokens must be >= 0, got {self.num_sink_tokens}")
        if self.local_window_size <= 0:
            raise ValueError(f"local_window_size must be > 0, got {self.local_window_size}")
        if self.leverage_type not in ("kv_product", "key", "value", "kv_avg"):
            raise ValueError(
                f"Unknown leverage_type={self.leverage_type!r}. "
                "Choose from 'kv_product', 'key', 'value', or 'kv_avg'."
            )

    def _get_step_generator(self, layer_idx: int | None) -> torch.Generator:
        """Return a dedicated per-layer CPU generator without touching global PyTorch RNG."""
        gen = self._step_generators.get(layer_idx)
        if gen is None:
            gen = torch.Generator(device="cpu")
            if self.seed is not None:
                seed_offset = 0 if layer_idx is None else int(layer_idx) * 1009
                gen.manual_seed(self.seed + seed_offset)
            else:
                gen.seed()
            self._step_generators[layer_idx] = gen
        return gen

    def _sample_projection_matrix(
        self,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        """Sample (or fetch cached) Gaussian projection matrix G ~ N(0, 1/r) of shape (head_dim, r)."""
        r = self.projection_dim
        scale = 1.0 / math.sqrt(r)
        if self.resample_projection:
            # Always sample a fresh G_t from this press's dedicated per-layer CPU generator
            # and move to target device for cross-backend (CPU/MPS/CUDA) determinism without
            # mutating the global PyTorch RNG state.
            gen = self._get_step_generator(layer_idx)
            return (torch.randn((head_dim, r), generator=gen, dtype=dtype) * scale).to(device=device)

        if self.seed is not None:
            cache_key = (head_dim, layer_idx, device, dtype)
            cached = self._proj_cache.get(cache_key)
            if cached is not None:
                return cached
            # Sample once on CPU with a local generator for cross-device reproducibility
            # (torch.Generator behavior differs across MPS/CUDA backends), then cache on device.
            gen = torch.Generator(device="cpu")
            seed_offset = 0 if layer_idx is None else int(layer_idx) * 1009
            gen.manual_seed(self.seed + seed_offset)
            proj = (torch.randn((head_dim, r), generator=gen, dtype=dtype) * scale).to(device=device)
            self._proj_cache[cache_key] = proj
            return proj
        return torch.randn((head_dim, r), device=device, dtype=dtype) * scale

    def _project_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        layer_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Promote K and V to >= float32 and optionally apply Gaussian projection G."""
        score_dtype = torch.promote_types(keys.dtype, torch.float32)
        k = keys.to(dtype=score_dtype)
        v = values.to(dtype=score_dtype)

        if self.use_random_projection:
            head_dim = k.shape[-1]
            proj = self._sample_projection_matrix(
                head_dim=head_dim,
                device=k.device,
                dtype=score_dtype,
                layer_idx=layer_idx,
            )
            k = torch.matmul(k, proj)
            v = torch.matmul(v, proj)
        return k, v

    def _compute_raw_leverage_scores(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        layer_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token key and value approximate leverage scores in >= float32."""
        k, v = self._project_kv(keys, values, layer_idx=layer_idx)

        k_lev = (k * k).sum(dim=-1)
        v_lev = (v * v).sum(dim=-1)

        if self.use_local_normalization:
            k_lev = self._local_block_normalize(k_lev, self.local_window_size, self.eps)
            v_lev = self._local_block_normalize(v_lev, self.local_window_size, self.eps)

        return k_lev, v_lev

    @staticmethod
    def _local_block_normalize(scores: torch.Tensor, window_size: int, eps: float) -> torch.Tensor:
        """Normalize leverage scores within contiguous local windows of length ``window_size``."""
        bsz, num_heads, seq_len = scores.shape
        pad_len = (window_size - (seq_len % window_size)) % window_size
        if pad_len > 0:
            padded = F.pad(scores, (0, pad_len), value=0.0)
        else:
            padded = scores
        blocks = padded.view(bsz, num_heads, -1, window_size)
        denom = blocks.sum(dim=-1, keepdim=True).clamp_min(eps)
        normed = (blocks / denom).view(bsz, num_heads, -1)
        return normed[:, :, :seq_len]

    def _combine_leverage_scores(self, k_lev: torch.Tensor, v_lev: torch.Tensor) -> torch.Tensor:
        """Combine key and value leverage scores according to ``leverage_type``."""
        if self.leverage_type == "kv_product":
            return k_lev * v_lev
        if self.leverage_type == "key":
            return k_lev
        if self.leverage_type == "value":
            return v_lev
        if self.leverage_type == "kv_avg":
            return 0.5 * (k_lev + v_lev)
        raise ValueError(f"Unsupported leverage_type: {self.leverage_type}")

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """Compute normalized CurDKV importance scores of shape ``(bsz, num_kv_heads, seq_len)``."""
        seq_len = keys.shape[2]
        layer_idx = getattr(module, "layer_idx", None)

        k_lev, v_lev = self._compute_raw_leverage_scores(keys, values, layer_idx=layer_idx)
        scores = self._combine_leverage_scores(k_lev, v_lev)

        # Normalize to a probability distribution over sequence positions
        denom = scores.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        scores = scores / denom

        # Guarantee initial attention sinks outrank all normalized scores (<= 1.0)
        n_sink = min(self.num_sink_tokens, seq_len)
        if n_sink > 0:
            scores = scores.clone()
            scores[:, :, :n_sink] = 2.0

        return scores

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress KV cache, optionally preserving chronological sequence order."""
        if self.compression_ratio == 0:
            return keys, values

        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        k_len = keys.shape[2]
        n_kept = compute_n_kept(k_len, self.compression_ratio)
        if n_kept >= k_len:
            return keys, values

        indices = scores.topk(n_kept, dim=-1).indices
        if self.preserve_order:
            indices, _ = torch.sort(indices, dim=-1)

        head_dim = keys.shape[-1]
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        keys = keys.gather(2, gather_idx).contiguous()
        values = values.gather(2, gather_idx).contiguous()
        return keys, values


@dataclass
class ReasoningCurDKVPress(CurDKVPress):
    """Long-CoT Reasoning-aware variant of CurDKV for Decoding-Phase Compression.

    Vanilla ``CurDKVPress`` under multi-round ``DecodingPress`` suffers from two
    characteristic failure modes on long math reasoning chains:

    1. **Repetition loops**: Position-agnostic leverage eviction can drop freshly
       generated tokens from the active reasoning step, severing local syntax and
       intermediate variable bindings. Additionally, standard ``ScorerPress.compress``
       gathers unsorted ``topk`` indices, scrambling cache chronology on subsequent
       compression rounds.
    2. **Silent collapse**: Preserving only 4 attention sinks allows eviction of the
       problem statement tokens, while multiplicative 4th-power norm products
       (:math:`\\|K\\|_2^2 \\cdot \\|V\\|_2^2`) amplify extreme outlier spikes and starve
       mid-chain derivations.

    ``ReasoningCurDKVPress`` addresses both failure modes with four lightweight,
    pure-PyTorch upgrades:
      - **Chronological order preservation** (``preserve_order=True``): Sorts retained
        ``topk`` indices before gathering so prefix anchors and the active recency tail
        remain structurally aligned across every decoding compression round.
      - **Dual protected zones**: Reserves ``prompt_anchor_tokens`` at the prefix
        (sinks + problem statement) and ``recent_window_size`` at the tail (active CoT
        step), with graceful budget clamping when the cache budget is tight.
      - **Variance-stabilized value-guided fusion**: Mean-normalizes key and value
        leverage scores independently and fuses them in damped ``log`` (or ``sqrt``)
        space with configurable ``value_weight`` / ``key_weight``.
      - **Gentle exponential recency decay**: Applies a smooth recency multiplier
        :math:`\\exp(-\\lambda (L - 1 - j))` on evictable middle tokens to prefer fresher
        intermediate derivations over stale dead-end branches.

    Parameters
    ----------
    prompt_anchor_tokens : int, default=32
        Number of prefix tokens (including ``num_sink_tokens``) protected to retain
        both attention sinks and core problem specification. Ignored when
        ``prompt_anchor_ratio`` is set.
    recent_window_size : int, default=64
        Number of most recent tokens at the tail of the cache protected to preserve
        active chain-of-thought coherence and prevent repetition loops. Ignored when
        ``recent_window_ratio`` is set.
    prompt_anchor_ratio : float | None, default=None
        Optional budget-proportional fraction in ``[0.0, 1.0]`` for prefix protection.
        When set, overrides ``prompt_anchor_tokens`` as
        ``max(num_sink_tokens, round(effective_budget * prompt_anchor_ratio))``.
    recent_window_ratio : float | None, default=None
        Optional budget-proportional fraction in ``[0.0, 1.0]`` for tail protection.
        When set, overrides ``recent_window_size`` as
        ``round(effective_budget * recent_window_ratio)``.
    score_smoothing : {"log", "sqrt", "none"}, default="log"
        Nonlinearity applied to mean-normalized leverage scores to tame outlier spikes.
    value_weight : float, default=0.6
        Weight on value leverage score in fused scoring.
    key_weight : float, default=0.4
        Weight on key leverage score in fused scoring.
    recency_decay : float, default=0.0005
        Exponential decay rate applied across middle tokens by distance from the tail.
        Set to ``0.0`` to disable recency bias.
    """

    prompt_anchor_tokens: int = 32
    recent_window_size: int = 64
    prompt_anchor_ratio: float | None = None
    recent_window_ratio: float | None = None
    pin_full_prompt: bool = False
    score_smoothing: SmoothingType = "log"
    value_weight: float = 0.6
    key_weight: float = 0.4
    recency_decay: float = 0.0005
    _warned_clamp: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if self.prompt_anchor_tokens < 0:
            raise ValueError(f"prompt_anchor_tokens must be >= 0, got {self.prompt_anchor_tokens}")
        if self.recent_window_size < 0:
            raise ValueError(f"recent_window_size must be >= 0, got {self.recent_window_size}")
        if self.prompt_anchor_ratio is not None and not (0.0 <= self.prompt_anchor_ratio <= 1.0):
            raise ValueError(f"prompt_anchor_ratio must be in [0.0, 1.0], got {self.prompt_anchor_ratio}")
        if self.recent_window_ratio is not None and not (0.0 <= self.recent_window_ratio <= 1.0):
            raise ValueError(f"recent_window_ratio must be in [0.0, 1.0], got {self.recent_window_ratio}")
        if self.score_smoothing not in ("log", "sqrt", "none"):
            raise ValueError(
                f"Unknown score_smoothing={self.score_smoothing!r}. "
                "Choose from 'log', 'sqrt', or 'none'."
            )
        if self.value_weight < 0 or self.key_weight < 0:
            raise ValueError("value_weight and key_weight must be non-negative.")
        if self.value_weight == 0 and self.key_weight == 0:
            raise ValueError("At least one of value_weight or key_weight must be > 0.")
        if self.recency_decay < 0:
            raise ValueError(f"recency_decay must be >= 0, got {self.recency_decay}")

    def set_prompt_length(self, prompt_len: int) -> None:
        """Set dynamic prompt length (for ``curdkv_pp`` / ``curdkv_pp_stochastic``) and reset clamp warning."""
        self.prompt_anchor_tokens = max(0, int(prompt_len))
        self._warned_clamp = False

    def _resolve_protected_spans(self, seq_len: int, budget: int | None = None) -> tuple[int, int]:
        """Compute safe ``(n_prefix, n_recent)`` protected spans that never exceed ``budget``."""
        effective_budget = seq_len if budget is None else min(seq_len, max(0, budget))
        if (
            self.pin_full_prompt
            and self.prompt_anchor_ratio is None
            and self.prompt_anchor_tokens > 0
            and effective_budget > 0
            and self.prompt_anchor_tokens >= effective_budget
        ):
            if not self._warned_clamp:
                print(
                    f"[warn] {self.__class__.__name__} prompt_len={self.prompt_anchor_tokens} >= "
                    f"budget={effective_budget}; clamping protected prefix to {effective_budget}.",
                    flush=True,
                )
                self._warned_clamp = True
        return resolve_protected_spans(
            seq_len,
            num_sink_tokens=self.num_sink_tokens,
            prompt_anchor_tokens=self.prompt_anchor_tokens,
            recent_window_size=self.recent_window_size,
            prompt_anchor_ratio=self.prompt_anchor_ratio,
            recent_window_ratio=self.recent_window_ratio,
            budget=budget,
        )

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """Compute variance-stabilized, anchor- and recency-protected importance scores."""
        seq_len = keys.shape[2]
        layer_idx = getattr(module, "layer_idx", None)

        k_lev, v_lev = self._compute_raw_leverage_scores(keys, values, layer_idx=layer_idx)

        # Independently scale-normalize K and V leverage scores using the geometric mean
        # exp(mean(log(x + eps))): outlier-resistant like the median, but O(L) sort-free
        # so it avoids slow sort/sync stalls on Apple Silicon MPS.
        k_scale = torch.exp(torch.log(k_lev.clamp_min(self.eps)).mean(dim=-1, keepdim=True)).clamp_min(self.eps)
        v_scale = torch.exp(torch.log(v_lev.clamp_min(self.eps)).mean(dim=-1, keepdim=True)).clamp_min(self.eps)
        k_norm = k_lev / k_scale
        v_norm = v_lev / v_scale

        if self.score_smoothing == "log":
            k_term = torch.log1p(k_norm.clamp_min(0.0))
            v_term = torch.log1p(v_norm.clamp_min(0.0))
            scores = self.key_weight * k_term + self.value_weight * v_term
        elif self.score_smoothing == "sqrt":
            k_term = torch.sqrt(k_norm.clamp_min(0.0) + self.eps)
            v_term = torch.sqrt(v_norm.clamp_min(0.0) + self.eps)
            scores = self.key_weight * k_term + self.value_weight * v_term
        else:
            scores = (k_norm.clamp_min(self.eps) ** self.key_weight) * (
                v_norm.clamp_min(self.eps) ** self.value_weight
            )

        # Gentle exponential recency tie-breaker across the sequence
        if self.recency_decay > 0.0 and seq_len > 1:
            distances = torch.arange(seq_len - 1, -1, -1, device=scores.device, dtype=scores.dtype)
            recency_mult = torch.exp(-self.recency_decay * distances)
            scores = scores * recency_mult.view(1, 1, seq_len)

        # Normalize middle scores into [0, 1]
        denom = scores.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        scores = (scores / denom).clone()

        # Protect prefix (sinks + prompt anchor) and tail (active reasoning window)
        budget = compute_n_kept(seq_len, self.compression_ratio) if self.compression_ratio > 0 else seq_len
        n_prefix, n_recent = self._resolve_protected_spans(seq_len, budget=budget)

        # Assign strictly ordered priority tiers above normalized scores (<= 1.0):
        #   - sinks: 3.0 (highest priority)
        #   - prompt anchor & active recent window: 2.0
        if n_prefix > 0:
            scores[:, :, :n_prefix] = 2.0
        n_sink = min(self.num_sink_tokens, n_prefix)
        if n_sink > 0:
            scores[:, :, :n_sink] = 3.0
        if n_recent > 0:
            scores[:, :, seq_len - n_recent :] = 2.0

        return scores


@dataclass
class ProtectedRandomPress(ScorerPress):
    """Protected-Zone Per-Head Uniform Random KV-Cache Compression.

    Implements two critical null-hypothesis controls inspired by *Random Attention*
    (arXiv:2609.03430):
      - ``random_pp``: Protects the exact full prompt ``0..prompt_len-1`` (set per
        problem via ``set_prompt_length(prompt_len)``) and evicts generated trace
        tokens uniformly at random independently per KV head.
      - ``random_prop``: Protects the exact same budget-proportional zones
        (``prompt_anchor_ratio=0.05``, ``recent_window_ratio=0.12``) as
        ``curdkv_prop_zones`` and evicts middle tokens uniformly at random per KV head.

    Uses a dedicated per-layer CPU ``torch.Generator`` moved ``.to(device)`` so
    decoding-time eviction never mutates the global PyTorch RNG state driving
    stochastic token sampling, and preserves chronological order (``preserve_order=True``).
    """

    compression_ratio: float = 0.0
    num_sink_tokens: int = 4
    prompt_anchor_tokens: int = 0
    recent_window_size: int = 0
    prompt_anchor_ratio: float | None = None
    recent_window_ratio: float | None = None
    pin_full_prompt: bool = False
    preserve_order: bool = True
    seed: int | None = None
    _step_generators: dict[int | None, torch.Generator] = field(
        default_factory=dict, init=False, repr=False
    )
    _warned_clamp: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if self.num_sink_tokens < 0:
            raise ValueError(f"num_sink_tokens must be >= 0, got {self.num_sink_tokens}")
        if self.prompt_anchor_tokens < 0:
            raise ValueError(f"prompt_anchor_tokens must be >= 0, got {self.prompt_anchor_tokens}")
        if self.recent_window_size < 0:
            raise ValueError(f"recent_window_size must be >= 0, got {self.recent_window_size}")
        if self.prompt_anchor_ratio is not None and not (0.0 <= self.prompt_anchor_ratio <= 1.0):
            raise ValueError(f"prompt_anchor_ratio must be in [0.0, 1.0], got {self.prompt_anchor_ratio}")
        if self.recent_window_ratio is not None and not (0.0 <= self.recent_window_ratio <= 1.0):
            raise ValueError(f"recent_window_ratio must be in [0.0, 1.0], got {self.recent_window_ratio}")

    def set_prompt_length(self, prompt_len: int) -> None:
        """Set dynamic prompt length (for ``random_pp``) and reset clamp warning state."""
        self.prompt_anchor_tokens = max(0, int(prompt_len))
        self._warned_clamp = False

    def _get_step_generator(self, layer_idx: int | None) -> torch.Generator:
        gen = self._step_generators.get(layer_idx)
        if gen is None:
            gen = torch.Generator(device="cpu")
            if self.seed is not None:
                seed_offset = 0 if layer_idx is None else int(layer_idx) * 1009
                gen.manual_seed(self.seed + seed_offset)
            else:
                gen.seed()
            self._step_generators[layer_idx] = gen
        return gen

    def _resolve_protected_spans(self, seq_len: int, budget: int | None = None) -> tuple[int, int]:
        effective_budget = seq_len if budget is None else min(seq_len, max(0, budget))
        if (
            self.prompt_anchor_ratio is None
            and self.prompt_anchor_tokens > 0
            and effective_budget > 0
            and self.prompt_anchor_tokens >= effective_budget
        ):
            if not self._warned_clamp:
                print(
                    f"[warn] ProtectedRandomPress prompt_len={self.prompt_anchor_tokens} >= "
                    f"budget={effective_budget}; clamping protected prefix to {effective_budget}.",
                    flush=True,
                )
                self._warned_clamp = True
        return resolve_protected_spans(
            seq_len,
            num_sink_tokens=self.num_sink_tokens,
            prompt_anchor_tokens=self.prompt_anchor_tokens,
            recent_window_size=self.recent_window_size,
            prompt_anchor_ratio=self.prompt_anchor_ratio,
            recent_window_ratio=self.recent_window_ratio,
            budget=budget,
        )

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """Generate independent per-KV-head uniform random scores with protected spans."""
        bsz, num_kv_heads, seq_len, _ = keys.shape
        layer_idx = getattr(module, "layer_idx", None)
        gen = self._get_step_generator(layer_idx)

        scores = torch.rand(
            (bsz, num_kv_heads, seq_len),
            generator=gen,
            dtype=torch.float32,
        ).to(device=keys.device)

        budget = compute_n_kept(seq_len, self.compression_ratio) if self.compression_ratio > 0 else seq_len
        n_prefix, n_recent = self._resolve_protected_spans(seq_len, budget=budget)

        if n_prefix > 0:
            scores[:, :, :n_prefix] = 2.0
        n_sink = min(self.num_sink_tokens, n_prefix)
        if n_sink > 0:
            scores[:, :, :n_sink] = 3.0
        if n_recent > 0:
            scores[:, :, seq_len - n_recent :] = 2.0

        return scores

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress KV cache while preserving chronological sequence order."""
        if self.compression_ratio == 0:
            return keys, values

        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        k_len = keys.shape[2]
        n_kept = compute_n_kept(k_len, self.compression_ratio)
        if n_kept >= k_len:
            return keys, values

        indices = scores.topk(n_kept, dim=-1).indices
        if self.preserve_order:
            indices, _ = torch.sort(indices, dim=-1)

        head_dim = keys.shape[-1]
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        keys = keys.gather(2, gather_idx).contiguous()
        values = values.gather(2, gather_idx).contiguous()
        return keys, values


@dataclass
class DivCurDKVPress(ReasoningCurDKVPress):
    """Redundancy-Aware CurDKV (DivCurDKV) for Long-CoT Reasoning.

    Unifies three mechanisms while remaining 100% attention-weight-free (SDPA-native):
      1. **Budget-proportional protected zones** (``prompt_anchor_ratio=0.05``,
         ``recent_window_ratio=0.12``) with pure value-guided CurDKV scoring
         (``score_smoothing="none"``, ``key_weight=1.0``, ``value_weight=1.0``,
         ``recency_decay=0.0``).
      2. **Stochastic projection resampling** (``resample_projection=True``,
         VaSE-inspired) to break deterministic eviction attractors.
      3. **Thresholded unrotated-V redundancy penalty** (default ``redundancy_space="value"``,
         ``use_projected_redundancy=False``, ``sim_threshold=0.80``):
         computes cosine similarity in full unrotated value space (avoiding both
         post-RoPE key phase oscillation across distant positions and Johnson-Lindenstrauss
         max-cosine noise in :math:`\\mathbb{R}^{20}`). Only similarities above
         ``sim_threshold`` are rescaled into ``[0, 1]`` and damped via
         :math:`s_j^{\\text{div}} = s_j \\cdot (1 - \\lambda_{\\text{red}} \\rho_j)`.

    With ``redundancy_mode="future_max"`` (default), :math:`\\rho_j` compares each
    token only against **newer** tokens (:math:`m > j`), preserving the freshest
    representative while penalizing stale earlier near-duplicates. Optional
    ``center_values=True`` subtracts the per-head sequence mean before cosine
    similarity to mitigate Transformer value anisotropy when raw cosines are
    globally elevated above ``sim_threshold``.

    Parameters
    ----------
    redundancy_weight : float, default=0.5
        Strength :math:`\\lambda_{\\text{red}} \\in [0.0, 1.0)` of the redundancy penalty.
    redundancy_space : {"value", "key", "kv"}, default="value"
        Representation used for similarity. Defaults to unrotated ``"value"`` because
        Hugging Face ``DynamicCache`` stores post-RoPE keys.
    redundancy_mode : {"future_max", "mean"}, default="future_max"
        ``"future_max"`` penalizes tokens duplicated by a later token (keeping the
        newest copy); ``"mean"`` applies symmetric mean thresholded similarity.
    use_projected_redundancy : bool, default=False
        If False (default), compute cosine similarity in full head dimension ``d``
        (microseconds at buffer size ~384, zero JL noise). Set True to ablate in
        projected ``r``-dim space.
    sim_threshold : float, default=0.80
        Cosine similarity cutoff in ``[0.0, 1.0)`` below which tokens receive zero
        redundancy penalty.
    center_values : bool, default=False
        If True, subtract the per-head sequence mean before normalizing features for
        cosine similarity (counteracts Transformer value anisotropy).
    """

    prompt_anchor_tokens: int = 0
    recent_window_size: int = 0
    prompt_anchor_ratio: float | None = 0.05
    recent_window_ratio: float | None = 0.12
    score_smoothing: SmoothingType = "none"
    value_weight: float = 1.0
    key_weight: float = 1.0
    recency_decay: float = 0.0
    resample_projection: bool = True
    redundancy_weight: float = 0.5
    redundancy_space: RedundancySpace = "value"
    redundancy_mode: RedundancyMode = "future_max"
    use_projected_redundancy: bool = False
    sim_threshold: float = 0.80
    center_values: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not (0.0 <= self.redundancy_weight < 1.0):
            raise ValueError(f"redundancy_weight must be in [0.0, 1.0), got {self.redundancy_weight}")
        if self.redundancy_space not in ("key", "value", "kv"):
            raise ValueError(
                f"Unknown redundancy_space={self.redundancy_space!r}. Choose from 'value', 'key', or 'kv'."
            )
        if self.redundancy_mode not in ("future_max", "mean"):
            raise ValueError(
                f"Unknown redundancy_mode={self.redundancy_mode!r}. Choose from 'future_max' or 'mean'."
            )
        if not (0.0 <= self.sim_threshold < 1.0):
            raise ValueError(f"sim_threshold must be in [0.0, 1.0), got {self.sim_threshold}")

    def _compute_redundancy(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token thresholded redundancy rho in [0, 1]."""
        bsz, n_heads, seq_len, _ = k_proj.shape
        score_dtype = k_proj.dtype
        if seq_len <= 1 or self.redundancy_weight == 0.0:
            return torch.zeros((bsz, n_heads, seq_len), device=k_proj.device, dtype=score_dtype)

        if self.use_projected_redundancy:
            k_src, v_src = k_proj, v_proj
        else:
            k_src = keys.to(dtype=score_dtype)
            v_src = values.to(dtype=score_dtype)

        if self.redundancy_space == "value":
            feats = v_src
        elif self.redundancy_space == "key":
            feats = k_src
        else:
            feats = torch.cat([k_src, v_src], dim=-1)

        if self.center_values:
            feats = feats - feats.mean(dim=2, keepdim=True)

        norms = torch.linalg.vector_norm(feats, dim=-1, keepdim=True).clamp_min(self.eps)
        unit = feats / norms
        sim = torch.matmul(unit, unit.transpose(-1, -2)).clamp(-1.0, 1.0)

        # Threshold & rescale similarities above sim_threshold into [0, 1] so only genuine
        # near-duplicates incur a penalty.
        denom_scale = max(1.0 - self.sim_threshold, self.eps)
        sim_excess = ((sim - self.sim_threshold) / denom_scale).clamp(0.0, 1.0)

        if self.redundancy_mode == "future_max":
            future_sim = torch.triu(sim_excess, diagonal=1)
            rho = future_sim.max(dim=-1).values
            rho[:, :, -1] = 0.0
            return rho

        eye = torch.eye(seq_len, device=sim_excess.device, dtype=score_dtype).view(1, 1, seq_len, seq_len)
        sim_no_diag = sim_excess * (1.0 - eye)
        return sim_no_diag.sum(dim=-1) / max(1, seq_len - 1)

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """Compute redundancy-penalized, zone-protected CurDKV importance scores."""
        seq_len = keys.shape[2]
        layer_idx = getattr(module, "layer_idx", None)

        k_proj, v_proj = self._project_kv(keys, values, layer_idx=layer_idx)
        k_lev = (k_proj * k_proj).sum(dim=-1)
        v_lev = (v_proj * v_proj).sum(dim=-1)

        if self.use_local_normalization:
            k_lev = self._local_block_normalize(k_lev, self.local_window_size, self.eps)
            v_lev = self._local_block_normalize(v_lev, self.local_window_size, self.eps)

        k_scale = torch.exp(torch.log(k_lev.clamp_min(self.eps)).mean(dim=-1, keepdim=True)).clamp_min(self.eps)
        v_scale = torch.exp(torch.log(v_lev.clamp_min(self.eps)).mean(dim=-1, keepdim=True)).clamp_min(self.eps)
        k_norm = k_lev / k_scale
        v_norm = v_lev / v_scale

        if self.score_smoothing == "log":
            scores = self.key_weight * torch.log1p(k_norm.clamp_min(0.0)) + self.value_weight * torch.log1p(
                v_norm.clamp_min(0.0)
            )
        elif self.score_smoothing == "sqrt":
            scores = self.key_weight * torch.sqrt(k_norm.clamp_min(0.0) + self.eps) + self.value_weight * torch.sqrt(
                v_norm.clamp_min(0.0) + self.eps
            )
        else:
            scores = (k_norm.clamp_min(self.eps) ** self.key_weight) * (
                v_norm.clamp_min(self.eps) ** self.value_weight
            )

        if self.recency_decay > 0.0 and seq_len > 1:
            distances = torch.arange(seq_len - 1, -1, -1, device=scores.device, dtype=scores.dtype)
            scores = scores * torch.exp(-self.recency_decay * distances).view(1, 1, seq_len)

        if self.redundancy_weight > 0.0 and seq_len > 1:
            rho = self._compute_redundancy(keys, values, k_proj, v_proj)
            scores = scores * (1.0 - self.redundancy_weight * rho).clamp_min(self.eps)

        denom = scores.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        scores = (scores / denom).clone()

        budget = compute_n_kept(seq_len, self.compression_ratio) if self.compression_ratio > 0 else seq_len
        n_prefix, n_recent = self._resolve_protected_spans(seq_len, budget=budget)

        if n_prefix > 0:
            scores[:, :, :n_prefix] = 2.0
        n_sink = min(self.num_sink_tokens, n_prefix)
        if n_sink > 0:
            scores[:, :, :n_sink] = 3.0
        if n_recent > 0:
            scores[:, :, seq_len - n_recent :] = 2.0

        return scores
