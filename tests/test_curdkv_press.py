"""Unit and DecodingPress integration tests for CurDKVPress and ReasoningCurDKVPress."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from kvpress import DecodingPress
from kvpress.utils import compute_n_kept
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.curdkv_press import CurDKVPress, DivCurDKVPress, ProtectedRandomPress, ReasoningCurDKVPress


def _make_dummy_module(head_dim: int = 64, layer_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        head_dim=head_dim,
        layer_idx=layer_idx,
        config=SimpleNamespace(num_attention_heads=8, num_key_value_heads=2),
    )


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


# ---------------------------------------------------------------------------
# CurDKVPress unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("leverage_type", ["kv_product", "key", "value", "kv_avg"])
@pytest.mark.parametrize("use_random_projection", [True, False])
@pytest.mark.parametrize("use_local_normalization", [False, True])
def test_curdkv_score_shapes_and_finiteness(
    leverage_type: str,
    use_random_projection: bool,
    use_local_normalization: bool,
):
    torch.manual_seed(0)
    bsz, n_kv_heads, seq_len, head_dim = 2, 4, 65, 64
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    hidden = torch.randn(bsz, seq_len, 128)
    module = _make_dummy_module(head_dim=head_dim)

    press = CurDKVPress(
        compression_ratio=0.5,
        projection_dim=20,
        num_sink_tokens=4,
        leverage_type=leverage_type,
        use_random_projection=use_random_projection,
        use_local_normalization=use_local_normalization,
        seed=42,
    )
    scores = press.score(module, hidden, keys, values, attentions=None, kwargs={})

    assert scores.shape == (bsz, n_kv_heads, seq_len)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all()
    # Sinks must strictly outrank all non-sink normalized scores (<= 1.0)
    assert (scores[:, :, :4] > 1.0).all()
    assert (scores[:, :, 4:] <= 1.0 + 1e-6).all()


def test_curdkv_sink_preservation_under_tiny_sink_norms():
    torch.manual_seed(1)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 40, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim) * 10.0
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim) * 10.0
    # Make sink tokens nearly zero so only explicit sink protection can save them
    keys[:, :, :4, :] = 1e-5
    values[:, :, :4, :] = 1e-5
    # Encode unique marker in dim 0 of sinks to verify retention
    for idx in range(4):
        keys[:, :, idx, 0] = -1000.0 - idx

    module = _make_dummy_module(head_dim=head_dim)
    press = CurDKVPress(compression_ratio=0.75, num_sink_tokens=4, seed=7)
    comp_k, comp_v = press.compress(module, torch.empty(1, 1, 1), keys, values, None, {})

    expected_len = compute_n_kept(seq_len, 0.75)
    assert comp_k.shape == (bsz, n_kv_heads, expected_len, head_dim)
    assert comp_v.shape == (bsz, n_kv_heads, expected_len, head_dim)

    # All 4 sink markers must survive compression
    kept_markers = comp_k[0, 0, :, 0].tolist()
    for idx in range(4):
        assert (-1000.0 - idx) in kept_markers


def test_curdkv_fp16_numerical_stability_and_dtype_preservation():
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 32, 64
    # Extreme magnitudes that would overflow fp16 squared-norm products (300^2 = 90000 > 65504)
    keys = torch.full((bsz, n_kv_heads, seq_len, head_dim), 300.0, dtype=torch.float16)
    values = torch.full((bsz, n_kv_heads, seq_len, head_dim), 300.0, dtype=torch.float16)
    # Also test all-zero tokens (division-by-zero hazard)
    keys[:, :, 5:10, :] = 0.0
    values[:, :, 5:10, :] = 0.0

    module = _make_dummy_module(head_dim=head_dim)
    press = CurDKVPress(compression_ratio=0.5, seed=123)
    scores = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert scores.dtype == torch.float32
    assert torch.isfinite(scores).all()

    comp_k, comp_v = press.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    # Cached KV tensors stay in original fp16 dtype
    assert comp_k.dtype == torch.float16
    assert comp_v.dtype == torch.float16


def test_curdkv_zero_compression_and_short_sequence_edges():
    module = _make_dummy_module(head_dim=16)
    keys = torch.randn(1, 2, 3, 16)
    values = torch.randn(1, 2, 3, 16)

    # Zero compression ratio is a no-op
    noop = CurDKVPress(compression_ratio=0.0, num_sink_tokens=4)
    out_k, out_v = noop.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.equal(out_k, keys)
    assert torch.equal(out_v, values)

    # Sequence shorter than num_sink_tokens must not crash
    short = CurDKVPress(compression_ratio=0.5, num_sink_tokens=8, seed=0)
    scores = short.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert scores.shape == (1, 2, 3)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("device", _available_devices())
def test_curdkv_seed_reproducibility_across_devices(device: str):
    torch.manual_seed(99)
    keys_cpu = torch.randn(1, 2, 48, 32)
    values_cpu = torch.randn(1, 2, 48, 32)
    module = _make_dummy_module(head_dim=32, layer_idx=3)

    press = CurDKVPress(compression_ratio=0.5, projection_dim=20, seed=2025)
    ref = press.score(module, torch.empty(1, 1, 1), keys_cpu, values_cpu, None, {})
    cur = press.score(
        module,
        torch.empty(1, 1, 1, device=device),
        keys_cpu.to(device),
        values_cpu.to(device),
        None,
        {},
    ).cpu()
    assert torch.allclose(ref, cur, atol=1e-5, rtol=1e-4)


def test_curdkv_preserve_order_default_and_ablation_toggle():
    torch.manual_seed(17)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 64, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    # Stamp chronological index into dim 0 (tiny scale so it doesn't distort norms)
    pos_ids = torch.arange(seq_len, dtype=torch.float32)
    values[:, :, :, 0] = pos_ids * 1e-6

    module = _make_dummy_module(head_dim=head_dim, layer_idx=2)

    # Default CurDKVPress preserves chronological order and caches seeded projection matrix
    ordered = CurDKVPress(compression_ratio=0.5, num_sink_tokens=4, seed=42)
    assert ordered.preserve_order is True
    _, comp_v_ord = ordered.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    kept_ord = torch.round(comp_v_ord[0, 0, :, 0] * 1e6).to(torch.long).tolist()
    assert kept_ord == sorted(kept_ord)
    assert kept_ord[:4] == [0, 1, 2, 3]
    assert len(ordered._proj_cache) == 1

    # Second call reuses the cached projection tensor (exact same object)
    cached_proj_before = next(iter(ordered._proj_cache.values()))
    ordered.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert next(iter(ordered._proj_cache.values())) is cached_proj_before

    # Ablation toggle preserve_order=False returns the exact same token set in score-sorted order
    unordered = CurDKVPress(compression_ratio=0.5, num_sink_tokens=4, preserve_order=False, seed=42)
    _, comp_v_unord = unordered.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    kept_unord = torch.round(comp_v_unord[0, 0, :, 0] * 1e6).to(torch.long).tolist()
    assert sorted(kept_unord) == kept_ord
    assert kept_unord != sorted(kept_unord)


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        CurDKVPress(projection_dim=0)
    with pytest.raises(ValueError):
        CurDKVPress(num_sink_tokens=-1)
    with pytest.raises(ValueError):
        CurDKVPress(leverage_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReasoningCurDKVPress(score_smoothing="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReasoningCurDKVPress(value_weight=0.0, key_weight=0.0)


# ---------------------------------------------------------------------------
# ReasoningCurDKVPress unit tests
# ---------------------------------------------------------------------------


def test_reasoning_curdkv_protects_anchor_and_recent_window_in_order():
    torch.manual_seed(42)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 128, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim) * 5.0
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim) * 5.0

    # Zero out norms in prefix anchor (0..15) and tail recent window (104..127)
    keys[:, :, :16, :] = 1e-4
    values[:, :, :16, :] = 1e-4
    keys[:, :, -24:, :] = 1e-4
    values[:, :, -24:, :] = 1e-4

    # Stamp true chronological position index into value[..., 0] (tiny perturbation)
    # Use a separate tensor to track chronological positions cleanly:
    pos_ids = torch.arange(seq_len, dtype=torch.float32)
    values[:, :, :, 0] = pos_ids * 1e-6

    module = _make_dummy_module(head_dim=head_dim)
    press = ReasoningCurDKVPress(
        compression_ratio=0.5,  # keep 64 tokens
        num_sink_tokens=4,
        prompt_anchor_tokens=16,
        recent_window_size=24,
        preserve_order=True,
        seed=11,
    )
    comp_k, comp_v = press.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert comp_k.shape == (bsz, n_kv_heads, 64, head_dim)

    kept_positions = torch.round(comp_v[0, 0, :, 0] * 1e6).to(torch.long).tolist()
    # Strictly chronological order preserved!
    assert kept_positions == sorted(kept_positions)
    # Entire prompt anchor 0..15 preserved at the front
    assert kept_positions[:16] == list(range(16))
    # Entire recent window 104..127 preserved at the tail
    assert kept_positions[-24:] == list(range(seq_len - 24, seq_len))


def test_reasoning_curdkv_tight_budget_clamping_keeps_sinks():
    torch.manual_seed(5)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 100, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    keys[:, :, :4, :] = 0.0
    values[:, :, :4, :] = 0.0

    module = _make_dummy_module(head_dim=head_dim)
    # Budget = 20 tokens, which is smaller than prompt_anchor (32) + recent_window (64)
    press = ReasoningCurDKVPress(
        compression_ratio=0.8,
        num_sink_tokens=4,
        prompt_anchor_tokens=32,
        recent_window_size=64,
        seed=3,
    )
    comp_k, comp_v = press.compress(module, torch.empty(1, 1, 1), keys, values, None, {})
    expected_len = compute_n_kept(seq_len, 0.8)
    assert comp_k.shape == (bsz, n_kv_heads, expected_len, head_dim)
    assert torch.isfinite(comp_k).all()
    # First 4 tokens must still be the zero-norm sinks
    assert torch.allclose(comp_k[:, :, :4, :], torch.zeros_like(comp_k[:, :, :4, :]))


@pytest.mark.parametrize("smoothing", ["log", "sqrt", "none"])
def test_reasoning_curdkv_smoothing_and_recency_bias(smoothing: str):
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 60, 32
    # Identical tokens across the middle so recency_decay must break ties monotonically
    base_k = torch.ones(bsz, n_kv_heads, seq_len, head_dim)
    base_v = torch.ones(bsz, n_kv_heads, seq_len, head_dim)
    module = _make_dummy_module(head_dim=head_dim)

    press = ReasoningCurDKVPress(
        compression_ratio=0.5,
        num_sink_tokens=4,
        prompt_anchor_tokens=8,
        recent_window_size=8,
        score_smoothing=smoothing,
        recency_decay=0.01,
        seed=0,
    )
    scores = press.score(module, torch.empty(1, 1, 1), base_k, base_v, None, {})
    mid = scores[0, 0, 8:-8]
    # Monotonically increasing toward the more recent tokens
    assert (mid[1:] > mid[:-1]).all()


def test_reasoning_curdkv_dampens_outlier_spike_vs_vanilla():
    torch.manual_seed(13)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 64, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    # Inject a single extreme outlier spike at position 20
    keys[:, :, 20, :] *= 25.0
    values[:, :, 20, :] *= 25.0

    module = _make_dummy_module(head_dim=head_dim)
    vanilla = CurDKVPress(num_sink_tokens=4, use_random_projection=False)
    reasoning = ReasoningCurDKVPress(
        num_sink_tokens=4,
        prompt_anchor_tokens=4,
        recent_window_size=0,
        score_smoothing="log",
        recency_decay=0.0,
        use_random_projection=False,
    )

    s_van = vanilla.score(module, torch.empty(1, 1, 1), keys, values, None, {})[0, 0, 4:]
    s_rea = reasoning.score(module, torch.empty(1, 1, 1), keys, values, None, {})[0, 0, 4:]

    # Outlier share of total probability mass should be dramatically lower under log smoothing
    assert s_rea.max().item() < s_van.max().item() * 0.25


# ---------------------------------------------------------------------------
# End-to-end DecodingPress integration tests with SDPA attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("press_cls", [CurDKVPress, ReasoningCurDKVPress, ProtectedRandomPress, DivCurDKVPress])
def test_decoding_press_end_to_end_generation_sdpa(device: str, press_cls):
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(config).to(device).eval()

    if press_cls is CurDKVPress:
        base_press = CurDKVPress(projection_dim=16, num_sink_tokens=4, seed=42)
    elif press_cls is ReasoningCurDKVPress:
        base_press = ReasoningCurDKVPress(
            projection_dim=16,
            num_sink_tokens=4,
            prompt_anchor_tokens=6,
            recent_window_size=6,
            seed=42,
        )
    elif press_cls is ProtectedRandomPress:
        base_press = ProtectedRandomPress(
            num_sink_tokens=4,
            prompt_anchor_tokens=10,
            preserve_order=True,
            seed=42,
        )
    else:
        base_press = DivCurDKVPress(
            projection_dim=16,
            num_sink_tokens=4,
            prompt_anchor_ratio=0.1,
            recent_window_ratio=0.2,
            redundancy_weight=0.5,
            seed=42,
        )

    target_size = 16
    compression_interval = 8
    decoding_press = DecodingPress(
        base_press=base_press,
        target_size=target_size,
        compression_interval=compression_interval,
        hidden_states_buffer_size=0,
    )

    input_ids = torch.randint(1, 250, (1, 10), device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad(), decoding_press(model):
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            pad_token_id=0,
            eos_token_id=None,
        )

    seq = outputs.sequences
    assert seq.shape == (1, 10 + 32)
    past_kv = outputs.past_key_values
    assert past_kv is not None
    # After 42 total tokens with target_size=16 and interval=8, cache must stay bounded
    # well below full uncompressed length (42) and <= target_size + compression_interval
    cached_len = past_kv.layers[0].keys.shape[2]
    assert cached_len <= target_size + compression_interval
    assert cached_len < 42
    assert torch.isfinite(past_kv.layers[0].keys).all()
    assert torch.isfinite(past_kv.layers[0].values).all()


# ---------------------------------------------------------------------------
# Experiment grading & failure-mode diagnostic tests
# ---------------------------------------------------------------------------


def test_math_answer_extraction_and_equivalence():
    from experiments.reasoning_probe import answers_match, extract_boxed_answer

    ans, has_box = extract_boxed_answer("Step 1... Therefore the value is \\boxed{\\frac{11}{8}}.")
    assert has_box is True
    assert ans == "\\frac{11}{8}"
    assert answers_match(ans, "\\dfrac{11}{8}")
    assert answers_match("1.375", "\\frac{11}{8}")
    assert not answers_match("12/8", "\\frac{11}{8}")

    fallback, has_box2 = extract_boxed_answer("Thus, the final answer is 42.")
    assert has_box2 is False
    assert fallback == "42"
    assert answers_match(fallback, "42")

    # Degree symbols and \mbox/\text unit stripping
    assert answers_match("72^\\circ", "72")
    assert answers_match("72^{\\circ}", "72")
    assert answers_match("72°", "72")
    assert answers_match("15", "15\\mbox{ cm}^2")
    assert answers_match("15\\text{ cm}^2", "15\\mbox{ cm}^2")
    # Pure text answers remain intact (not stripped to empty)
    assert answers_match("\\text{Monday}", "Monday")
    assert not answers_match("\\text{Tuesday}", "Monday")

    # Skipping empty \boxed{} placeholders
    ans_skip, has_box_skip = extract_boxed_answer(
        "We get \\boxed{72^\\circ}. Wait, remember to format inside \\boxed{}."
    )
    assert has_box_skip is True
    assert ans_skip == "72^\\circ"
    assert answers_match(ans_skip, "72")

    # Only empty \boxed{} -> has_boxed=False (does not return empty string)
    ans_empty, has_box_empty = extract_boxed_answer("Remember to put the result in \\boxed{}.")
    assert has_box_empty is False
    assert ans_empty is None


def test_failure_mode_diagnostics_classification():
    from experiments.reasoning_probe import diagnose_generation, parse_args

    # 1. Correct CoT (even with benign math phrase repeated 6 times -> must NOT be flagged as loop)
    benign_repeat = list(range(100, 130)) + [10, 11, 12, 13, 14, 15, 16, 17] * 1 + list(range(130, 160))
    for k in range(5):
        benign_repeat += [10, 11, 12, 13, 14, 15, 16, 17] + list(range(200 + 10 * k, 210 + 10 * k))
    ok = diagnose_generation(
        "Let us solve 3x + 7 = 22 -> 3x = 15 -> x = \\boxed{5}.",
        benign_repeat,
        gold_answer="5",
        hit_max_tokens=False,
    )
    assert ok.outcome == "correct"
    assert ok.max_8gram_repeats == 6
    assert not ok.repetition_loop and not ok.truncated and not ok.silent_collapse

    # 2. Repetition loop (period-6 repeating cycle at tail)
    loop_tokens = list(range(10, 30)) + [42, 43, 44, 45, 46, 47] * 12
    loop = diagnose_generation(
        "wait let me recheck " * 20,
        loop_tokens,
        gold_answer="5",
        hit_max_tokens=True,
    )
    assert loop.outcome == "repetition_loop"
    assert loop.repetition_loop is True
    assert loop.tail_loop_detected is True
    assert not loop.truncated and not loop.silent_collapse

    # 3. Truncated (diverse coherent CoT that hit max_new_tokens mid-thought)
    trunc = diagnose_generation(
        "We start by rewriting the expression carefully and examining intermediate algebraic factors across cases.",
        list(range(200, 320)),
        gold_answer="5",
        hit_max_tokens=True,
    )
    assert trunc.outcome == "truncated"
    assert trunc.truncated is True
    assert not trunc.silent_collapse and not trunc.repetition_loop

    # 4. Silent collapse (premature EOS without boxed answer)
    collapse = diagnose_generation(
        "We start by rewriting the expression...",
        list(range(200, 225)),
        gold_answer="5",
        hit_max_tokens=False,
    )
    assert collapse.outcome == "silent_collapse"
    assert collapse.silent_collapse is True
    assert not trunc.has_boxed

    # 5. Coherent wrong answer (has boxed answer, no loop, wrong value)
    wrong = diagnose_generation(
        "Computing carefully we obtain \\boxed{7}.",
        list(range(500, 560)),
        gold_answer="5",
        hit_max_tokens=False,
    )
    assert wrong.outcome == "wrong_answer"

    # Sampling CLI defaults
    greedy_args = parse_args([])
    assert greedy_args.do_sample is False
    assert greedy_args.temperature == 0.0
    assert greedy_args.top_p == 0.95
    assert greedy_args.max_new_tokens == 2048

    sampled_args = parse_args(["--do-sample", "--no-preserve-order", "--resume", "--multi-gpu", "--device", "cuda:1"])
    assert sampled_args.do_sample is True
    assert sampled_args.temperature == 0.6
    assert sampled_args.top_p == 0.95
    assert sampled_args.no_preserve_order is True
    assert sampled_args.resume is True
    assert sampled_args.multi_gpu is True
    assert sampled_args.device == "cuda:1"


def test_reasoning_curdkv_proportional_ratios_and_validation():
    # Invalid ratios must fail validation
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError):
            ReasoningCurDKVPress(prompt_anchor_ratio=bad)
        with pytest.raises(ValueError):
            ReasoningCurDKVPress(recent_window_ratio=bad)

    press = ReasoningCurDKVPress(
        num_sink_tokens=4,
        prompt_anchor_ratio=0.05,
        recent_window_ratio=0.12,
    )

    # Budget 256 -> prefix = max(4, round(12.8)=13) = 13, recent = round(30.72)=31
    assert press._resolve_protected_spans(seq_len=1024, budget=256) == (13, 31)
    # Budget 512 -> prefix = max(4, round(25.6)=26) = 26, recent = round(61.44)=61
    assert press._resolve_protected_spans(seq_len=1024, budget=512) == (26, 61)
    # Very small budget where ratio * budget < num_sink_tokens -> still preserves num_sink_tokens=4
    n_pre, n_rec = press._resolve_protected_spans(seq_len=1024, budget=20)
    assert n_pre == 4 and n_rec == 2

    # Tight-budget clamping when combined ratios exceed 1.0
    tight = ReasoningCurDKVPress(
        num_sink_tokens=4,
        prompt_anchor_ratio=0.7,
        recent_window_ratio=0.7,
    )
    n_pre_t, n_rec_t = tight._resolve_protected_spans(seq_len=100, budget=20)
    assert n_pre_t >= 4
    assert n_pre_t + n_rec_t <= 20


def test_ablation_presets_behavior_and_cli_overrides():
    from experiments.reasoning_probe import build_press

    torch.manual_seed(21)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 160, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim) + 0.5
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim) + 0.5
    module = _make_dummy_module(head_dim=head_dim, layer_idx=1)

    # 1. curdkv_zones_only: must match vanilla CurDKVPress relative ranking on evictable middle tokens
    vanilla = build_press("curdkv", target_size=128, compression_interval=64, seed=42).base_press
    zones = build_press("curdkv_zones_only", target_size=128, compression_interval=64, seed=42).base_press
    assert isinstance(zones, ReasoningCurDKVPress)
    assert zones.prompt_anchor_tokens == 32
    assert zones.recent_window_size == 64
    assert zones.score_smoothing == "none"
    assert zones.key_weight == 1.0 and zones.value_weight == 1.0
    assert zones.recency_decay == 0.0
    assert zones.preserve_order is True

    s_van = vanilla.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    s_zon = zones.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    mid_van_order = torch.argsort(s_van[0, 0, 32:-64])
    mid_zon_order = torch.argsort(s_zon[0, 0, 32:-64])
    assert torch.equal(mid_van_order, mid_zon_order)

    # 2. curdkv_log_only: protects only num_sink_tokens=4, no recency decay
    log_only = build_press("curdkv_log_only", target_size=128, compression_interval=64, seed=42).base_press
    assert log_only.prompt_anchor_tokens == 0
    assert log_only.recent_window_size == 0
    assert log_only.num_sink_tokens == 4
    assert log_only.score_smoothing == "log"
    assert log_only.recency_decay == 0.0
    assert log_only._resolve_protected_spans(seq_len=160, budget=128) == (4, 0)

    # 3. curdkv_recency_only: decay without extra anchor/recent zones
    rec_only = build_press("curdkv_recency_only", target_size=128, compression_interval=64, seed=42).base_press
    assert rec_only.prompt_anchor_tokens == 0
    assert rec_only.recent_window_size == 0
    assert rec_only.score_smoothing == "none"
    assert rec_only.recency_decay == 0.0005
    assert rec_only._resolve_protected_spans(seq_len=160, budget=128) == (4, 0)
    # Identical tokens must strictly increase in score after sink region due to decay
    ones = torch.ones(1, 2, 40, 32)
    s_rec = rec_only.score(module, torch.empty(1, 1, 1), ones, ones, None, {})
    assert (s_rec[0, 0, 5:] > s_rec[0, 0, 4:-1]).all()

    # 4. Proportional presets + CLI override precedence
    prop = build_press("curdkv_prop_zones", target_size=256, compression_interval=64, seed=42).base_press
    assert prop.prompt_anchor_ratio == 0.05
    assert prop.recent_window_ratio == 0.12
    assert prop.score_smoothing == "none"
    assert prop.recency_decay == 0.0

    prop_full = build_press(
        "reasoning_curdkv_prop",
        target_size=256,
        compression_interval=64,
        recency_decay=0.0,
        preserve_order=False,
        seed=42,
    ).base_press
    assert prop_full.prompt_anchor_ratio == 0.05
    assert prop_full.recent_window_ratio == 0.12
    assert prop_full.score_smoothing == "log"
    assert prop_full.recency_decay == 0.0
    assert prop_full.preserve_order is False


def test_jsonl_checkpointing_and_resume_deduplication(tmp_path):
    import csv
    import json

    from experiments.plot_results import _style_for
    from experiments.reasoning_probe import load_existing_traces, parse_args, resolve_device, run_benchmark

    # Verify indexed CUDA string parsing & fallback plot style for ablation methods
    assert resolve_device("cuda:1") == torch.device("cuda:1")
    assert _style_for("curdkv_zones_only")["color"] != _style_for("curdkv_log_only")["color"]
    assert "color" in _style_for("custom_future_ablation")

    run_name = "resume_test"
    traces_path = tmp_path / f"{run_name}_traces.jsonl"

    # Seed partial traces for smoke/0 (with a duplicate entry where the LATEST row is correct)
    # and smoke/1 for baseline, leaving smoke/2 & smoke/3 + all curdkv_zones_only@T24 missing.
    base_rec = {
        "run_name": run_name,
        "method": "baseline",
        "target_size": 0,
        "compression_interval": 8,
        "sample_idx": 0,
        "unique_id": "smoke/0",
        "level": 1,
        "subject": "Algebra",
        "gold_answer": "55",
        "prompt_tokens": 20,
        "generated_tokens": 16,
        "final_kv_len": 36,
        "hit_max_tokens": False,
        "elapsed_s": 0.1,
        "tokens_per_sec": 160.0,
        "peak_mem_mb": 10.0,
        "has_boxed": False,
        "extracted_answer": None,
        "is_correct": False,
        "repetition_loop": False,
        "truncated": False,
        "silent_collapse": True,
        "outcome": "silent_collapse",
        "unique_4gram_ratio": 0.9,
        "max_8gram_repeats": 1,
        "tail_loop_detected": False,
        "generated_text_preview": "stale row",
    }
    newer_smoke0 = {
        **base_rec,
        "has_boxed": True,
        "extracted_answer": "55",
        "is_correct": True,
        "silent_collapse": False,
        "outcome": "correct",
        "generated_text_preview": "latest row \\boxed{55}",
    }
    smoke1 = {
        **base_rec,
        "sample_idx": 1,
        "unique_id": "smoke/1",
        "gold_answer": "5",
        "has_boxed": True,
        "extracted_answer": "5",
        "is_correct": True,
        "silent_collapse": False,
        "outcome": "correct",
        "generated_text_preview": "existing smoke1 \\boxed{5}",
    }
    traces_path.write_text(
        "\n".join([json.dumps(base_rec), json.dumps(newer_smoke0), json.dumps(smoke1)]) + "\n",
        encoding="utf-8",
    )

    loaded = load_existing_traces(traces_path)
    assert len(loaded) == 2
    assert loaded[("baseline", 0, "smoke/0")]["outcome"] == "correct"
    assert loaded[("baseline", 0, "smoke/0")]["generated_text_preview"] == "latest row \\boxed{55}"

    args = parse_args(
        [
            "--tiny-mock-model",
            "--device",
            "cpu",
            "--methods",
            "baseline",
            "curdkv_zones_only",
            "--target-sizes",
            "24",
            "--compression-interval",
            "8",
            "--max-new-tokens",
            "16",
            "--num-samples",
            "4",
            "--output-dir",
            str(tmp_path),
            "--run-name",
            run_name,
            "--resume",
        ]
    )
    payload = run_benchmark(args)

    # Original file had 3 lines (2 unique baseline samples); resume should append ONLY the
    # 2 missing baseline samples + 4 curdkv_zones_only@T24 samples = 6 new lines (9 total).
    raw_lines = [l for l in traces_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_lines) == 3 + 2 + 4

    final_dedup = load_existing_traces(traces_path)
    assert len(final_dedup) == 8
    # Confirm resumed latest smoke/0 was preserved and not overwritten
    assert final_dedup[("baseline", 0, "smoke/0")]["outcome"] == "correct"
    assert final_dedup[("baseline", 0, "smoke/1")]["outcome"] == "correct"

    # Confirm _summary.json and _summary.csv reflect combined deduplicated results (4 samples each)
    summary_json = json.loads((tmp_path / f"{run_name}_summary.json").read_text(encoding="utf-8"))
    assert len(summary_json["results"]) == 2
    base_summary = next(r for r in summary_json["results"] if r["method"] == "baseline")
    zones_summary = next(r for r in summary_json["results"] if r["method"] == "curdkv_zones_only")
    assert base_summary["num_samples"] == 4
    assert base_summary["accuracy"] == 0.5  # 2 resumed correct + 2 random tiny-mock
    assert zones_summary["num_samples"] == 4
    assert payload["results"] == summary_json["results"]

    with (tmp_path / f"{run_name}_summary.csv").open("r", encoding="utf-8") as fp:
        csv_rows = list(csv.DictReader(fp))
    assert len(csv_rows) == 2
    assert {r["method"] for r in csv_rows} == {"baseline", "curdkv_zones_only"}


def test_curdkv_stochastic_projection_resampling_and_rng_isolation():
    from experiments.plot_results import METHOD_STYLES
    from experiments.reasoning_probe import build_press

    torch.manual_seed(123)
    keys = torch.randn(1, 2, 64, 32)
    values = torch.randn(1, 2, 64, 32)
    module = _make_dummy_module(head_dim=32, layer_idx=4)

    # 1. resample_projection=True produces distinct G_t across consecutive calls
    #    and never mutates the global PyTorch RNG state.
    stoch_a = CurDKVPress(compression_ratio=0.5, projection_dim=20, seed=42, resample_projection=True)
    global_rng_before = torch.random.get_rng_state().clone()

    g0_a = stoch_a._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    g1_a = stoch_a._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    g2_a = stoch_a._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    assert not torch.equal(g0_a, g1_a)
    assert not torch.equal(g1_a, g2_a)
    assert len(stoch_a._proj_cache) == 0

    s0_a = stoch_a.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    s1_a = stoch_a.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert not torch.allclose(s0_a, s1_a)
    assert torch.equal(global_rng_before, torch.random.get_rng_state())

    # 2. Two fresh instances with the same seed produce identical G_t and score sequences
    stoch_b = CurDKVPress(compression_ratio=0.5, projection_dim=20, seed=42, resample_projection=True)
    g0_b = stoch_b._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    g1_b = stoch_b._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    g2_b = stoch_b._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    assert torch.equal(g0_a, g0_b)
    assert torch.equal(g1_a, g1_b)
    assert torch.equal(g2_a, g2_b)

    s0_b = stoch_b.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    s1_b = stoch_b.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.equal(s0_a, s0_b)
    assert torch.equal(s1_a, s1_b)

    # 3. Unseeded resample_projection=True also does not mutate global RNG state
    stoch_unseeded = CurDKVPress(compression_ratio=0.5, projection_dim=20, seed=None, resample_projection=True)
    rng_before_unseeded = torch.random.get_rng_state().clone()
    _ = stoch_unseeded.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.equal(rng_before_unseeded, torch.random.get_rng_state())

    # 4. resample_projection=False preserves exact deterministic _proj_cache reuse
    det = CurDKVPress(compression_ratio=0.5, projection_dim=20, seed=42, resample_projection=False)
    gd0 = det._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    gd1 = det._sample_projection_matrix(32, torch.device("cpu"), torch.float32, layer_idx=4)
    assert gd0 is gd1
    assert len(det._proj_cache) == 1

    # 5. Preset registration & plot style label
    preset = build_press(
        "curdkv_stochastic",
        target_size=256,
        compression_interval=128,
        projection_dim=20,
        num_sink_tokens=4,
        preserve_order=True,
        seed=42,
    ).base_press
    assert type(preset) is CurDKVPress
    assert preset.resample_projection is True
    assert preset.preserve_order is True
    assert preset.projection_dim == 20
    assert preset.num_sink_tokens == 4
    assert METHOD_STYLES["curdkv_stochastic"]["label"] == "CurDKV (resampled G_t)"


@pytest.mark.parametrize("space", ["key", "value", "kv"])
@pytest.mark.parametrize("mode", ["future_max", "mean"])
def test_div_curdkv_penalizes_stale_duplicates_and_preserves_newest(space: str, mode: str):
    torch.manual_seed(7)
    bsz, n_kv_heads, seq_len, head_dim = 1, 2, 80, 32
    keys = torch.randn(bsz, n_kv_heads, seq_len, head_dim)
    values = torch.randn(bsz, n_kv_heads, seq_len, head_dim)

    # Plant an exact duplicate of token 50 at earlier position 20 (both inside middle region)
    keys[:, :, 20, :] = keys[:, :, 50, :]
    values[:, :, 20, :] = values[:, :, 50, :]

    module = _make_dummy_module(head_dim=head_dim, layer_idx=0)
    press = DivCurDKVPress(
        compression_ratio=0.5,
        projection_dim=20,
        num_sink_tokens=4,
        prompt_anchor_ratio=0.05,
        recent_window_ratio=0.12,
        redundancy_weight=0.6,
        redundancy_space=space,
        redundancy_mode=mode,
        resample_projection=False,
        seed=42,
    )
    scores = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert scores.shape == (bsz, n_kv_heads, seq_len)
    assert torch.isfinite(scores).all()

    if mode == "future_max":
        # Position 20 duplicates future position 50 -> strictly penalized below position 50
        assert (scores[:, :, 20] < scores[:, :, 50] * 0.7).all()


def test_div_curdkv_zero_redundancy_matches_prop_stochastic_and_validation():
    from experiments.plot_results import METHOD_STYLES
    from experiments.reasoning_probe import build_press, parse_args

    # Hyperparameter validation
    with pytest.raises(ValueError):
        DivCurDKVPress(redundancy_weight=-0.1)
    with pytest.raises(ValueError):
        DivCurDKVPress(redundancy_weight=1.0)
    with pytest.raises(ValueError):
        DivCurDKVPress(redundancy_space="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DivCurDKVPress(redundancy_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DivCurDKVPress(sim_threshold=-0.01)
    with pytest.raises(ValueError):
        DivCurDKVPress(sim_threshold=1.0)

    torch.manual_seed(3)
    keys = torch.randn(1, 2, 100, 32)
    values = torch.randn(1, 2, 100, 32)
    module = _make_dummy_module(head_dim=32, layer_idx=2)

    prop_stoch = build_press("curdkv_prop_stochastic", target_size=64, compression_interval=32, seed=42).base_press
    div_default = build_press("div_curdkv", target_size=64, compression_interval=32, seed=42).base_press
    div_zero = build_press(
        "div_curdkv",
        target_size=64,
        compression_interval=32,
        redundancy_weight=0.0,
        seed=42,
    ).base_press

    assert isinstance(prop_stoch, ReasoningCurDKVPress)
    assert prop_stoch.resample_projection is True
    assert prop_stoch.preserve_order is True
    assert prop_stoch.prompt_anchor_ratio == 0.05
    assert prop_stoch.recent_window_ratio == 0.12
    assert prop_stoch.score_smoothing == "none"
    assert prop_stoch.key_weight == 1.0 and prop_stoch.value_weight == 1.0
    assert prop_stoch.recency_decay == 0.0

    # Verify DivCurDKVPress fixed defaults: unrotated full-dim V space + sim_threshold=0.80
    assert isinstance(div_default, DivCurDKVPress)
    assert div_default.redundancy_space == "value"
    assert div_default.use_projected_redundancy is False
    assert div_default.sim_threshold == 0.80
    assert div_default.center_values is False
    assert div_default.resample_projection is True

    # Orthogonal/low-similarity pairs (< 0.80) receive ZERO penalty in full unrotated V space
    orth_v = torch.eye(32).repeat(1, 2, 1, 1)  # 32 mutually orthogonal unit vectors
    orth_k = torch.randn(1, 2, 32, 32)
    rho_orth = div_default._compute_redundancy(orth_k, orth_v, orth_k[..., :20], orth_v[..., :20])
    assert torch.allclose(rho_orth, torch.zeros_like(rho_orth))

    # Optional center_values=True runs cleanly and produces finite scores
    div_centered = DivCurDKVPress(center_values=True, seed=42)
    s_cent = div_centered.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.isfinite(s_cent).all()

    s_prop = prop_stoch.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    s_div0 = div_zero.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.allclose(s_prop, s_div0, atol=1e-6)

    # Distinct plot styles registered for random_pp, random_prop, and curdkv_prop_stochastic
    for key in ("random_pp", "random_prop", "curdkv_prop_stochastic"):
        assert key in METHOD_STYLES
    assert len({METHOD_STYLES[k]["color"] for k in ("random_pp", "random_prop", "curdkv_prop_stochastic")}) == 3

    # CLI override parsing for div_curdkv
    args = parse_args(["--redundancy-weight", "0.7", "--redundancy-space", "kv", "--redundancy-mode", "mean"])
    assert args.redundancy_weight == 0.7
    assert args.redundancy_space == "kv"
    assert args.redundancy_mode == "mean"


def test_random_pp_multi_round_prompt_protection_rng_isolation_and_clamping(capsys):
    from experiments.reasoning_probe import build_press

    bsz, n_kv_heads, head_dim = 1, 4, 32
    prompt_len = 18
    module = _make_dummy_module(head_dim=head_dim, layer_idx=3)

    dec = build_press("random_pp", target_size=32, compression_interval=16, seed=42)
    press = dec.base_press
    assert isinstance(press, ProtectedRandomPress)
    assert press.preserve_order is True
    press.set_prompt_length(prompt_len)

    # Build initial cache: prompt (0..17) + 22 generated tokens (18..39), stamped with unique pos IDs
    total_len = 40
    keys = torch.ones(bsz, n_kv_heads, total_len, head_dim)
    values = torch.zeros(bsz, n_kv_heads, total_len, head_dim)
    values[:, :, :, 0] = torch.arange(total_len, dtype=torch.float32)

    # Global PyTorch RNG state must stay untouched across scoring & multi-round compression
    global_rng_before = torch.random.get_rng_state().clone()

    # Verify independent per-KV-head random scores (not broadcast across heads)
    press.compression_ratio = 0.25
    scores = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert scores.shape == (bsz, n_kv_heads, total_len)
    assert not torch.allclose(scores[0, 0, prompt_len:], scores[0, 1, prompt_len:])
    assert (scores[:, :, :prompt_len] >= 2.0).all()

    # Simulate 3 consecutive DecodingPress eviction rounds (append 16 new tokens -> compress back to 32)
    cur_k, cur_v = keys, values
    next_id = total_len
    for _ in range(3):
        press.compression_ratio = dec._find_target_compression_ratio(cur_k.shape[2], 32)
        cur_k, cur_v = press.compress(module, torch.empty(1, 1, 1), cur_k, cur_v, None, {})
        assert cur_k.shape[2] == 32
        for h in range(n_kv_heads):
            kept_ids = cur_v[0, h, :, 0].to(torch.long).tolist()
            # Chronological order intact AND exact prompt tokens 0..17 survive every round!
            assert kept_ids == sorted(kept_ids)
            assert kept_ids[:prompt_len] == list(range(prompt_len))

        # Verify heads actually evicted different trace tokens (independent per-head eviction)
        h0_trace = cur_v[0, 0, prompt_len:, 0].to(torch.long).tolist()
        h1_trace = cur_v[0, 1, prompt_len:, 0].to(torch.long).tolist()
        assert h0_trace != h1_trace

        # Append 16 newly decoded tokens (deterministic ones so global RNG stays untouched)
        new_k = torch.ones(bsz, n_kv_heads, 16, head_dim)
        new_v = torch.zeros(bsz, n_kv_heads, 16, head_dim)
        new_v[:, :, :, 0] = torch.arange(next_id, next_id + 16, dtype=torch.float32)
        next_id += 16
        cur_k = torch.cat([cur_k, new_k], dim=2)
        cur_v = torch.cat([cur_v, new_v], dim=2)

    assert torch.equal(global_rng_before, torch.random.get_rng_state())

    # prompt_len >= budget safety: clamps anchor cleanly and emits a warning without crashing
    press.set_prompt_length(60)
    press.compression_ratio = 0.5  # budget = 24 < prompt_len=60
    big_k = torch.randn(bsz, n_kv_heads, 48, head_dim)
    big_v = torch.zeros(bsz, n_kv_heads, 48, head_dim)
    big_v[:, :, :, 0] = torch.arange(48, dtype=torch.float32)
    out_k, out_v = press.compress(module, torch.empty(1, 1, 1), big_k, big_v, None, {})
    assert out_k.shape[2] == 24
    assert out_v[0, 0, :, 0].to(torch.long).tolist() == list(range(24))
    captured = capsys.readouterr()
    assert "clamping protected prefix" in captured.out


def test_random_prop_exact_zone_parity_with_curdkv_prop_zones():
    from experiments.reasoning_probe import build_press

    r_prop = build_press("random_prop", target_size=256, compression_interval=128, seed=42).base_press
    c_prop = build_press("curdkv_prop_zones", target_size=256, compression_interval=128, seed=42).base_press
    assert isinstance(r_prop, ProtectedRandomPress)
    assert r_prop.prompt_anchor_ratio == 0.05
    assert r_prop.recent_window_ratio == 0.12
    assert r_prop.preserve_order is True

    # Exact span parity across T=256, T=512, T=1024, and tight budgets
    for budget in (20, 64, 256, 512, 1024):
        assert r_prop._resolve_protected_spans(seq_len=1500, budget=budget) == c_prop._resolve_protected_spans(
            seq_len=1500, budget=budget
        )
    assert r_prop._resolve_protected_spans(seq_len=1500, budget=256) == (13, 31)
    assert r_prop._resolve_protected_spans(seq_len=1500, budget=512) == (26, 61)

    # Verify global RNG untouched & independent per-head random scores in middle region
    module = _make_dummy_module(head_dim=32, layer_idx=0)
    keys = torch.randn(1, 3, 384, 32)
    values = torch.randn(1, 3, 384, 32)
    r_prop.compression_ratio = 1.0 - (256 / 384)
    rng_before = torch.random.get_rng_state().clone()
    scores = r_prop.score(module, torch.empty(1, 1, 1), keys, values, None, {})
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert (scores[:, :, :13] >= 2.0).all()
    assert (scores[:, :, -31:] >= 2.0).all()
    assert not torch.allclose(scores[0, 0, 13:-31], scores[0, 1, 13:-31])


def test_jsonl_missing_trailing_newline_and_concatenated_recovery(tmp_path):
    import json

    from experiments.plot_results import load_run_artifacts
    from experiments.reasoning_probe import ensure_trailing_newline, load_existing_traces

    rec1 = {"method": "baseline", "target_size": 0, "unique_id": "p/1", "outcome": "correct"}
    rec2 = {"method": "baseline", "target_size": 0, "unique_id": "p/2", "outcome": "wrong_answer"}

    # 1. File without trailing newline gets fixed before append so new writes stay on their own line
    p_nonl = tmp_path / "run_traces.jsonl"
    p_nonl.write_text(json.dumps(rec1), encoding="utf-8")  # deliberately NO trailing \n
    ensure_trailing_newline(p_nonl)
    with p_nonl.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec2) + "\n")
    lines = p_nonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == rec1 and json.loads(lines[1]) == rec2

    # 2. Pre-existing concatenated JSON objects on one line are still cleanly recovered by both loaders
    p_concat = tmp_path / "concat_traces.jsonl"
    p_concat.write_text(json.dumps(rec1) + json.dumps(rec2) + "\n", encoding="utf-8")
    (tmp_path / "concat_summary.json").write_text(json.dumps({"metadata": {}, "results": []}), encoding="utf-8")

    dedup = load_existing_traces(p_concat)
    assert len(dedup) == 2
    assert dedup[("baseline", 0, "p/1")]["outcome"] == "correct"
    assert dedup[("baseline", 0, "p/2")]["outcome"] == "wrong_answer"

    _, plot_traces = load_run_artifacts(tmp_path, "concat")
    assert len(plot_traces) == 2


@pytest.mark.parametrize("method_name,expect_resample", [("curdkv_pp", False), ("curdkv_pp_stochastic", True)])
def test_curdkv_pp_multi_round_retention_clamping_parity_and_rng(method_name: str, expect_resample: bool, capsys):
    from experiments.plot_results import METHOD_STYLES
    from experiments.reasoning_probe import build_press

    assert method_name in METHOD_STYLES
    bsz, n_kv_heads, head_dim = 1, 2, 32
    prompt_len = 18
    module = _make_dummy_module(head_dim=head_dim, layer_idx=2)

    dec = build_press(method_name, target_size=32, compression_interval=16, seed=42)
    press = dec.base_press
    assert isinstance(press, ReasoningCurDKVPress)
    assert press.pin_full_prompt is True
    assert press.recent_window_size == 0
    assert press.recent_window_ratio is None
    assert press.prompt_anchor_ratio is None
    assert press.score_smoothing == "none"
    assert press.key_weight == 1.0 and press.value_weight == 1.0
    assert press.recency_decay == 0.0
    assert press.resample_projection is expect_resample
    assert press.preserve_order is True

    # Confirm non-pp presets do NOT set pin_full_prompt (won't be overwritten by prompt_len hook)
    assert build_press("reasoning_curdkv", target_size=32, compression_interval=16).base_press.pin_full_prompt is False
    assert build_press("curdkv_zones_only", target_size=32, compression_interval=16).base_press.pin_full_prompt is False

    press.set_prompt_length(prompt_len)

    torch.manual_seed(99)
    total_len = 48
    keys = torch.randn(bsz, n_kv_heads, total_len, head_dim) + 0.5
    values = torch.randn(bsz, n_kv_heads, total_len, head_dim) + 0.5

    # Parity check: curdkv_pp must match pure CurDKVPress relative ranking on generated tokens [prompt_len:]
    if not expect_resample:
        vanilla = build_press("curdkv", target_size=32, compression_interval=16, seed=42).base_press
        press.compression_ratio = 0.25
        s_pp = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
        s_van = vanilla.score(module, torch.empty(1, 1, 1), keys, values, None, {})
        assert (s_pp[:, :, :prompt_len] >= 2.0).all()
        assert torch.equal(
            torch.argsort(s_pp[0, 0, prompt_len:]),
            torch.argsort(s_van[0, 0, prompt_len:]),
        )
    else:
        # curdkv_pp_stochastic must advance G_t across calls without mutating global PyTorch RNG
        rng_before = torch.random.get_rng_state().clone()
        press.compression_ratio = 0.25
        s0 = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
        s1 = press.score(module, torch.empty(1, 1, 1), keys, values, None, {})
        assert not torch.allclose(s0[:, :, prompt_len:], s1[:, :, prompt_len:])
        assert torch.equal(rng_before, torch.random.get_rng_state())

    # Multi-round retention: stamp tiny position marker in values[..., 0] and run 3 eviction rounds
    pos_keys = torch.randn(bsz, n_kv_heads, total_len, head_dim) + 2.0
    pos_vals = torch.randn(bsz, n_kv_heads, total_len, head_dim) + 2.0
    # Make prompt norms tiny so ONLY full-prompt pinning can save them
    pos_keys[:, :, :prompt_len, :] = 1e-4
    pos_vals[:, :, :prompt_len, :] = 1e-4
    pos_vals[:, :, :, 0] = torch.arange(total_len, dtype=torch.float32) * 1e-6

    cur_k, cur_v = pos_keys, pos_vals
    next_id = total_len
    for _ in range(3):
        press.compression_ratio = dec._find_target_compression_ratio(cur_k.shape[2], 32)
        cur_k, cur_v = press.compress(module, torch.empty(1, 1, 1), cur_k, cur_v, None, {})
        assert cur_k.shape[2] == 32
        kept_ids = torch.round(cur_v[0, 0, :, 0] * 1e6).to(torch.long).tolist()
        assert kept_ids == sorted(kept_ids)
        assert kept_ids[:prompt_len] == list(range(prompt_len))

        new_k = torch.randn(bsz, n_kv_heads, 16, head_dim) + 2.0
        new_v = torch.randn(bsz, n_kv_heads, 16, head_dim) + 2.0
        new_v[:, :, :, 0] = torch.arange(next_id, next_id + 16, dtype=torch.float32) * 1e-6
        next_id += 16
        cur_k = torch.cat([cur_k, new_k], dim=2)
        cur_v = torch.cat([cur_v, new_v], dim=2)

    # Clamping when prompt_len >= budget: clamps cleanly to budget & emits warning without crashing
    press.set_prompt_length(60)
    press.compression_ratio = 0.5  # budget = 24 < prompt_len = 60
    big_k = torch.ones(bsz, n_kv_heads, 48, head_dim)
    big_v = torch.zeros(bsz, n_kv_heads, 48, head_dim)
    big_v[:, :, :, 0] = torch.arange(48, dtype=torch.float32)
    out_k, out_v = press.compress(module, torch.empty(1, 1, 1), big_k, big_v, None, {})
    assert out_k.shape[2] == 24
    assert out_v[0, 0, :, 0].to(torch.long).tolist() == list(range(24))
    assert "clamping protected prefix" in capsys.readouterr().out


def test_reasoning_probe_passes_prompt_len_to_all_pp_methods(tmp_path, monkeypatch):
    from experiments import reasoning_probe as rp

    seen_calls: list[tuple[str, int]] = []
    orig_build = rp.build_press

    def spy_build_press(method: str, **kwargs):
        dec = orig_build(method, **kwargs)
        if dec is not None and hasattr(dec.base_press, "set_prompt_length"):
            orig_set = dec.base_press.set_prompt_length

            def wrapped_set(plen: int):
                seen_calls.append((method, plen))
                return orig_set(plen)

            dec.base_press.set_prompt_length = wrapped_set
        return dec

    monkeypatch.setattr(rp, "build_press", spy_build_press)

    args = rp.parse_args(
        [
            "--tiny-mock-model",
            "--device",
            "cpu",
            "--methods",
            "curdkv_pp",
            "curdkv_pp_stochastic",
            "random_pp",
            "curdkv_zones_only",
            "--target-sizes",
            "24",
            "--compression-interval",
            "8",
            "--max-new-tokens",
            "16",
            "--num-samples",
            "2",
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "pp_hook_check",
        ]
    )
    rp.run_benchmark(args)

    # Each of the 3 pp methods gets (prompt_len > 0) before generate and (0) in finally for each of 2 problems
    for m in ("curdkv_pp", "curdkv_pp_stochastic", "random_pp"):
        m_calls = [plen for name, plen in seen_calls if name == m]
        assert len(m_calls) == 4
        assert m_calls[0] > 0 and m_calls[1] == 0
        assert m_calls[2] > 0 and m_calls[3] == 0

    # Non-pp fixed-zone preset must NEVER have set_prompt_length triggered by run_benchmark
    assert [plen for name, plen in seen_calls if name == "curdkv_zones_only"] == []

