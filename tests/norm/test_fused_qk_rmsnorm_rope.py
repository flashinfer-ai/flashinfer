"""
Tests for fused QK RMSNorm + 3D RoPE kernel.

Tests correctness against a PyTorch reference implementation that matches
the WAN 2.2 model.py:
  - RMSNorm across all heads (not per-head)
  - 3D RoPE with frame/height/width spatial decomposition
  - V passthrough copy
  - Optional FP8 E4M3 quantized output

Both interleaved and non-interleaved (NeoX) RoPE modes are tested.
"""

import pytest
import torch
import torch.nn as nn

from flashinfer.diffusion_ops import fused_qk_rmsnorm_rope


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------


def apply_rotary_emb_interleaved(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """Interleaved RoPE (pairs adjacent elements: 0,1  2,3  ...).

    hidden_states: [batch, seq, num_heads, head_dim]
    freqs_cos/sin: [batch, seq, 1, head_dim]
    """
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


def apply_rotary_emb_neox(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """NeoX-style RoPE matching the kernel's per-element frequency mapping.

    The kernel's NeoX path uses (dim_idx * 2) & ((1 << log_head_dim) - 1) to
    map each element to a frequency index, then swaps first/second halves via
    warp shuffle. Each element gets its own cos/sin value.

    hidden_states: [batch, seq, num_heads, head_dim]
    freqs_cos/sin: [batch, seq, 1, head_dim] — per-element cos/sin values
        computed using the kernel's mapped frequency index convention.
    """
    half = hidden_states.shape[-1] // 2
    x1 = hidden_states[..., :half]
    x2 = hidden_states[..., half:]
    cos1 = freqs_cos[..., :half]
    sin1 = freqs_sin[..., :half]
    cos2 = freqs_cos[..., half:]
    sin2 = freqs_sin[..., half:]
    out = torch.empty_like(hidden_states)
    out[..., :half] = x1 * cos1 - x2 * sin1
    out[..., half:] = x2 * cos2 + x1 * sin2
    return out.type_as(hidden_states)


def get_1d_rotary_pos_embed(dim, length, theta, device):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim)
    )
    pos = torch.arange(length, device=device, dtype=torch.float64)
    freqs = torch.einsum("i,j->ij", pos, inv_freq)

    cos_out = torch.zeros(length, dim, device=device, dtype=torch.float64)
    sin_out = torch.zeros(length, dim, device=device, dtype=torch.float64)
    cos_out[:, 0::2] = torch.cos(freqs)
    cos_out[:, 1::2] = torch.cos(freqs)
    sin_out[:, 0::2] = torch.sin(freqs)
    sin_out[:, 1::2] = torch.sin(freqs)
    return cos_out, sin_out


def create_3d_rotary_embeddings(
    batch_size, ppf, pph, ppw, head_dim, device, base=10000.0, dtype=torch.bfloat16
):
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim

    max_len = max(ppf, pph, ppw)
    t_cos, t_sin = get_1d_rotary_pos_embed(t_dim, max_len, base, device)
    h_cos, h_sin = get_1d_rotary_pos_embed(h_dim, max_len, base, device)
    w_cos, w_sin = get_1d_rotary_pos_embed(w_dim, max_len, base, device)

    t_cos_3d = (
        t_cos[:ppf].view(1, ppf, 1, 1, t_dim).expand(batch_size, ppf, pph, ppw, t_dim)
    )
    t_sin_3d = (
        t_sin[:ppf].view(1, ppf, 1, 1, t_dim).expand(batch_size, ppf, pph, ppw, t_dim)
    )
    h_cos_3d = (
        h_cos[:pph].view(1, 1, pph, 1, h_dim).expand(batch_size, ppf, pph, ppw, h_dim)
    )
    h_sin_3d = (
        h_sin[:pph].view(1, 1, pph, 1, h_dim).expand(batch_size, ppf, pph, ppw, h_dim)
    )
    w_cos_3d = (
        w_cos[:ppw].view(1, 1, 1, ppw, w_dim).expand(batch_size, ppf, pph, ppw, w_dim)
    )
    w_sin_3d = (
        w_sin[:ppw].view(1, 1, 1, ppw, w_dim).expand(batch_size, ppf, pph, ppw, w_dim)
    )

    freqs_cos = torch.cat([t_cos_3d, h_cos_3d, w_cos_3d], dim=-1)
    freqs_sin = torch.cat([t_sin_3d, h_sin_3d, w_sin_3d], dim=-1)

    seq_len = ppf * pph * ppw
    freqs_cos = freqs_cos.reshape(batch_size, seq_len, 1, head_dim).to(dtype)
    freqs_sin = freqs_sin.reshape(batch_size, seq_len, 1, head_dim).to(dtype)
    return freqs_cos, freqs_sin


def create_3d_rotary_embeddings_neox(
    batch_size, ppf, pph, ppw, head_dim, device, base=10000.0, dtype=torch.bfloat16
):
    """Create NeoX-style 3D rotary embeddings matching the kernel's per-element mapping.

    The kernel's NeoX path applies (dim_idx * 2) & ((1 << log_head_dim) - 1) to
    compute a mapped dimension index, then uses that to look up both the frequency
    AND the spatial dimension (frame/height/width) for position ID selection.

    This means each element gets its own cos/sin, and adjacent elements within
    a float2 pair can map to different spatial dimensions.

    Returns freqs_cos, freqs_sin with shape [batch, seq_len, 1, head_dim].
    """
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    log_head_dim = head_dim.bit_length() - 1
    numElemsPerThread = head_dim // 32

    freq_table = []
    for i in range(t_dim // 2):
        freq_table.append(base ** (-2.0 * i / t_dim))
    for i in range(h_dim // 2):
        freq_table.append(base ** (-2.0 * i / h_dim))
    for i in range(w_dim // 2):
        freq_table.append(base ** (-2.0 * i / w_dim))
    freq_table = torch.tensor(freq_table, dtype=torch.float64, device=device)

    height_slice_start = t_dim
    width_slice_start = t_dim + h_dim

    # Build per-element freq and spatial-dim assignment following the kernel's mapping
    freq_per_elem = torch.zeros(head_dim, dtype=torch.float64, device=device)
    spatial_dim_per_elem = torch.zeros(head_dim, dtype=torch.long, device=device)

    for elem_idx in range(head_dim):
        laneId = elem_idx // numElemsPerThread
        within_lane = elem_idx % numElemsPerThread
        ii = within_lane // 2
        comp = within_lane % 2
        raw = laneId * numElemsPerThread + ii * 2 + comp
        mapped = (raw * 2) & ((1 << log_head_dim) - 1)
        freq_idx = mapped >> 1
        freq_per_elem[elem_idx] = freq_table[freq_idx]
        if mapped >= width_slice_start:
            spatial_dim_per_elem[elem_idx] = 2  # width
        elif mapped >= height_slice_start:
            spatial_dim_per_elem[elem_idx] = 1  # height
        else:
            spatial_dim_per_elem[elem_idx] = 0  # frame

    seq_len = ppf * pph * ppw
    cos_out = torch.zeros(
        batch_size, seq_len, 1, head_dim, dtype=torch.float64, device=device
    )
    sin_out = torch.zeros(
        batch_size, seq_len, 1, head_dim, dtype=torch.float64, device=device
    )

    for b in range(batch_size):
        for s in range(seq_len):
            tok = s
            pos_t = tok // (pph * ppw)
            pos_x = tok % (pph * ppw)
            pos_h = pos_x // ppw
            pos_w = pos_x % ppw
            pos_ids = torch.tensor(
                [pos_t, pos_h, pos_w], dtype=torch.float64, device=device
            )

            for d in range(head_dim):
                pos_id = pos_ids[spatial_dim_per_elem[d]]
                theta = pos_id * freq_per_elem[d]
                cos_out[b, s, 0, d] = torch.cos(theta)
                sin_out[b, s, 0, d] = torch.sin(theta)

    return cos_out.to(dtype), sin_out.to(dtype)


def compute_rope_dims(head_dim):
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    return t_dim, h_dim, w_dim


def reference_qk_norm_rope(
    query, key, value, norm_q, norm_k, num_heads, freqs_cos, freqs_sin, interleave=True
):
    query = norm_q(query)
    key = norm_k(key)

    query = query.unflatten(2, (num_heads, -1))
    key = key.unflatten(2, (num_heads, -1))
    value = value.unflatten(2, (num_heads, -1))

    apply_fn = apply_rotary_emb_interleaved if interleave else apply_rotary_emb_neox
    query = apply_fn(query, freqs_cos, freqs_sin)
    key = apply_fn(key, freqs_cos, freqs_sin)

    return query, key, value


# ---------------------------------------------------------------------------
# Fixtures / constants
# ---------------------------------------------------------------------------

# Configs from official WAN model releases (github.com/Wan-Video/Wan2.1, Wan2.2)
WAN_CONFIGS = {
    "wan2.1-1.3B": {  # wan/configs/wan_t2v_1_3B.py: dim=1536, num_heads=12
        "num_heads": 12,
        "head_dim": 128,
        "hidden_dim": 12 * 128,  # 1536
        "eps": 1e-6,
        "base": 10000.0,
    },
    "wan2.2-5B": {  # wan/configs/wan_ti2v_5B.py: dim=3072, num_heads=24
        "num_heads": 24,
        "head_dim": 128,
        "hidden_dim": 24 * 128,  # 3072
        "eps": 1e-6,
        "base": 10000.0,
    },
    "wan2.1-14B": {  # wan/configs/wan_t2v_14B.py: dim=5120, num_heads=40
        "num_heads": 40,
        "head_dim": 128,
        "hidden_dim": 40 * 128,  # 5120
        "eps": 1e-6,
        "base": 10000.0,
    },
}

# Default config used for most tests (WAN 2.2 5B, the production target)
WAN_CONFIG = WAN_CONFIGS["wan2.2-5B"]

INTERLEAVED_SHAPES = [
    (1, 5, 12, 32),  # Production: 5x12x32=1920
    (1, 5, 12, 8),  # Smaller: 5x12x8=480
    (1, 5, 48, 32),  # Larger: 5x48x32=7680
    (2, 5, 12, 32),  # batch=2
    (1, 5, 6, 4),  # Tiny: 5x6x4=120
    (4, 5, 12, 32),  # batch=4
    (1, 5, 12, 16),  # Half seq: 5x12x16=960
    (1, 10, 12, 32),  # Double frames: 10x12x32=3840
]

NEOX_SHAPES = [
    (1, 5, 12, 8),
    (1, 5, 6, 4),
    (2, 5, 12, 32),
]


# ---------------------------------------------------------------------------
# Correctness: interleaved RoPE (primary path, used in production)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size,ppf,pph,ppw", INTERLEAVED_SHAPES)
def test_interleaved_correctness(batch_size, ppf, pph, ppw):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    eps = WAN_CONFIG["eps"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))

    freqs_cos, freqs_sin = create_3d_rotary_embeddings(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )

    q_ref, k_ref, v_ref = reference_qk_norm_rope(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        num_heads,
        freqs_cos,
        freqs_sin,
        interleave=True,
    )

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_fused, k_fused, v_fused = fused_qk_rmsnorm_rope(
        qkv_combined,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=True,
        is_qk_norm=True,
    )

    q_ref_flat = q_ref.flatten(2)
    k_ref_flat = k_ref.flatten(2)
    q_fused_flat = q_fused.flatten(2)
    k_fused_flat = k_fused.flatten(2)

    q_max_diff = (q_fused_flat.float() - q_ref_flat.float()).abs().max().item()
    k_max_diff = (k_fused_flat.float() - k_ref_flat.float()).abs().max().item()

    assert q_max_diff < 0.1, f"Q max diff {q_max_diff} >= 0.1"
    assert k_max_diff < 0.1, f"K max diff {k_max_diff} >= 0.1"


# ---------------------------------------------------------------------------
# Correctness: non-interleaved (NeoX) RoPE — first validation of this path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size,ppf,pph,ppw", NEOX_SHAPES)
def test_neox_correctness(batch_size, ppf, pph, ppw):
    """NeoX (non-interleaved) RoPE path validation."""

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    eps = WAN_CONFIG["eps"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    seq_len = ppf * pph * ppw

    torch.manual_seed(123)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))

    freqs_cos, freqs_sin = create_3d_rotary_embeddings_neox(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )

    q_ref, k_ref, v_ref = reference_qk_norm_rope(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        num_heads,
        freqs_cos,
        freqs_sin,
        interleave=False,
    )

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_fused, k_fused, v_fused = fused_qk_rmsnorm_rope(
        qkv_combined,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=False,
        is_qk_norm=True,
    )

    q_ref_flat = q_ref.flatten(2)
    k_ref_flat = k_ref.flatten(2)
    q_fused_flat = q_fused.flatten(2)
    k_fused_flat = k_fused.flatten(2)

    q_max_diff = (q_fused_flat.float() - q_ref_flat.float()).abs().max().item()
    k_max_diff = (k_fused_flat.float() - k_ref_flat.float()).abs().max().item()

    assert q_max_diff < 0.1, f"NeoX Q max diff {q_max_diff} >= 0.1"
    assert k_max_diff < 0.1, f"NeoX K max diff {k_max_diff} >= 0.1"


# ---------------------------------------------------------------------------
# Correctness: V passthrough (should be an exact BF16 copy)
# ---------------------------------------------------------------------------


def test_v_passthrough():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_weight = torch.ones(hidden_dim, device=device, dtype=dtype)
    k_weight = torch.ones(hidden_dim, device=device, dtype=dtype)

    _, _, v_fused = fused_qk_rmsnorm_rope(
        qkv_combined,
        q_weight,
        k_weight,
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        interleave=True,
        is_qk_norm=True,
    )

    v_expected = value.unflatten(2, (num_heads, head_dim))
    assert torch.equal(v_fused, v_expected), "V output should be an exact copy"


# ---------------------------------------------------------------------------
# Correctness: destination-passing style (pre-allocated output)
# ---------------------------------------------------------------------------


def test_destination_passing():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    qkv = torch.randn(batch_size, seq_len, 3 * hidden_dim, device=device, dtype=dtype)

    q_out = torch.empty(
        batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype
    )
    k_out = torch.empty(
        batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype
    )
    v_out = torch.empty(
        batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype
    )

    q_ret, k_ret, v_ret = fused_qk_rmsnorm_rope(
        qkv,
        torch.ones(hidden_dim, device=device, dtype=dtype),
        torch.ones(hidden_dim, device=device, dtype=dtype),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        interleave=True,
        is_qk_norm=True,
        q_out=q_out,
        k_out=k_out,
        v_out=v_out,
    )

    assert q_ret is q_out
    assert k_ret is k_out
    assert v_ret is v_out


# ---------------------------------------------------------------------------
# Correctness: 2D (pre-flattened) input
# ---------------------------------------------------------------------------


def test_2d_input():
    """2D [num_tokens, hidden] input should produce same results as 3D."""

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    eps = WAN_CONFIG["eps"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 2, 5, 6, 4
    seq_len = ppf * pph * ppw
    num_tokens = batch_size * seq_len

    torch.manual_seed(42)
    qkv_3d = torch.randn(
        batch_size, seq_len, 3 * hidden_dim, device=device, dtype=dtype
    )
    qkv_2d = qkv_3d.view(num_tokens, 3 * hidden_dim).contiguous()

    kwargs = dict(
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=True,
        is_qk_norm=True,
    )
    q_weight = torch.ones(hidden_dim, device=device, dtype=dtype)
    k_weight = torch.ones(hidden_dim, device=device, dtype=dtype)

    q_3d, k_3d, v_3d = fused_qk_rmsnorm_rope(qkv_3d, q_weight, k_weight, **kwargs)
    q_2d, k_2d, v_2d = fused_qk_rmsnorm_rope(qkv_2d, q_weight, k_weight, **kwargs)

    assert q_3d.ndim == 4, f"3D input should give 4D output, got {q_3d.ndim}D"
    assert q_2d.ndim == 3, f"2D input should give 3D output, got {q_2d.ndim}D"
    assert q_3d.shape == (batch_size, seq_len, num_heads, head_dim)
    assert q_2d.shape == (num_tokens, num_heads, head_dim)

    assert torch.equal(q_3d.view(num_tokens, num_heads, head_dim), q_2d)
    assert torch.equal(k_3d.view(num_tokens, num_heads, head_dim), k_2d)
    assert torch.equal(v_3d.view(num_tokens, num_heads, head_dim), v_2d)


# ---------------------------------------------------------------------------
# Correctness: FP8 output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_scale", [1.0, 0.5, 2.0])
def test_fp8_output(output_scale):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    eps = WAN_CONFIG["eps"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()

    q_fp8, k_fp8, v_fp8 = fused_qk_rmsnorm_rope(
        qkv_combined,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=True,
        is_qk_norm=True,
        output_fp8=True,
        output_quant_scale=output_scale,
        v_quant_scale=output_scale,
    )

    assert q_fp8.dtype == torch.float8_e4m3fn
    assert k_fp8.dtype == torch.float8_e4m3fn
    assert v_fp8.dtype == torch.float8_e4m3fn
    assert q_fp8.shape == (batch_size, seq_len, num_heads, head_dim)
    assert q_fp8.is_contiguous()

    freqs_cos, freqs_sin = create_3d_rotary_embeddings(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )
    q_ref, k_ref, _ = reference_qk_norm_rope(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        num_heads,
        freqs_cos,
        freqs_sin,
        interleave=True,
    )
    q_ref_fp8 = (q_ref.float() * output_scale).to(torch.float8_e4m3fn)
    k_ref_fp8 = (k_ref.float() * output_scale).to(torch.float8_e4m3fn)

    q_diff = (
        (q_fp8.flatten(2).float() - q_ref_fp8.flatten(2).float()).abs().max().item()
    )
    k_diff = (
        (k_fp8.flatten(2).float() - k_ref_fp8.flatten(2).float()).abs().max().item()
    )

    # Observed max diffs scale as ~0.5 * output_scale (FP8 quantization boundary
    # rounding between kernel's float32 intermediate and reference's BF16 path).
    # Allow 50% headroom over observed worst case.
    max_allowed = max(0.75 * output_scale, 0.375)
    assert q_diff < max_allowed, f"FP8 Q diff {q_diff} >= {max_allowed}"
    assert k_diff < max_allowed, f"FP8 K diff {k_diff} >= {max_allowed}"


# ---------------------------------------------------------------------------
# Correctness: is_qk_norm=False (RoPE only, no normalization)
# ---------------------------------------------------------------------------


def test_rope_only_no_norm():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_weight = torch.ones(hidden_dim, device=device, dtype=dtype)
    k_weight = torch.ones(hidden_dim, device=device, dtype=dtype)

    q_fused, k_fused, _ = fused_qk_rmsnorm_rope(
        qkv_combined,
        q_weight,
        k_weight,
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        base=base,
        interleave=True,
        is_qk_norm=False,
    )

    freqs_cos, freqs_sin = create_3d_rotary_embeddings(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )
    q_heads = query.unflatten(2, (num_heads, head_dim))
    k_heads = key.unflatten(2, (num_heads, head_dim))
    q_ref = apply_rotary_emb_interleaved(q_heads, freqs_cos, freqs_sin)
    k_ref = apply_rotary_emb_interleaved(k_heads, freqs_cos, freqs_sin)

    q_diff = (q_fused.flatten(2).float() - q_ref.flatten(2).float()).abs().max().item()
    k_diff = (k_fused.flatten(2).float() - k_ref.flatten(2).float()).abs().max().item()

    assert q_diff < 0.05, f"RoPE-only Q diff {q_diff} >= 0.05"
    assert k_diff < 0.05, f"RoPE-only K diff {k_diff} >= 0.05"


def test_rope_only_fp8():
    """RoPE only (no norm) with FP8 output — tests the is_qk_norm=False + output_fp8=True path."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = WAN_CONFIG["num_heads"]
    head_dim = WAN_CONFIG["head_dim"]
    hidden_dim = WAN_CONFIG["hidden_dim"]
    base = WAN_CONFIG["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_weight = torch.ones(hidden_dim, device=device, dtype=dtype)
    k_weight = torch.ones(hidden_dim, device=device, dtype=dtype)

    output_scale = 1.0
    q_fp8, k_fp8, v_fp8 = fused_qk_rmsnorm_rope(
        qkv_combined,
        q_weight,
        k_weight,
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        base=base,
        interleave=True,
        is_qk_norm=False,
        output_fp8=True,
        output_quant_scale=output_scale,
        v_quant_scale=output_scale,
    )

    assert q_fp8.dtype == torch.float8_e4m3fn
    assert k_fp8.dtype == torch.float8_e4m3fn
    assert v_fp8.dtype == torch.float8_e4m3fn

    # Reference: RoPE in BF16 then quantize to FP8
    freqs_cos, freqs_sin = create_3d_rotary_embeddings(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )
    q_heads = query.unflatten(2, (num_heads, head_dim))
    k_heads = key.unflatten(2, (num_heads, head_dim))
    q_ref = apply_rotary_emb_interleaved(q_heads, freqs_cos, freqs_sin)
    k_ref = apply_rotary_emb_interleaved(k_heads, freqs_cos, freqs_sin)
    q_ref_fp8 = (q_ref.float() * output_scale).to(torch.float8_e4m3fn)
    k_ref_fp8 = (k_ref.float() * output_scale).to(torch.float8_e4m3fn)

    q_diff = (
        (q_fp8.flatten(2).float() - q_ref_fp8.flatten(2).float()).abs().max().item()
    )
    k_diff = (
        (k_fp8.flatten(2).float() - k_ref_fp8.flatten(2).float()).abs().max().item()
    )

    max_allowed = 0.75
    assert q_diff < max_allowed, f"FP8 RoPE-only Q diff {q_diff} >= {max_allowed}"
    assert k_diff < max_allowed, f"FP8 RoPE-only K diff {k_diff} >= {max_allowed}"


# ---------------------------------------------------------------------------
# Correctness: multi-config (WAN 1.3B, 5B, 14B model sizes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name",
    [
        "wan2.1-1.3B",
        "wan2.2-5B",
        pytest.param(
            "wan2.1-14B",
            marks=pytest.mark.xfail(
                reason="14B has num_heads=40 which exceeds kernel MAX_HEADS=32",
                raises=ValueError,
                strict=True,
            ),
        ),
    ],
)
def test_multi_config(config_name):
    """Test across WAN model sizes: 1.3B (12 heads), 5B (24 heads), 14B (40 heads)."""

    cfg = WAN_CONFIGS[config_name]
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = cfg["num_heads"]
    head_dim = cfg["head_dim"]
    hidden_dim = cfg["hidden_dim"]
    eps = cfg["eps"]
    base = cfg["base"]
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)

    batch_size, ppf, pph, ppw = 1, 5, 6, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(42)
    query = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hidden_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hidden_dim, device=device))

    freqs_cos, freqs_sin = create_3d_rotary_embeddings(
        batch_size, ppf, pph, ppw, head_dim, device, base, dtype
    )

    q_ref, k_ref, _ = reference_qk_norm_rope(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        num_heads,
        freqs_cos,
        freqs_sin,
        interleave=True,
    )

    qkv_combined = torch.cat([query, key, value], dim=-1).contiguous()
    q_fused, k_fused, _ = fused_qk_rmsnorm_rope(
        qkv_combined,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=num_heads,
        num_heads_k=num_heads,
        num_heads_v=num_heads,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=True,
        is_qk_norm=True,
    )

    q_diff = (q_fused.flatten(2).float() - q_ref.flatten(2).float()).abs().max().item()
    k_diff = (k_fused.flatten(2).float() - k_ref.flatten(2).float()).abs().max().item()

    assert q_diff < 0.1, f"{config_name} Q max diff {q_diff} >= 0.1"
    assert k_diff < 0.1, f"{config_name} K max diff {k_diff} >= 0.1"


# ---------------------------------------------------------------------------
# Validation: error cases
# ---------------------------------------------------------------------------


def test_error_non_cuda():
    qkv = torch.randn(1, 120, 3 * 3072, dtype=torch.bfloat16)
    w = torch.ones(3072, dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
        )


def test_error_wrong_dtype():
    device = torch.device("cuda")
    qkv = torch.randn(1, 120, 3 * 3072, dtype=torch.float16, device=device)
    w = torch.ones(3072, dtype=torch.bfloat16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
        )


def test_error_bad_head_dim():
    device = torch.device("cuda")
    head_dim = 96
    hidden = 24 * head_dim
    qkv = torch.randn(1, 120, 3 * hidden, dtype=torch.bfloat16, device=device)
    w = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=32,
            num_height_channels=32,
            num_width_channels=32,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=head_dim,
        )


def test_error_channel_sum_mismatch():
    device = torch.device("cuda")
    qkv = torch.randn(1, 120, 3 * 3072, dtype=torch.bfloat16, device=device)
    w = torch.ones(3072, dtype=torch.bfloat16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=40,
            num_height_channels=40,
            num_width_channels=40,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
        )


def test_error_seq_len_mismatch():
    device = torch.device("cuda")
    qkv = torch.randn(1, 100, 3 * 3072, dtype=torch.bfloat16, device=device)
    w = torch.ones(3072, dtype=torch.bfloat16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
        )


def test_error_wrong_weight_size():
    device = torch.device("cuda")
    qkv = torch.randn(1, 120, 3 * 3072, dtype=torch.bfloat16, device=device)
    w_good = torch.ones(3072, dtype=torch.bfloat16, device=device)
    w_bad = torch.ones(1024, dtype=torch.bfloat16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w_bad,
            w_good,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
        )


def test_error_wrong_output_shape():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    qkv = torch.randn(1, 120, 3 * 3072, dtype=dtype, device=device)
    w = torch.ones(3072, dtype=dtype, device=device)
    bad_q_out = torch.empty(
        1, 120, 12, 128, dtype=dtype, device=device
    )  # 12 heads, not 24
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
            q_out=bad_q_out,
        )


def test_error_wrong_output_dtype():
    device = torch.device("cuda")
    qkv = torch.randn(1, 120, 3 * 3072, dtype=torch.bfloat16, device=device)
    w = torch.ones(3072, dtype=torch.bfloat16, device=device)
    bad_q_out = torch.empty(1, 120, 24, 128, dtype=torch.float16, device=device)
    with pytest.raises((ValueError, RuntimeError)):
        fused_qk_rmsnorm_rope(
            qkv,
            w,
            w,
            ppf=5,
            pph=6,
            ppw=4,
            num_frame_channels=44,
            num_height_channels=42,
            num_width_channels=42,
            num_heads_q=24,
            num_heads_k=24,
            num_heads_v=24,
            head_dim=128,
            q_out=bad_q_out,
        )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_qk_norm", [True, False])
@pytest.mark.parametrize("output_fp8", [False, True])
def test_misaligned_contiguous_slices(head_dim, is_qk_norm, output_fp8):
    """Contiguous slices with non-16B storage offsets must succeed without aborting."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    ppf, pph, ppw = 2, 2, 2
    num_tokens = ppf * pph * ppw * 2
    hq, hk, hv = 4, 4, 4
    nf, nh = head_dim // 4, head_dim // 4
    nw = head_dim - nf - nh
    out_dtype = torch.float8_e4m3fn if output_fp8 else torch.bfloat16

    qkv = torch.randn(
        num_tokens, (hq + hk + hv) * head_dim, dtype=torch.bfloat16, device=device
    )
    qw = torch.randn(hq * head_dim, dtype=torch.bfloat16, device=device)
    kw = torch.randn(hk * head_dim, dtype=torch.bfloat16, device=device)

    ref_q, ref_k, ref_v = fused_qk_rmsnorm_rope(
        qkv,
        qw,
        kw,
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=nf,
        num_height_channels=nh,
        num_width_channels=nw,
        num_heads_q=hq,
        num_heads_k=hk,
        num_heads_v=hv,
        head_dim=head_dim,
        is_qk_norm=is_qk_norm,
        output_fp8=output_fp8,
    )

    def _slice_copy(src: torch.Tensor, offset: int) -> torch.Tensor:
        flat = src.reshape(-1)
        buf = torch.zeros(flat.numel() + offset + 16, dtype=src.dtype, device=device)
        out = buf[offset : offset + flat.numel()].view(src.shape)
        out.copy_(src)
        return out

    def _slice_empty(shape, dtype, offset: int) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= d
        buf = torch.empty(numel + offset + 16, dtype=dtype, device=device)
        return buf[offset : offset + numel].view(shape)

    for slot in ("qkv", "q_weight", "k_weight", "q_out", "k_out", "v_out"):
        for off in (1, 2, 4):
            qkv_i = _slice_copy(qkv, off) if slot == "qkv" else qkv
            qw_i = _slice_copy(qw, off) if slot == "q_weight" else qw
            kw_i = _slice_copy(kw, off) if slot == "k_weight" else kw
            qo_i = (
                _slice_empty((num_tokens, hq, head_dim), out_dtype, off)
                if slot == "q_out"
                else None
            )
            ko_i = (
                _slice_empty((num_tokens, hk, head_dim), out_dtype, off)
                if slot == "k_out"
                else None
            )
            vo_i = (
                _slice_empty((num_tokens, hv, head_dim), out_dtype, off)
                if slot == "v_out"
                else None
            )

            oq, ok, ov = fused_qk_rmsnorm_rope(
                qkv_i,
                qw_i,
                kw_i,
                ppf=ppf,
                pph=pph,
                ppw=ppw,
                num_frame_channels=nf,
                num_height_channels=nh,
                num_width_channels=nw,
                num_heads_q=hq,
                num_heads_k=hk,
                num_heads_v=hv,
                head_dim=head_dim,
                is_qk_norm=is_qk_norm,
                output_fp8=output_fp8,
                q_out=qo_i,
                k_out=ko_i,
                v_out=vo_i,
            )
            if qo_i is not None:
                assert oq.data_ptr() == qo_i.data_ptr()
            if ko_i is not None:
                assert ok.data_ptr() == ko_i.data_ptr()
            if vo_i is not None:
                assert ov.data_ptr() == vo_i.data_ptr()
            assert torch.equal(oq.view(torch.uint8), ref_q.view(torch.uint8))
            assert torch.equal(ok.view(torch.uint8), ref_k.view(torch.uint8))
            assert torch.equal(ov.view(torch.uint8), ref_v.view(torch.uint8))


def test_direct_ffi_misaligned_raises_runtime_error():
    """Direct FFI calls reject misaligned pointers with RuntimeError (not SIGABRT),
    ignore unused weights when is_qk_norm=False, and require 8 B for FP8 outputs."""
    from flashinfer.norm import _get_fused_qk_rmsnorm_rope_module

    device = torch.device("cuda")
    mod = _get_fused_qk_rmsnorm_rope_module()
    hd, hq, hk, hv, num_tokens = 64, 4, 4, 4, 8

    def _offset_view(t: torch.Tensor, offset: int) -> torch.Tensor:
        buf = torch.empty(t.numel() + offset + 16, dtype=t.dtype, device=device)
        return buf[offset : offset + t.numel()].view_as(t)

    qkv = torch.randn(
        num_tokens, (hq + hk + hv) * hd, dtype=torch.bfloat16, device=device
    )
    qw = torch.randn(hq * hd, dtype=torch.bfloat16, device=device)
    kw = torch.randn(hk * hd, dtype=torch.bfloat16, device=device)
    qo = torch.empty(num_tokens, hq * hd, dtype=torch.bfloat16, device=device)
    ko = torch.empty(num_tokens, hk * hd, dtype=torch.bfloat16, device=device)
    vo = torch.empty(num_tokens, hv * hd, dtype=torch.bfloat16, device=device)

    bad_qkv = _offset_view(qkv, 2)
    bad_qw = _offset_view(qw, 2)
    bad_kw = _offset_view(kw, 2)
    bad_qo = _offset_view(qo, 2)
    bad_ko = _offset_view(ko, 2)
    bad_vo = _offset_view(vo, 2)

    def _call(a_qkv, a_qw, a_kw, a_qo, a_ko, a_vo, is_qk_norm, output_fp8):
        mod.fused_qk_rmsnorm_rope(
            a_qkv,
            a_qw,
            a_kw,
            a_qo,
            a_ko,
            a_vo,
            num_tokens,
            8,
            2,
            2,
            2,
            16,
            16,
            32,
            hq,
            hk,
            hv,
            hd,
            1e-6,
            10000.0,
            True,
            1.0,
            0.0,
            0.0,
            1.0,
            is_qk_norm,
            output_fp8,
            1.0,
            1.0,
        )

    # All 6 BF16 slots at 4 B alignment must raise RuntimeError (not SIGABRT)
    for args in [
        (bad_qkv, qw, kw, qo, ko, vo),
        (qkv, bad_qw, kw, qo, ko, vo),
        (qkv, qw, bad_kw, qo, ko, vo),
        (qkv, qw, kw, bad_qo, ko, vo),
        (qkv, qw, kw, qo, bad_ko, vo),
        (qkv, qw, kw, qo, ko, bad_vo),
    ]:
        with pytest.raises(RuntimeError, match="aligned"):
            _call(*args, True, False)

    # Unused weights must not require alignment when is_qk_norm=False
    _call(qkv, bad_qw, bad_kw, qo, ko, vo, False, False)

    # FP8 outputs require 8 B alignment: 4 B must raise, 8 B (non-16 B) must succeed
    qo_f8 = torch.empty(num_tokens, hq * hd, dtype=torch.float8_e4m3fn, device=device)
    ko_f8 = torch.empty(num_tokens, hk * hd, dtype=torch.float8_e4m3fn, device=device)
    vo_f8 = torch.empty(num_tokens, hv * hd, dtype=torch.float8_e4m3fn, device=device)

    for bad_idx in range(3):
        outs = [qo_f8, ko_f8, vo_f8]
        outs[bad_idx] = _offset_view(outs[bad_idx], 4)
        with pytest.raises(RuntimeError, match="aligned"):
            _call(qkv, qw, kw, outs[0], outs[1], outs[2], True, True)

    _call(
        qkv,
        qw,
        kw,
        _offset_view(qo_f8, 8),
        _offset_view(ko_f8, 8),
        _offset_view(vo_f8, 8),
        True,
        True,
    )
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Reference-checked coverage for multi-head-per-warp & partly filled warps:
# head_dim in {64, 128, 256}, odd/GQA head counts, YaRN, and FP8 with NeoX.
# ---------------------------------------------------------------------------


def _compute_adjusted_freq_ref(
    half_dim_val: int,
    base: float,
    dim_size: int,
    factor: float,
    low: float,
    high: float,
) -> float:
    freq = base ** (-2.0 * half_dim_val / float(dim_size))
    if factor != 1.0:
        inv_freq_extrap = freq
        inv_freq_interp = freq / factor
        high_adj = high + 0.001 if abs(low - high) <= 1e-6 else high
        linear = (float(half_dim_val) - low) / (high_adj - low)
        ramp = min(max(linear, 0.0), 1.0)
        extrap_factor = 1.0 - ramp
        freq = inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor
    return freq


def _create_3d_rotary_embeddings_ref(
    batch_size: int,
    ppf: int,
    pph: int,
    ppw: int,
    head_dim: int,
    device: torch.device,
    *,
    base: float = 10000.0,
    interleave: bool = True,
    factor: float = 1.0,
    low: float = 0.0,
    high: float = 0.0,
    dtype: torch.dtype = torch.bfloat16,
):
    """Vectorized 3D RoPE reference supporting Interleave/NeoX, head_dim 64/128/256, and YaRN."""
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    half_hd = head_dim // 2

    freqs = []
    for i in range(t_dim // 2):
        freqs.append(_compute_adjusted_freq_ref(i, base, t_dim, factor, low, high))
    for i in range(h_dim // 2):
        freqs.append(_compute_adjusted_freq_ref(i, base, h_dim, factor, low, high))
    for i in range(w_dim // 2):
        freqs.append(_compute_adjusted_freq_ref(i, base, w_dim, factor, low, high))
    freq_table = torch.tensor(freqs, dtype=torch.float64, device=device)

    seq_len = ppf * pph * ppw
    tok = torch.arange(seq_len, device=device, dtype=torch.long)
    pos_t = tok // (pph * ppw)
    pos_x = tok % (pph * ppw)
    pos_h = pos_x // ppw
    pos_w = pos_x % ppw
    pos_ids = torch.stack([pos_t, pos_h, pos_w], dim=-1).to(torch.float64)  # [S, 3]

    height_start = t_dim
    width_start = t_dim + h_dim
    half_idx = torch.arange(half_hd, device=device, dtype=torch.long)
    dim_idx = half_idx * 2
    spatial_dim = torch.where(
        dim_idx >= width_start,
        2,
        torch.where(dim_idx >= height_start, 1, 0),
    )

    pos_for_freq = pos_ids[:, spatial_dim]  # [S, half_hd]
    theta = pos_for_freq * freq_table.unsqueeze(0)  # [S, half_hd]
    cos_half = torch.cos(theta)
    sin_half = torch.sin(theta)

    if interleave:
        cos_full = cos_half.repeat_interleave(2, dim=-1)
        sin_full = sin_half.repeat_interleave(2, dim=-1)
    else:
        cos_full = torch.cat([cos_half, cos_half], dim=-1)
        sin_full = torch.cat([sin_half, sin_half], dim=-1)

    cos_out = (
        cos_full.view(1, seq_len, 1, head_dim)
        .expand(batch_size, seq_len, 1, head_dim)
        .to(dtype)
    )
    sin_out = (
        sin_full.view(1, seq_len, 1, head_dim)
        .expand(batch_size, seq_len, 1, head_dim)
        .to(dtype)
    )
    return cos_out, sin_out


def _reference_qk_norm_rope_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    norm_q: nn.RMSNorm,
    norm_k: nn.RMSNorm,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    *,
    interleave: bool = True,
    attention_factor: float = 1.0,
):
    query = norm_q(query).unflatten(2, (num_heads_q, -1))
    key = norm_k(key).unflatten(2, (num_heads_k, -1))
    value = value.unflatten(2, (num_heads_v, -1))

    apply_fn = apply_rotary_emb_interleaved if interleave else apply_rotary_emb_neox
    query = apply_fn(query, freqs_cos, freqs_sin)
    key = apply_fn(key, freqs_cos, freqs_sin)
    if attention_factor != 1.0:
        query = (query.float() * attention_factor).to(query.dtype)
        key = (key.float() * attention_factor).to(key.dtype)
    return query, key, value


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("head_counts", [(1, 1, 1), (15, 5, 5), (24, 8, 8)])
def test_head_dim_and_head_counts_correctness(head_dim, interleave, head_counts):
    """Reference-checked correctness across head_dim 64/128/256 and odd/GQA head counts."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hq, hk, hv = head_counts
    eps = 1e-6
    base = 10000.0
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    batch_size, ppf, pph, ppw = 2, 2, 3, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(7)
    query = torch.randn(batch_size, seq_len, hq * head_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hk * head_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hv * head_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hq * head_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hk * head_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hq * head_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hk * head_dim, device=device))

    freqs_cos, freqs_sin = _create_3d_rotary_embeddings_ref(
        batch_size,
        ppf,
        pph,
        ppw,
        head_dim,
        device,
        base=base,
        interleave=interleave,
        dtype=dtype,
    )
    q_ref, k_ref, v_ref = _reference_qk_norm_rope_gqa(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        hq,
        hk,
        hv,
        freqs_cos,
        freqs_sin,
        interleave=interleave,
    )

    qkv = torch.cat([query, key, value], dim=-1).contiguous()
    q_fused, k_fused, v_fused = fused_qk_rmsnorm_rope(
        qkv,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=hq,
        num_heads_k=hk,
        num_heads_v=hv,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=interleave,
        is_qk_norm=True,
    )

    q_max_diff = (q_fused.float() - q_ref.float()).abs().max().item()
    k_max_diff = (k_fused.float() - k_ref.float()).abs().max().item()
    assert q_max_diff < 0.1, f"Q max diff {q_max_diff} >= 0.1"
    assert k_max_diff < 0.1, f"K max diff {k_max_diff} >= 0.1"
    assert torch.equal(v_fused, v_ref), "V output should be an exact BF16 copy"


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("interleave", [True, False])
def test_yarn_correctness(head_dim, interleave):
    """Reference-checked YaRN (factor != 1.0) correctness across head_dim and RoPE modes."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hq, hk, hv = 15, 5, 5
    eps = 1e-6
    base = 10000.0
    factor, low, high, attention_factor = 2.0, 1.0, 4.0, 1.15
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    batch_size, ppf, pph, ppw = 1, 2, 3, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(17)
    query = torch.randn(batch_size, seq_len, hq * head_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hk * head_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hv * head_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hq * head_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hk * head_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hq * head_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hk * head_dim, device=device))

    freqs_cos, freqs_sin = _create_3d_rotary_embeddings_ref(
        batch_size,
        ppf,
        pph,
        ppw,
        head_dim,
        device,
        base=base,
        interleave=interleave,
        factor=factor,
        low=low,
        high=high,
        dtype=dtype,
    )
    q_ref, k_ref, v_ref = _reference_qk_norm_rope_gqa(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        hq,
        hk,
        hv,
        freqs_cos,
        freqs_sin,
        interleave=interleave,
        attention_factor=attention_factor,
    )

    qkv = torch.cat([query, key, value], dim=-1).contiguous()
    q_fused, k_fused, v_fused = fused_qk_rmsnorm_rope(
        qkv,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=hq,
        num_heads_k=hk,
        num_heads_v=hv,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=interleave,
        factor=factor,
        low=low,
        high=high,
        attention_factor=attention_factor,
        is_qk_norm=True,
    )

    q_max_diff = (q_fused.float() - q_ref.float()).abs().max().item()
    k_max_diff = (k_fused.float() - k_ref.float()).abs().max().item()
    assert q_max_diff < 0.15, f"YaRN Q max diff {q_max_diff} >= 0.15"
    assert k_max_diff < 0.15, f"YaRN K max diff {k_max_diff} >= 0.15"
    assert torch.equal(v_fused, v_ref)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("head_counts", [(15, 5, 5), (24, 8, 8)])
@pytest.mark.parametrize("output_scale", [1.0, 0.5])
def test_fp8_neox_correctness(head_dim, head_counts, output_scale):
    """Reference-checked FP8 E4M3 output with NeoX RoPE across head_dim and odd/GQA heads."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hq, hk, hv = head_counts
    eps = 1e-6
    base = 10000.0
    t_dim, h_dim, w_dim = compute_rope_dims(head_dim)
    batch_size, ppf, pph, ppw = 1, 2, 3, 4
    seq_len = ppf * pph * ppw

    torch.manual_seed(29)
    query = torch.randn(batch_size, seq_len, hq * head_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, seq_len, hk * head_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, seq_len, hv * head_dim, device=device, dtype=dtype)

    norm_q = nn.RMSNorm(hq * head_dim, eps=eps).to(device).to(dtype)
    norm_k = nn.RMSNorm(hk * head_dim, eps=eps).to(device).to(dtype)
    with torch.no_grad():
        norm_q.weight.copy_(1.0 + 0.1 * torch.randn(hq * head_dim, device=device))
        norm_k.weight.copy_(1.0 + 0.1 * torch.randn(hk * head_dim, device=device))

    freqs_cos, freqs_sin = _create_3d_rotary_embeddings_ref(
        batch_size,
        ppf,
        pph,
        ppw,
        head_dim,
        device,
        base=base,
        interleave=False,
        dtype=dtype,
    )
    q_ref, k_ref, v_ref = _reference_qk_norm_rope_gqa(
        query.clone(),
        key.clone(),
        value.clone(),
        norm_q,
        norm_k,
        hq,
        hk,
        hv,
        freqs_cos,
        freqs_sin,
        interleave=False,
    )

    qkv = torch.cat([query, key, value], dim=-1).contiguous()
    q_fp8, k_fp8, v_fp8 = fused_qk_rmsnorm_rope(
        qkv,
        norm_q.weight.contiguous(),
        norm_k.weight.contiguous(),
        ppf=ppf,
        pph=pph,
        ppw=ppw,
        num_frame_channels=t_dim,
        num_height_channels=h_dim,
        num_width_channels=w_dim,
        num_heads_q=hq,
        num_heads_k=hk,
        num_heads_v=hv,
        head_dim=head_dim,
        eps=eps,
        base=base,
        interleave=False,
        is_qk_norm=True,
        output_fp8=True,
        output_quant_scale=output_scale,
        v_quant_scale=output_scale,
    )

    q_ref_fp8 = (q_ref.float() * output_scale).to(torch.float8_e4m3fn)
    k_ref_fp8 = (k_ref.float() * output_scale).to(torch.float8_e4m3fn)
    v_ref_fp8 = (v_ref.float() * output_scale).to(torch.float8_e4m3fn)

    q_diff = (q_fp8.float() - q_ref_fp8.float()).abs().max().item()
    k_diff = (k_fp8.float() - k_ref_fp8.float()).abs().max().item()
    v_diff = (v_fp8.float() - v_ref_fp8.float()).abs().max().item()

    max_allowed = max(0.75 * output_scale, 0.375)
    assert q_diff < max_allowed, f"FP8 NeoX Q diff {q_diff} >= {max_allowed}"
    assert k_diff < max_allowed, f"FP8 NeoX K diff {k_diff} >= {max_allowed}"
    assert v_diff == 0.0, f"FP8 NeoX V diff {v_diff} != 0.0"
