#!/usr/bin/env python3
"""
transformer.py -- a modern decoder-only Transformer in one file, with NO
third-party dependencies.  Only the Python standard library is used.

What is inside
--------------
Architecture (the stack used by 2024-2026 open-weight LLMs such as Llama 3/4,
Qwen3/Qwen3-Next, Gemma 3, gpt-oss, DeepSeek-V2/V3, DeepSeek-V3.2 and Kimi K2):
  * Pre-norm residual blocks with RMSNorm and QK-Norm (per head).
  * Multi-head Latent Attention (MLA, DeepSeek-V2/V3): KV states are stored as a
    small latent c_KV plus a shared decoupled RoPE key.  Attention uses the
    absorbed form (W_UK in the query, W_UV after the weighted sum), so cached
    per-head keys and values are never materialized.
  * Grouped-Query Attention (MHA / GQA / MQA are all the same code).
  * DeepSeek Sparse Attention (DSA, DeepSeek-V3.2): a small lightning indexer
    scores past tokens and each query attends to its top-k selected keys.  The
    indexer is trained by a KL loss to match the main attention distribution.
  * Gated attention output (Qwen3-Next style): sigmoid(W_g x) * attn_output.
  * RoPE with partial rotary dimensions and context scaling: none, linear,
    NTK-aware, or YaRN-style frequency interpolation + attention scaling.
  * Sliding-window attention with optional interleaved global layers
    (for example 5 local layers : 1 global layer).
  * Learned per-head attention sinks (a virtual zero-value token).
  * Optional attention-logit softcapping and final-logit softcapping.
  * SwiGLU feed-forward networks.
  * Sparse Mixture-of-Experts: top-k routing, fine-grained experts, shared
    experts, a load-balancing auxiliary loss, and optional auxiliary-loss-free
    routing bias (DeepSeek-V3: bias changes only top-k selection, not gates).
  * Tied or untied input/output embeddings.

Efficiency methods
------------------
  * FlashAttention-style tiled online softmax: forward attention never builds
    the full T x T score matrix.  Backward recomputes probabilities instead of
    storing them, so memory stays linear in the sequence length.
  * KV cache for incremental decoding.  Cache size per token is
    kv_lora_rank + qk_rope_head_dim values for MLA (plus the small indexer key
    when DSA is on), or 2 * n_kv_heads * head_dim for GQA.
  * Sliding-window layers keep only their window in the cache.
  * DSA limits main attention work per query to dsa_top_k selected tokens.
  * Exact manual backward pass for every component (no autograd framework).
  * Muon optimizer: orthogonalized momentum (Newton-Schulz) for hidden 2-D
    weights, with an AdamW fallback for embeddings, the output head, and 1-D
    parameters.  Recent large models use it for faster convergence.
  * Cautious update masking (optional, on by default in train_model) zeroes
    update directions that point against the gradient.
  * MuonClip-style QK-Clip (optional) bounds peak attention logits after each
    optimizer step.
  * AdamW with decoupled weight decay, warmup + cosine learning-rate schedule,
    and global gradient-norm clipping.

Everything is plain Python lists and floats, so this is a reference-quality,
CPU-friendly implementation.  It is not a replacement for a GPU kernel stack.

Quick start
-----------
    python3 transformer.py demo              # MLA + DSA + gated attention preset
    python3 transformer.py selftest
    python3 transformer.py inspect --preset mla
    python3 transformer.py inspect --preset moe
    python3 transformer.py benchmark
    python3 transformer.py train --corpus-file my_text.txt --steps 300 --save model.pkl
    python3 transformer.py generate --checkpoint model.pkl --prompt "Once " --tokens 120

Use as a library
----------------
    from transformer import TransformerConfig, ModernTransformer
    cfg = TransformerConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4,
                            n_kv_heads=2, qk_norm=True, attention_sink=True)
    model = ModernTransformer(cfg, seed=42)
    logits = model.forward([1, 2, 3, 4])          # [T][vocab_size]
    logits = model.forward([5], cache=cache)      # incremental decode

Scope and limits
----------------
  * One sequence per forward call.  For batches, call forward/backward once per
    sequence, sum gradients, then divide by the batch size (train_model does it).
  * CPU only, dense Python floats.  Use small hidden sizes unless you are patient.
  * The file implements attention-based transformers.  It does not implement
    recurrent linear-attention layers such as Mamba or Gated DeltaNet, or
    multi-stream residual mixing (mHC).
  * Checkpoints are Python pickle files.  Load only checkpoints you trust.
"""

from __future__ import annotations

# Neuro-symbolic extension: this preserves the uploaded CPU/reference architecture.
# New: logic-demo, logic-solve, logic-verify, logic-train-demo.
# Exact proof checks and differentiable Boolean constraints have distinct semantics.
# See README.md for limitations, references, and research evaluation requirements.

import argparse
import copy
import math
import pickle
import random
import sys
import time
from dataclasses import asdict, dataclass, fields
from operator import mul as _mul
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "TransformerConfig",
    "ModernTransformer",
    "KVCache",
    "TransformerBlock",
    "GroupedQueryAttention",
    "MultiHeadLatentAttention",
    "RMSNorm",
    "SwiGLU",
    "MoEFFN",
    "Rope",
    "AdamW",
    "Muon",
    "train_model",
    "generate",
    "sample_next_token",
    "cross_entropy_loss",
    "save_checkpoint",
    "load_checkpoint",
    "make_preset",
]

NEG_INF = float("-inf")


# =============================================================================
# 1. Configuration
# =============================================================================


@dataclass
class TransformerConfig:
    """All shape and algorithm choices for one decoder-only model."""

    # Core shape.
    vocab_size: int = 256
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int | None = None          # None -> d_model // n_heads
    d_ff: int | None = None              # None -> SwiGLU-style 8/3 * d_model
    max_seq_len: int = 128

    # Embeddings / output.
    tie_embeddings: bool = True
    init_std: float = 0.02
    zero_init_residual: bool = False

    # Normalization.
    norm_eps: float = 1e-6
    qk_norm: bool = True

    # Attention architecture.
    attention_type: str = "mla"          # mla | gqa
    attn_output_gate: bool = True        # sigmoid output gate (Qwen3-Next style)
    attention_sink: bool = True
    attn_logit_softcap: float = 0.0      # e.g. 50.0; 0 disables
    final_logit_softcap: float = 0.0     # e.g. 30.0; 0 disables
    sliding_window: int = 0              # 0 disables local attention
    global_attention_every: int = 0      # layer numbers 1, 1+k, ... are global
    attention_block_size: int = 16       # tile size for online-softmax attention
    qk_clip_tau: float = 0.0             # >0 enables QK-Clip after each optimizer step

    # Multi-head Latent Attention (attention_type == "mla").
    q_lora_rank: int | None = None       # None -> d_model // 2; 0 disables query compression
    kv_lora_rank: int | None = None      # None -> d_model // 2
    qk_nope_head_dim: int | None = None  # None -> head_dim
    qk_rope_head_dim: int | None = None  # None -> even part of head_dim // 2
    v_head_dim: int | None = None        # None -> head_dim

    # DeepSeek Sparse Attention (MLA only).
    sparse_attention: str = "none"       # none | dsa
    dsa_top_k: int = 16                  # keys kept per query
    indexer_n_heads: int = 2
    indexer_head_dim: int | None = None  # None -> qk_rope_head_dim
    indexer_loss_coef: float = 1.0

    # Positions.
    rope_theta: float = 10000.0
    rope_scaling: str = "none"           # none | linear | ntk | yarn
    rope_factor: float = 1.0
    rope_original_max_seq_len: int | None = None
    partial_rotary_factor: float = 1.0   # fraction of head_dim that rotates
    rope_beta_fast: float = 32.0         # YaRN only
    rope_beta_slow: float = 1.0          # YaRN only

    # Feed-forward / Mixture of Experts.
    moe_layers: tuple[int, ...] = ()     # empty = dense everywhere; negative = from the end
    n_experts: int = 4
    n_experts_per_tok: int = 2
    n_shared_experts: int = 1
    moe_d_ff: int | None = None          # width of each routed expert
    router_aux_loss_coef: float = 0.01
    router_bias_update_speed: float = 0.0  # >0 enables aux-loss-free bias routing

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.d_model % self.n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads when head_dim is None")
            self.head_dim = self.d_model // self.n_heads
        if self.d_ff is None:
            # Round 8/3 * d_model up to a multiple of 8.
            self.d_ff = max(8, ((8 * self.d_model // 3 + 7) // 8) * 8)
        if self.moe_d_ff is None:
            self.moe_d_ff = max(8, self.d_ff // 2)
        if self.attention_type == "mla":
            if self.qk_nope_head_dim is None:
                self.qk_nope_head_dim = self.head_dim
            if self.v_head_dim is None:
                self.v_head_dim = self.head_dim
            if self.qk_rope_head_dim is None:
                self.qk_rope_head_dim = max(2, ((self.head_dim // 2) // 2) * 2)
            if self.q_lora_rank is None:
                self.q_lora_rank = max(1, self.d_model // 2)
            if self.kv_lora_rank is None:
                self.kv_lora_rank = max(1, self.d_model // 2)
            if self.indexer_head_dim is None:
                self.indexer_head_dim = self.qk_rope_head_dim
        if self.rope_original_max_seq_len is None:
            self.rope_original_max_seq_len = self.max_seq_len
        if isinstance(self.moe_layers, list):
            self.moe_layers = tuple(self.moe_layers)
        self.validate()

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.d_model < 1 or self.n_layers < 1:
            raise ValueError("d_model and n_layers must be >= 1")
        if self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("n_heads and n_kv_heads must be >= 1")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        assert self.head_dim is not None and self.d_ff is not None
        if self.head_dim < 1 or self.d_ff < 1:
            raise ValueError("head_dim and d_ff must be >= 1")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be > 0")
        if self.attention_type not in ("mla", "gqa"):
            raise ValueError("attention_type must be mla or gqa")
        if self.attn_logit_softcap < 0 or self.final_logit_softcap < 0:
            raise ValueError("softcaps must be >= 0")
        if self.qk_clip_tau < 0:
            raise ValueError("qk_clip_tau must be >= 0 (0 disables QK-Clip)")
        if self.sliding_window < 0 or self.global_attention_every < 0:
            raise ValueError("sliding_window and global_attention_every must be >= 0")
        if self.sparse_attention not in ("none", "dsa"):
            raise ValueError("sparse_attention must be none or dsa")
        if self.sparse_attention == "dsa" and self.attention_type != "mla":
            raise ValueError("DeepSeek Sparse Attention needs attention_type='mla'")
        if self.attention_type == "mla":
            assert self.q_lora_rank is not None and self.kv_lora_rank is not None
            assert self.qk_nope_head_dim is not None and self.qk_rope_head_dim is not None
            assert self.v_head_dim is not None and self.indexer_head_dim is not None
            if self.q_lora_rank < 0:
                raise ValueError("q_lora_rank must be >= 0 (0 disables query compression)")
            if self.kv_lora_rank < 1:
                raise ValueError("kv_lora_rank must be >= 1")
            if self.qk_nope_head_dim < 1 or self.v_head_dim < 1:
                raise ValueError("qk_nope_head_dim and v_head_dim must be >= 1")
            if self.qk_rope_head_dim < 2 or self.qk_rope_head_dim % 2 != 0:
                raise ValueError("qk_rope_head_dim must be an even number >= 2")
            if self.sparse_attention == "dsa":
                if self.indexer_n_heads < 1 or self.dsa_top_k < 1:
                    raise ValueError("DSA needs indexer_n_heads >= 1 and dsa_top_k >= 1")
                if self.indexer_head_dim < self.rotary_dim:
                    raise ValueError("indexer_head_dim must be >= qk_rope_head_dim")
                if self.indexer_loss_coef < 0:
                    raise ValueError("indexer_loss_coef must be >= 0")
        if self.sliding_window == 1:
            raise ValueError("sliding_window=1 is degenerate; use 0 or >= 2")
        if self.attention_block_size < 1:
            raise ValueError("attention_block_size must be >= 1")
        if self.rope_scaling not in ("none", "linear", "ntk", "yarn"):
            raise ValueError("rope_scaling must be none, linear, ntk, or yarn")
        if self.rope_factor < 1.0:
            raise ValueError("rope_factor must be >= 1.0")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        if self.rotary_dim < 2:
            raise ValueError("partial_rotary_factor gives fewer than 2 rotary dims")
        if self.rope_scaling == "ntk" and self.rotary_dim <= 2:
            raise ValueError("NTK-aware scaling needs rotary_dim > 2")
        if self.rope_scaling == "yarn" and self.rope_original_max_seq_len < 2:
            raise ValueError("rope_original_max_seq_len must be >= 2 for YaRN")
        if self.moe_layers:
            if self.n_experts < 2:
                raise ValueError("MoE needs n_experts >= 2")
            if not (1 <= self.n_experts_per_tok <= self.n_experts):
                raise ValueError("n_experts_per_tok must be in [1, n_experts]")
            for idx in self.moe_layers:
                if idx < 0:
                    idx += self.n_layers
                if not (0 <= idx < self.n_layers):
                    raise ValueError(f"bad MoE layer index in {self.moe_layers}")
            self.moe_layers = tuple(sorted({i if i >= 0 else i + self.n_layers for i in self.moe_layers}))
        if self.n_shared_experts < 0:
            raise ValueError("n_shared_experts must be >= 0")
        if self.router_aux_loss_coef < 0:
            raise ValueError("router_aux_loss_coef must be >= 0")
        if self.router_bias_update_speed < 0:
            raise ValueError("router_bias_update_speed must be >= 0")
        if self.init_std <= 0:
            raise ValueError("init_std must be > 0")
        if self.moe_d_ff is None or self.moe_d_ff < 1:
            raise ValueError("moe_d_ff must be >= 1")

    @property
    def rotary_dim(self) -> int:
        if self.attention_type == "mla":
            assert self.qk_rope_head_dim is not None
            return self.qk_rope_head_dim
        assert self.head_dim is not None
        rd = int(self.head_dim * self.partial_rotary_factor)
        if rd % 2 == 1:
            rd -= 1
        return rd

    def layer_is_moe(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layers

    def layer_window(self, layer_idx: int) -> int:
        """Return the attention window for a layer; 0 means full context."""
        if self.sliding_window <= 0:
            return 0
        if self.global_attention_every > 0 and (layer_idx + 1) % self.global_attention_every == 0:
            return 0
        return self.sliding_window

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformerConfig":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


def make_preset(name: str) -> TransformerConfig:
    """Return a small, runnable configuration for a named demonstration."""
    name = name.lower()
    if name == "mla":
        # DeepSeek-V3 / V3.2-style stack: MLA with absorbed decode, sparse
        # top-k attention from a lightning indexer, gated attention output, and
        # auxiliary-loss-free MoE routing.  Small enough for a quick CPU demo.
        return TransformerConfig(
            vocab_size=256,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ff=64,
            max_seq_len=96,
            attention_type="mla",
            attn_output_gate=True,
            qk_norm=True,
            attention_sink=True,
            final_logit_softcap=15.0,
            sliding_window=16,
            global_attention_every=2,
            attention_block_size=8,
            qk_clip_tau=100.0,
            rope_scaling="none",
            q_lora_rank=16,
            kv_lora_rank=16,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            v_head_dim=8,
            sparse_attention="dsa",
            dsa_top_k=10,
            indexer_n_heads=2,
            indexer_head_dim=4,
            indexer_loss_coef=0.5,
            moe_layers=(1,),
            n_experts=4,
            n_experts_per_tok=2,
            n_shared_experts=1,
            moe_d_ff=16,
            router_aux_loss_coef=0.0,
            router_bias_update_speed=0.002,
            tie_embeddings=True,
        )

    if name == "tiny":
        # A miniature Qwen3-style stack: GQA, QK-Norm, gated attention, RoPE,
        # sinks, one local layer, one global layer, and one MoE layer.
        return TransformerConfig(
            vocab_size=256,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ff=64,
            max_seq_len=96,
            attention_type="gqa",
            attn_output_gate=True,
            qk_norm=True,
            attention_sink=True,
            final_logit_softcap=15.0,
            sliding_window=16,
            global_attention_every=2,
            attention_block_size=8,
            rope_scaling="none",
            moe_layers=(1,),
            n_experts=4,
            n_experts_per_tok=2,
            n_shared_experts=1,
            moe_d_ff=16,
            router_aux_loss_coef=0.02,
            tie_embeddings=True,
        )

    if name == "moe":
        # Alternating dense/MoE layers, like Llama 4 Maverick's placement.
        return TransformerConfig(
            vocab_size=512,
            d_model=128,
            n_layers=4,
            n_heads=8,
            n_kv_heads=2,
            head_dim=16,
            d_ff=256,
            max_seq_len=256,
            attention_type="gqa",
            attn_output_gate=True,
            qk_norm=True,
            attention_sink=True,
            sliding_window=32,
            global_attention_every=2,
            moe_layers=(1, 3),
            n_experts=8,
            n_experts_per_tok=2,
            n_shared_experts=1,
            moe_d_ff=64,
            router_aux_loss_coef=0.01,
            final_logit_softcap=30.0,
            tie_embeddings=True,
        )
    if name == "long":
        # Long-context configuration: partial RoPE + YaRN-style scaling,
        # local:global attention at 3:1, and MQA (one KV head).
        return TransformerConfig(
            vocab_size=512,
            d_model=128,
            n_layers=4,
            n_heads=8,
            n_kv_heads=1,
            head_dim=16,
            d_ff=256,
            max_seq_len=8192,
            attention_type="gqa",
            attn_output_gate=True,
            qk_norm=True,
            attention_sink=True,
            sliding_window=128,
            global_attention_every=4,
            attention_block_size=32,
            rope_theta=10000.0,
            rope_scaling="yarn",
            rope_factor=8.0,
            rope_original_max_seq_len=1024,
            partial_rotary_factor=0.5,
            moe_layers=(),
            tie_embeddings=True,
        )
    if name == "dense":
        return TransformerConfig(
            vocab_size=512,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ff=128,
            max_seq_len=128,
            attention_type="gqa",
            attn_output_gate=True,
            qk_norm=True,
            attention_sink=True,
            tie_embeddings=True,
        )
    raise ValueError(f"unknown preset {name!r}; choose mla, tiny, moe, long, or dense")


# =============================================================================
# 2. Parameters, math helpers, and layers
# =============================================================================


class Parameter:
    """A nested-list tensor with a gradient and an optimizer flag."""

    __slots__ = ("data", "grad", "name", "decay")

    def __init__(self, data: Any, name: str, decay: bool = True) -> None:
        self.data = data
        self.grad = _zeros_like(data)
        self.name = name
        self.decay = decay

    def zero_grad(self) -> None:
        self.grad = _zeros_like(self.data)


def _zeros_like(x: Any) -> Any:
    if isinstance(x, list):
        if x and isinstance(x[0], list):
            return [[0.0] * len(row) for row in x]
        return [0.0] * len(x)
    return 0.0


def _randn_matrix(rng: random.Random, rows: int, cols: int, std: float) -> list[list[float]]:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _silu_grad(x: float) -> float:
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _softmax(row: Sequence[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    inv = 1.0 / sum(exps)
    return [v * inv for v in exps]


def _to_heads(flat: list[list[float]], n_tokens: int, n_heads: int, head_dim: int) -> list[list[list[float]]]:
    """[T][H*D] -> [T][H][D] without sharing the inner lists."""
    return [
        [flat[t][h * head_dim:(h + 1) * head_dim] for h in range(n_heads)]
        for t in range(n_tokens)
    ]


def _from_heads(heads: list[list[list[float]]]) -> list[list[float]]:
    """[T][H][D] -> [T][H*D]."""
    out: list[list[float]] = []
    for token in heads:
        row: list[float] = []
        for vec in token:
            row.extend(vec)
        out.append(row)
    return out


def _flatten_head_vectors(heads: list[list[list[float]]]) -> list[list[float]]:
    return [vec for token in heads for vec in token]


def _scale_matrix(matrix: list[list[float]], factor: float) -> None:
    """Multiply every scalar in a 2-D matrix in place."""
    for row in matrix:
        for j in range(len(row)):
            row[j] *= factor


def _unflatten_head_vectors(rows: list[list[float]], n_tokens: int, n_heads: int) -> list[list[list[float]]]:
    return [[rows[t * n_heads + h] for h in range(n_heads)] for t in range(n_tokens)]


class Linear:
    """y = x @ W.T, with no bias (modern LLM projections are usually bias-free)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: random.Random,
        std: float,
        name: str,
        decay: bool = True,
        zero_init: bool = False,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        if zero_init:
            data = [[0.0] * in_features for _ in range(out_features)]
        else:
            data = _randn_matrix(rng, out_features, in_features, std)
        self.weight = Parameter(data, f"{name}.weight", decay=decay)
        self._x: list[list[float]] | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, x: list[list[float]]) -> list[list[float]]:
        self._x = x
        W = self.weight.data
        n, d_in, d_out = len(x), self.in_features, self.out_features
        if d_out >= 48:
            # sum(map(mul, ...)) moves the inner loop into C and is faster for
            # the wider projections.
            y: list[list[float]] = []
            for t in range(n):
                xr = x[t]
                y.append([sum(map(_mul, wrow, xr)) for wrow in W])
            return y
        y = [[0.0] * d_out for _ in range(n)]
        for t in range(n):
            xr = x[t]
            yr = y[t]
            for j in range(d_out):
                wrow = W[j]
                s = 0.0
                for i in range(d_in):
                    s += wrow[i] * xr[i]
                yr[j] = s
        return y

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._x is None:
            raise RuntimeError("Linear.backward called before forward")
        x = self._x
        W = self.weight.data
        dW = self.weight.grad
        n, d_in, d_out = len(x), self.in_features, self.out_features
        gx: list[list[float]] = []
        for t in range(n):
            xr = x[t]
            gr = gy[t]
            gxr = [0.0] * d_in
            for j in range(d_out):
                g = gr[j]
                if g == 0.0:
                    continue
                wrow = W[j]
                # List comprehensions over zip() are faster than indexed loops
                # for the rank-1 updates of dW and gx.
                dW[j] = [a + g * b for a, b in zip(dW[j], xr)]
                gxr = [a + g * b for a, b in zip(gxr, wrow)]
            gx.append(gxr)
        return gx


class RMSNorm:
    """Root-mean-square layer normalization with an optional learned scale."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        name: str = "norm",
        affine: bool = True,
    ) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = Parameter([1.0] * dim, f"{name}.weight", decay=False) if affine else None
        self._x: list[list[float]] | None = None
        self._inv: list[float] | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight] if self.weight is not None else []

    def forward(self, x: list[list[float]]) -> list[list[float]]:
        self._x = x
        d = self.dim
        eps = self.eps
        w = self.weight.data if self.weight is not None else None
        invs: list[float] = []
        out: list[list[float]] = []
        for row in x:
            s = 0.0
            for v in row:
                s += v * v
            inv = 1.0 / math.sqrt(s / d + eps)
            invs.append(inv)
            if w is None:
                out.append([v * inv for v in row])
            else:
                out.append([row[i] * inv * w[i] for i in range(d)])
        self._inv = invs
        return out

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._x is None or self._inv is None:
            raise RuntimeError("RMSNorm.backward called before forward")
        x = self._x
        invs = self._inv
        d = self.dim
        gx: list[list[float]] = []
        if self.weight is not None:
            w = self.weight.data
            gw = self.weight.grad
            for t, row in enumerate(x):
                inv = invs[t]
                gr = gy[t]
                xhat = [v * inv for v in row]
                dot_gwx = 0.0
                for i in range(d):
                    gxw = gr[i] * xhat[i]
                    gw[i] += gxw
                    dot_gwx += gr[i] * w[i] * xhat[i]
                mean = dot_gwx / d
                gx.append([inv * (gr[i] * w[i] - xhat[i] * mean) for i in range(d)])
        else:
            for t, row in enumerate(x):
                inv = invs[t]
                gr = gy[t]
                xhat = [v * inv for v in row]
                mean = 0.0
                for i in range(d):
                    mean += gr[i] * xhat[i]
                mean /= d
                gx.append([inv * (gr[i] - xhat[i] * mean) for i in range(d)])
        return gx


# -----------------------------------------------------------------------------
# Rotary position embeddings
# -----------------------------------------------------------------------------


class Rope:
    """Rotary position embeddings with optional partial rotation and scaling."""

    def __init__(self, cfg: TransformerConfig) -> None:
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        self.pairs = self.rotary_dim // 2
        self.base = cfg.rope_theta
        self.scaling = cfg.rope_scaling
        self.factor = cfg.rope_factor
        self.scale = 1.0
        rd = self.rotary_dim
        base = self.base

        if self.scaling == "none":
            inv_freq = [base ** (-2.0 * i / rd) for i in range(self.pairs)]
        elif self.scaling == "linear":
            inv_freq = [base ** (-2.0 * i / rd) / self.factor for i in range(self.pairs)]
        elif self.scaling == "ntk":
            base_eff = base * (self.factor ** (rd / (rd - 2)))
            inv_freq = [base_eff ** (-2.0 * i / rd) for i in range(self.pairs)]
        elif self.scaling == "yarn":
            inv_freq, self.scale = self._yarn_inv_freq(cfg)
        else:  # validated earlier
            raise ValueError(f"unknown rope_scaling {self.scaling!r}")

        self.inv_freq = inv_freq
        self._cos: list[list[float]] = []
        self._sin: list[list[float]] = []
        self._ensure(cfg.max_seq_len)

    def _yarn_inv_freq(self, cfg: TransformerConfig) -> tuple[list[float], float]:
        """YaRN-style interpolation of low frequencies and extrapolation of high ones.

        Implements the correction-range ramp used by the YaRN / Transformers
        rope_scaling="yarn" recipe.  An attention factor of
        0.1 * ln(factor) + 1 scales the rotary cosine/sine tables.
        """
        rd = self.rotary_dim
        pairs = self.pairs
        base = self.base
        factor = self.factor
        max_pos = cfg.rope_original_max_seq_len or cfg.max_seq_len
        beta_fast = cfg.rope_beta_fast
        beta_slow = cfg.rope_beta_slow
        if beta_fast <= beta_slow or beta_slow <= 0:
            raise ValueError("YaRN needs rope_beta_fast > rope_beta_slow > 0")

        def correction_dim(num_rotations: float) -> float:
            return (rd * math.log(max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))

        low = math.floor(correction_dim(beta_fast))
        high = math.ceil(correction_dim(beta_slow))
        low = max(0, min(low, pairs - 1))
        high = max(0, min(high, pairs - 1))

        base_inv = [base ** (-2.0 * i / rd) for i in range(pairs)]
        interpolated = [v / factor for v in base_inv]
        out: list[float] = []
        for i in range(pairs):
            if high == low:
                ramp = 1.0 if i > low else 0.0
            else:
                ramp = (i - low) / (high - low)
                ramp = min(1.0, max(0.0, ramp))
            out.append(interpolated[i] * ramp + base_inv[i] * (1.0 - ramp))
        attention_factor = 0.1 * math.log(factor) + 1.0
        return out, attention_factor

    def _ensure(self, max_pos: int) -> None:
        while len(self._cos) <= max_pos:
            pos = len(self._cos)
            cs: list[float] = []
            sn: list[float] = []
            for freq in self.inv_freq:
                angle = pos * freq
                cs.append(math.cos(angle) * self.scale)
                sn.append(math.sin(angle) * self.scale)
            self._cos.append(cs)
            self._sin.append(sn)

    def apply_heads(
        self, x: list[list[list[float]]], positions: Sequence[int]
    ) -> list[list[list[float]]]:
        """Rotate the first rotary_dim values of every head at every position."""
        self._ensure(max(positions) if positions else 0)
        pairs = self.pairs
        out: list[list[list[float]]] = []
        for t, token in enumerate(x):
            c = self._cos[positions[t]]
            s = self._sin[positions[t]]
            new_token: list[list[float]] = []
            for vec in token:
                nv = vec[:]
                # Dimensions >= rotary_dim stay untouched (partial rotation).
                for j in range(pairs):
                    a = vec[2 * j]
                    b = vec[2 * j + 1]
                    cj = c[j]
                    sj = s[j]
                    nv[2 * j] = a * cj - b * sj
                    nv[2 * j + 1] = a * sj + b * cj
                new_token.append(nv)
            out.append(new_token)
        return out

    def backward_heads(
        self, gy: list[list[list[float]]], positions: Sequence[int]
    ) -> list[list[list[float]]]:
        """Transpose of apply_heads: rotate by the negative angle."""
        self._ensure(max(positions) if positions else 0)
        pairs = self.pairs
        out: list[list[list[float]]] = []
        for t, token in enumerate(gy):
            c = self._cos[positions[t]]
            s = self._sin[positions[t]]
            new_token: list[list[float]] = []
            for gvec in token:
                gv = gvec[:]
                for j in range(pairs):
                    ga = gvec[2 * j]
                    gb = gvec[2 * j + 1]
                    cj = c[j]
                    sj = s[j]
                    gv[2 * j] = ga * cj + gb * sj
                    gv[2 * j + 1] = -ga * sj + gb * cj
                new_token.append(gv)
            out.append(new_token)
        return out


# -----------------------------------------------------------------------------
# Grouped-query attention with tiled online softmax and a KV cache
# -----------------------------------------------------------------------------


class KVCache:
    """Per-layer key/value cache for incremental decoding."""

    def __init__(self, n_layers: int) -> None:
        self.layers: list[dict[str, Any]] = [self._new_layer() for _ in range(n_layers)]
        self.pos: int = 0

    @staticmethod
    def _new_layer() -> dict[str, Any]:
        return {
            "keys": [],          # GQA: [T][n_kv_heads][head_dim], post-RoPE
            "values": [],        # GQA: [T][n_kv_heads][head_dim]
            "latent": [],        # MLA: [T][kv_lora_rank], normalized c_KV
            "rope_keys": [],     # MLA: [T][1][qk_rope_head_dim], post-RoPE
            "indexer_keys": [],  # DSA: [T][1][indexer_head_dim], post-RoPE
            "start": 0,
        }

    def reset(self) -> None:
        for i in range(len(self.layers)):
            self.layers[i] = self._new_layer()
        self.pos = 0

    def n_elements(self) -> int:
        """Count every scalar held in the cache (all layers and heads)."""
        def count(x: Any) -> int:
            if isinstance(x, list):
                return sum(count(v) for v in x)
            return 1

        total = 0
        for layer in self.layers:
            for key in ("keys", "values", "latent", "rope_keys", "indexer_keys"):
                total += count(layer[key])
        return total


class GroupedQueryAttention:
    """Causal GQA with RoPE, QK-Norm, sinks, sliding window, softcap, and cache."""

    def __init__(
        self,
        cfg: TransformerConfig,
        layer_idx: int,
        rng: random.Random,
        rope: Rope,
    ) -> None:
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.group = self.n_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.window = cfg.layer_window(layer_idx)
        self.softcap = cfg.attn_logit_softcap
        self.block_size = cfg.attention_block_size
        self.track_qk = cfg.qk_clip_tau > 0.0
        self.max_logits = [0.0] * self.n_heads
        self.rope = rope
        prefix = f"layers.{layer_idx}.attn"

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layers)
        self.wq = Linear(cfg.d_model, q_dim, rng, cfg.init_std, f"{prefix}.wq")
        self.wk = Linear(cfg.d_model, kv_dim, rng, cfg.init_std, f"{prefix}.wk")
        self.wv = Linear(cfg.d_model, kv_dim, rng, cfg.init_std, f"{prefix}.wv")
        self.wo = Linear(
            q_dim,
            cfg.d_model,
            rng,
            resid_std,
            f"{prefix}.wo",
            zero_init=cfg.zero_init_residual,
        )
        # Qwen3-Next-style output gate: sigmoid(W_g x) applied per output unit.
        self.w_gate = (
            Linear(cfg.d_model, q_dim, rng, cfg.init_std, f"{prefix}.w_gate")
            if cfg.attn_output_gate
            else None
        )
        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps, f"{prefix}.q_norm") if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps, f"{prefix}.k_norm") if cfg.qk_norm else None
        self.sinks = (
            Parameter([0.0] * self.n_heads, f"{prefix}.sinks", decay=False)
            if cfg.attention_sink
            else None
        )
        self._ctx: dict[str, Any] | None = None

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        out.extend(self.wq.parameters())
        out.extend(self.wk.parameters())
        out.extend(self.wv.parameters())
        out.extend(self.wo.parameters())
        if self.w_gate is not None:
            out.extend(self.w_gate.parameters())
        if self.q_norm is not None:
            out.extend(self.q_norm.parameters())
        if self.k_norm is not None:
            out.extend(self.k_norm.parameters())
        if self.sinks is not None:
            out.append(self.sinks)
        return out

    def clip_qk(self, tau: float) -> bool:
        """MuonClip-style QK-Clip: scale Q/K projections so peak logit <= tau.

        Layer-wise scaling keeps every head in the layer proportional.  For
        GQA this acts on wq and wk; QK-Norm after those projections would undo
        the scaling, so it is mainly useful with qk_norm=False.
        """
        peak = max(self.max_logits) if self.max_logits else 0.0
        self.max_logits = [0.0] * self.n_heads
        if tau <= 0.0 or peak <= tau:
            return False
        factor = math.sqrt(tau / peak)
        _scale_matrix(self.wq.weight.data, factor)
        _scale_matrix(self.wk.weight.data, factor)
        return True

    def forward(
        self,
        x: list[list[float]],
        positions: Sequence[int],
        cache: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        n_tokens = len(x)
        H, KH, D = self.n_heads, self.n_kv_heads, self.head_dim
        group = self.group
        scale = self.scale
        cap = self.softcap
        block = self.block_size

        qf = self.wq.forward(x)
        kf = self.wk.forward(x)
        vf = self.wv.forward(x)
        q = _to_heads(qf, n_tokens, H, D)
        k = _to_heads(kf, n_tokens, KH, D)
        v = _to_heads(vf, n_tokens, KH, D)

        if self.q_norm is not None:
            q_rows = self.q_norm.forward(_flatten_head_vectors(q))
            q = _unflatten_head_vectors(q_rows, n_tokens, H)
        if self.k_norm is not None:
            k_rows = self.k_norm.forward(_flatten_head_vectors(k))
            k = _unflatten_head_vectors(k_rows, n_tokens, KH)

        q = self.rope.apply_heads(q, positions)
        k = self.rope.apply_heads(k, positions)

        # Build the key/value sequence this forward pass attends over.
        if cache is not None:
            past_k = cache["keys"]
            past_v = cache["values"]
            past_len = len(past_k)
            base = cache["start"] if past_len else positions[0]
            k_all = past_k + k
            v_all = past_v + v
        else:
            past_len = 0
            base = positions[0]
            k_all = k
            v_all = v
        total_len = len(k_all)

        ranges: list[tuple[int, int]] = []
        for pos in positions:
            lo = max(0, pos - self.window + 1 - base) if self.window else 0
            hi = min(total_len - 1, pos - base)
            if lo > hi:  # empty range
                lo = hi + 1
            ranges.append((lo, hi))

        sink_data = self.sinks.data if self.sinks is not None else None
        layer_max = [0.0] * H
        out: list[list[list[float]]] = [[[0.0] * D for _ in range(H)] for _ in range(n_tokens)]
        ms = [[0.0] * H for _ in range(n_tokens)]
        ls = [[1.0] * H for _ in range(n_tokens)]

        for i in range(n_tokens):
            lo, hi = ranges[i]
            for h in range(H):
                qh = q[i][h]
                kh = h // group
                if sink_data is not None:
                    m = sink_data[h]
                    l = 1.0
                else:
                    m = NEG_INF
                    l = 0.0
                acc = [0.0] * D

                if lo <= hi:
                    j = lo
                    while j <= hi:
                        j_end = min(hi + 1, j + block)
                        scores: list[float] = []
                        for jj in range(j, j_end):
                            raw = scale * _dot(qh, k_all[jj][kh])
                            if self.track_qk and raw > layer_max[h]:
                                layer_max[h] = raw
                            s = raw
                            if cap > 0.0:
                                s = cap * math.tanh(s / cap)
                            scores.append(s)
                        new_m = max(m, max(scores))
                        alpha = math.exp(m - new_m)
                        if alpha != 1.0:
                            for d in range(D):
                                acc[d] *= alpha
                        l *= alpha
                        for off, s in enumerate(scores):
                            w = math.exp(s - new_m)
                            l += w
                            vv = v_all[j + off][kh]
                            for d in range(D):
                                acc[d] += w * vv[d]
                        m = new_m
                        j = j_end

                if l > 0.0 and m != NEG_INF:
                    inv_l = 1.0 / l
                    out[i][h] = [acc[d] * inv_l for d in range(D)]
                ms[i][h] = m
                ls[i][h] = l

        if self.track_qk and cache is None:
            for h in range(H):
                if layer_max[h] > self.max_logits[h]:
                    self.max_logits[h] = layer_max[h]

        flat_out = _from_heads(out)
        gate_pre = gate_sig = gated = None
        if self.w_gate is not None:
            gate_pre = self.w_gate.forward(x)
            gate_sig = [[_sigmoid(v) for v in row] for row in gate_pre]
            gated = [[flat_out[t][d] * gate_sig[t][d] for d in range(len(flat_out[t]))] for t in range(n_tokens)]
            y = self.wo.forward(gated)
        else:
            y = self.wo.forward(flat_out)

        self._ctx = {
            "positions": positions,
            "q": q,
            "k_all": k_all,
            "v_all": v_all,
            "out": out,
            "ms": ms,
            "ls": ls,
            "ranges": ranges,
            "past_len": past_len,
            "n_tokens": n_tokens,
            "flat_out": flat_out,
            "gate_pre": gate_pre,
            "gate_sig": gate_sig,
            "gated": gated,
        }

        if cache is not None:
            new_keys = k_all
            new_values = v_all
            new_start = base
            if self.window and len(new_keys) > self.window:
                drop = len(new_keys) - self.window
                new_keys = new_keys[drop:]
                new_values = new_values[drop:]
                new_start += drop
            cache["keys"] = new_keys
            cache["values"] = new_values
            cache["start"] = new_start

        return y

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._ctx is None:
            raise RuntimeError("GroupedQueryAttention.backward called before forward")
        ctx = self._ctx
        n_tokens = ctx["n_tokens"]
        H, KH, D = self.n_heads, self.n_kv_heads, self.head_dim
        group = self.group
        scale = self.scale
        cap = self.softcap

        gx_gate = None
        if self.w_gate is not None:
            gate_pre = ctx["gate_pre"]
            gate_sig = ctx["gate_sig"]
            flat_out = ctx["flat_out"]
            gated = ctx["gated"]
            go_gated = self.wo.backward(gy)
            d_pre = len(flat_out[0])
            g_gate: list[list[float]] = []
            go_flat: list[list[float]] = []
            for t in range(n_tokens):
                gsrow = gate_sig[t]
                gog = go_gated[t]
                fo = flat_out[t]
                g_pre_row = [0.0] * d_pre
                g_flat_row = [0.0] * d_pre
                for d in range(d_pre):
                    s = gsrow[d]
                    g_flat_row[d] = gog[d] * s
                    g_pre_row[d] = gog[d] * fo[d] * s * (1.0 - s)
                g_gate.append(g_pre_row)
                go_flat.append(g_flat_row)
            gx_gate = self.w_gate.backward(g_gate)
        else:
            go_flat = self.wo.backward(gy)
        go = _to_heads(go_flat, n_tokens, H, D)

        q = ctx["q"]
        k_all = ctx["k_all"]
        v_all = ctx["v_all"]
        out = ctx["out"]
        ms = ctx["ms"]
        ls = ctx["ls"]
        ranges = ctx["ranges"]
        past_len = ctx["past_len"]

        dq = [[[0.0] * D for _ in range(H)] for _ in range(n_tokens)]
        dk_new = [[[0.0] * D for _ in range(KH)] for _ in range(n_tokens)]
        dv_new = [[[0.0] * D for _ in range(KH)] for _ in range(n_tokens)]

        for i in range(n_tokens):
            lo, hi = ranges[i]
            for h in range(H):
                gO = go[i][h]
                Dg = _dot(gO, out[i][h])
                m = ms[i][h]
                l = ls[i][h]
                qh = q[i][h]
                kh = h // group
                dqh = dq[i][h]

                if self.sinks is not None and l > 0.0:
                    p_sink = math.exp(self.sinks.data[h] - m) / l
                    self.sinks.grad[h] -= p_sink * Dg

                for j in range(lo, hi + 1):
                    kval = k_all[j][kh]
                    vval = v_all[j][kh]
                    pre = scale * _dot(qh, kval)
                    if cap > 0.0:
                        th = math.tanh(pre / cap)
                        s = cap * th
                        dcap = 1.0 - th * th
                    else:
                        s = pre
                        dcap = 1.0
                    p = math.exp(s - m) / l
                    ds_pre = p * (_dot(gO, vval) - Dg)
                    if cap > 0.0:
                        ds_pre *= dcap
                    coef = ds_pre * scale
                    for d in range(D):
                        dqh[d] += coef * kval[d]
                    if j >= past_len:
                        gi = j - past_len
                        dvrow = dv_new[gi][kh]
                        for d in range(D):
                            dvrow[d] += p * gO[d]
                        dkrow = dk_new[gi][kh]
                        for d in range(D):
                            dkrow[d] += coef * qh[d]

        positions = ctx["positions"]

        # Reverse the query-side transforms: RoPE -> QK-Norm -> Wq.
        dq_rope = self.rope.backward_heads(dq, positions)
        if self.q_norm is not None:
            rows = self.q_norm.backward(_flatten_head_vectors(dq_rope))
            dq_pre = _from_heads(_unflatten_head_vectors(rows, n_tokens, H))
        else:
            dq_pre = _from_heads(dq_rope)

        # Reverse the key-side transforms for the new keys only.
        dk_rope = self.rope.backward_heads(dk_new, positions)
        if self.k_norm is not None:
            rows = self.k_norm.backward(_flatten_head_vectors(dk_rope))
            dk_pre = _from_heads(_unflatten_head_vectors(rows, n_tokens, KH))
        else:
            dk_pre = _from_heads(dk_rope)

        dv_pre = _from_heads(dv_new)

        gxq = self.wq.backward(dq_pre)
        gxk = self.wk.backward(dk_pre)
        gxv = self.wv.backward(dv_pre)
        if gx_gate is not None:
            gx = [
                [gxq[t][d] + gxk[t][d] + gxv[t][d] + gx_gate[t][d] for d in range(self.cfg.d_model)]
                for t in range(n_tokens)
            ]
        else:
            gx = [[gxq[t][d] + gxk[t][d] + gxv[t][d] for d in range(self.cfg.d_model)] for t in range(n_tokens)]
        return gx


# -----------------------------------------------------------------------------
# Multi-head Latent Attention (DeepSeek-V2/V3), optional DSA (DeepSeek-V3.2)
# -----------------------------------------------------------------------------


class MultiHeadLatentAttention:
    """Causal MLA with absorbed decode, gated output, and optional DSA sparsity.

    For token t:
        c_Q  = W_DQ x_t                  (optional low-rank query latent)
        q^C  = W_UQ c_Q                  (content query, per head)
        q^R  = RoPE(W_QR c_Q)            (decoupled rotary query, per head)
        c_KV = Norm(W_DKV x_t)           (the only token-level KV latent)
        k^R  = RoPE(W_KR x_t)            (one shared rotary key per token)

    Attention is computed in absorbed form.  W_UK is applied to q^C to produce
    a query in latent space (rank kv_lora_rank).  The softmax-weighted sum of
    cached latents is then mapped by W_UV.  So the cache stores only c_KV plus
    k^R, never per-head keys or values.

    With sparse_attention == "dsa", a lightning indexer (ReLU of small
    multi-head query/key dots, weighted per head) scores past tokens and each
    query attends only to its top-k keys.  The indexer is detached from the
    language-model loss and trained with a KL loss to match the main attention
    distribution, as in DeepSeek-V3.2.
    """

    def __init__(
        self,
        cfg: TransformerConfig,
        layer_idx: int,
        rng: random.Random,
        rope: Rope,
    ) -> None:
        assert cfg.q_lora_rank is not None and cfg.kv_lora_rank is not None
        assert cfg.qk_nope_head_dim is not None and cfg.qk_rope_head_dim is not None
        assert cfg.v_head_dim is not None and cfg.indexer_head_dim is not None
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.nope = cfg.qk_nope_head_dim
        self.v_dim = cfg.v_head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.q_rank = cfg.q_lora_rank
        self.kv_rank = cfg.kv_lora_rank
        self.scale = 1.0 / math.sqrt(self.nope + self.rope_dim)
        self.window = cfg.layer_window(layer_idx)
        self.softcap = cfg.attn_logit_softcap
        self.block_size = cfg.attention_block_size
        self.track_qk = cfg.qk_clip_tau > 0.0
        self.max_logits = [0.0] * self.n_heads
        self.rope = rope
        prefix = f"layers.{layer_idx}.attn"
        D = cfg.d_model
        resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layers)

        # Query path.  q_lora_rank == 0 skips the down-projection and its norm.
        if self.q_rank > 0:
            self.w_dq = Linear(D, self.q_rank, rng, cfg.init_std, f"{prefix}.w_dq")
            self.q_norm = (
                RMSNorm(self.q_rank, cfg.norm_eps, f"{prefix}.q_norm") if cfg.qk_norm else None
            )
            q_in = self.q_rank
        else:
            self.w_dq = None
            self.q_norm = None
            q_in = D
        self.w_uq = Linear(q_in, self.n_heads * self.nope, rng, cfg.init_std, f"{prefix}.w_uq")
        self.w_qr = Linear(q_in, self.n_heads * self.rope_dim, rng, cfg.init_std, f"{prefix}.w_qr")

        # KV latent path.  w_uk and w_uv are used only through absorption.
        self.w_dkv = Linear(D, self.kv_rank, rng, cfg.init_std, f"{prefix}.w_dkv")
        self.kv_norm = (
            RMSNorm(self.kv_rank, cfg.norm_eps, f"{prefix}.kv_norm") if cfg.qk_norm else None
        )
        self.w_uk = Linear(self.kv_rank, self.n_heads * self.nope, rng, cfg.init_std, f"{prefix}.w_uk")
        self.w_uv = Linear(self.kv_rank, self.n_heads * self.v_dim, rng, cfg.init_std, f"{prefix}.w_uv")
        self.w_kr = Linear(D, self.rope_dim, rng, cfg.init_std, f"{prefix}.w_kr")
        self.wo = Linear(
            self.n_heads * self.v_dim,
            D,
            rng,
            resid_std,
            f"{prefix}.wo",
            zero_init=cfg.zero_init_residual,
        )
        self.w_gate = (
            Linear(D, self.n_heads * self.v_dim, rng, cfg.init_std, f"{prefix}.w_gate")
            if cfg.attn_output_gate
            else None
        )
        self.sinks = (
            Parameter([0.0] * self.n_heads, f"{prefix}.sinks", decay=False)
            if cfg.attention_sink
            else None
        )

        # DeepSeek Sparse Attention: lightning indexer.
        self.sparse = cfg.sparse_attention == "dsa"
        if self.sparse:
            self.dsa_k = cfg.dsa_top_k
            self.idx_heads = cfg.indexer_n_heads
            self.idx_dim = cfg.indexer_head_dim
            self.idx_coef = cfg.indexer_loss_coef
            self.w_iq = Linear(D, self.idx_heads * self.idx_dim, rng, cfg.init_std, f"{prefix}.idx_q")
            self.w_iw = Linear(D, self.idx_heads, rng, cfg.init_std, f"{prefix}.idx_w")
            self.w_ik = Linear(D, self.idx_dim, rng, cfg.init_std, f"{prefix}.idx_k")
            self.idx_k_norm = RMSNorm(self.idx_dim, cfg.norm_eps, f"{prefix}.idx_kn")
        else:
            self.dsa_k = 0
            self.idx_heads = 0
            self.idx_dim = 0
            self.idx_coef = 0.0
        self.indexer_loss = 0.0
        self._ctx: dict[str, Any] | None = None

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        if self.w_dq is not None:
            out.extend(self.w_dq.parameters())
        if self.q_norm is not None:
            out.extend(self.q_norm.parameters())
        out.extend(self.w_uq.parameters())
        out.extend(self.w_qr.parameters())
        out.extend(self.w_dkv.parameters())
        if self.kv_norm is not None:
            out.extend(self.kv_norm.parameters())
        out.extend(self.w_uk.parameters())
        out.extend(self.w_uv.parameters())
        out.extend(self.w_kr.parameters())
        out.extend(self.wo.parameters())
        if self.w_gate is not None:
            out.extend(self.w_gate.parameters())
        if self.sinks is not None:
            out.append(self.sinks)
        if self.sparse:
            out.extend(self.w_iq.parameters())
            out.extend(self.w_iw.parameters())
            out.extend(self.w_ik.parameters())
            out.extend(self.idx_k_norm.parameters())
        return out

    def clip_qk(self, tau: float) -> bool:
        """MuonClip-style QK-Clip for MLA (layer-wise scaling)."""
        peak = max(self.max_logits) if self.max_logits else 0.0
        self.max_logits = [0.0] * self.n_heads
        if tau <= 0.0 or peak <= tau:
            return False
        factor = math.sqrt(tau / peak)
        # Content scores use both w_uq and w_uk; rope scores use w_qr and w_kr.
        _scale_matrix(self.w_uq.weight.data, factor)
        _scale_matrix(self.w_uk.weight.data, factor)
        _scale_matrix(self.w_qr.weight.data, factor)
        _scale_matrix(self.w_kr.weight.data, factor)
        return True

    def forward(
        self,
        x: list[list[float]],
        positions: Sequence[int],
        cache: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        n_tokens = len(x)
        H, nope, vd, rd, rank = self.n_heads, self.nope, self.v_dim, self.rope_dim, self.kv_rank
        D = self.cfg.d_model
        scale, cap, block = self.scale, self.softcap, self.block_size

        # Query projections and decoupled RoPE query part.
        q_in: list[list[float]] = x
        if self.w_dq is not None:
            q_lat = self.w_dq.forward(x)
            if self.q_norm is not None:
                q_lat = self.q_norm.forward(q_lat)
            q_in = q_lat
        q_nope = _to_heads(self.w_uq.forward(q_in), n_tokens, H, nope)
        q_rope = _to_heads(self.w_qr.forward(q_in), n_tokens, H, rd)
        q_rope = self.rope.apply_heads(q_rope, positions)

        # KV latent and shared RoPE key.
        c_kv_raw = self.w_dkv.forward(x)
        latent = self.kv_norm.forward(c_kv_raw) if self.kv_norm is not None else c_kv_raw
        k_rope0 = self.w_kr.forward(x)
        k_rope_new = self.rope.apply_heads([[row] for row in k_rope0], positions)

        # Absorb W_UK into the query: q_abs[t][h] = q_nope[t][h] @ W_UK_h.
        W_uk = self.w_uk.weight.data
        q_abs = [[[0.0] * rank for _ in range(H)] for _ in range(n_tokens)]
        for t in range(n_tokens):
            for h in range(H):
                qh = q_nope[t][h]
                qa = q_abs[t][h]
                row_base = h * nope
                for a in range(nope):
                    qval = qh[a]
                    if qval == 0.0:
                        continue
                    wrow = W_uk[row_base + a]
                    for j in range(rank):
                        qa[j] += qval * wrow[j]

        # Add cached history.
        if cache is not None:
            past_len = len(cache["latent"])
            base = cache["start"] if past_len else positions[0]
            lat_all = cache["latent"] + latent
            rk_all = cache["rope_keys"] + k_rope_new
        else:
            past_len = 0
            base = positions[0]
            lat_all = latent
            rk_all = k_rope_new
        total_len = len(lat_all)

        # Lightning indexer (only when DSA is enabled).
        q_i: list[list[list[float]]] | None = None
        w_i: list[list[float]] | None = None
        k_i_all: list[list[list[float]]] | None = None
        if self.sparse:
            q_i = _to_heads(self.w_iq.forward(x), n_tokens, self.idx_heads, self.idx_dim)
            q_i = self.rope.apply_heads(q_i, positions)
            w_i = self.w_iw.forward(x)
            k_i0 = self.w_ik.forward(x)
            if self.idx_k_norm is not None:
                k_i0 = self.idx_k_norm.forward(k_i0)
            k_i_new = self.rope.apply_heads([[row] for row in k_i0], positions)
            if cache is not None:
                k_i_all = cache["indexer_keys"] + k_i_new
            else:
                k_i_all = k_i_new

        ranges: list[tuple[int, int]] = []
        selections: list[list[int] | None] = [None] * n_tokens
        idx_scores_sel: list[list[float] | None] = [None] * n_tokens
        for i, pos in enumerate(positions):
            lo = max(0, pos - self.window + 1 - base) if self.window else 0
            hi = min(total_len - 1, pos - base)
            if lo > hi:
                lo = hi + 1
            ranges.append((lo, hi))
            if self.sparse:
                assert q_i is not None and w_i is not None and k_i_all is not None
                if lo > hi:
                    selections[i] = []
                    idx_scores_sel[i] = []
                    continue
                scored: list[tuple[float, int]] = []
                for j in range(lo, hi + 1):
                    kj = k_i_all[j][0]
                    score = 0.0
                    for hh in range(self.idx_heads):
                        dot = _dot(q_i[i][hh], kj)
                        if dot > 0.0:
                            score += w_i[i][hh] * dot
                    scored.append((score, j))
                kk = min(self.dsa_k, len(scored))
                top = sorted(scored, key=lambda pair: (-pair[0], pair[1]))[:kk]
                top.sort(key=lambda pair: pair[1])
                selections[i] = [j for _score, j in top]
                idx_scores_sel[i] = [score for score, _j in top]

        sink_data = self.sinks.data if self.sinks is not None else None
        out_lat = [[[0.0] * rank for _ in range(H)] for _ in range(n_tokens)]
        out = [[[0.0] * vd for _ in range(H)] for _ in range(n_tokens)]
        ms = [[0.0] * H for _ in range(n_tokens)]
        ls = [[1.0] * H for _ in range(n_tokens)]
        layer_max = [0.0] * H
        W_uv = self.w_uv.weight.data

        for i in range(n_tokens):
            sel = selections[i] if self.sparse else None
            if sel is not None:
                n_cols = len(sel)
            else:
                lo, hi = ranges[i]
                n_cols = max(0, hi - lo + 1)
            for h in range(H):
                qa = q_abs[i][h]
                qr = q_rope[i][h]
                if sink_data is not None:
                    m = sink_data[h]
                    l = 1.0
                else:
                    m = NEG_INF
                    l = 0.0
                acc = [0.0] * rank

                for start in range(0, n_cols, block):
                    if sel is not None:
                        col_block: Sequence[int] = sel[start:start + block]
                    else:
                        lo, hi = ranges[i]
                        col_block = range(lo + start, lo + min(start + block, n_cols))
                    scores: list[float] = []
                    for jj in col_block:
                        raw = scale * (_dot(qa, lat_all[jj]) + _dot(qr, rk_all[jj][0]))
                        if self.track_qk and raw > layer_max[h]:
                            layer_max[h] = raw
                        s = raw
                        if cap > 0.0:
                            s = cap * math.tanh(s / cap)
                        scores.append(s)
                    if not scores:
                        continue
                    new_m = max(m, max(scores))
                    alpha = math.exp(m - new_m) if m != NEG_INF else 0.0
                    if alpha != 1.0:
                        for d in range(rank):
                            acc[d] *= alpha
                    l *= alpha
                    for off, s in enumerate(scores):
                        w = math.exp(s - new_m)
                        l += w
                        lat = lat_all[col_block[off]]
                        for d in range(rank):
                            acc[d] += w * lat[d]
                    m = new_m

                if l > 0.0 and m != NEG_INF:
                    inv_l = 1.0 / l
                    out_lat[i][h] = [acc[d] * inv_l for d in range(rank)]
                    base_v = h * vd
                    for d in range(vd):
                        wrow = W_uv[base_v + d]
                        ssum = 0.0
                        for j in range(rank):
                            ssum += wrow[j] * acc[j]
                        out[i][h][d] = ssum * inv_l
                ms[i][h] = m
                ls[i][h] = l

        if self.track_qk and cache is None:
            for h in range(H):
                if layer_max[h] > self.max_logits[h]:
                    self.max_logits[h] = layer_max[h]

        # Indexer KL loss: align indexer softmax with the main attention
        # distribution (head-summed, then L1-normalized over selected keys).
        self.indexer_loss = 0.0
        idx_targets: list[list[float] | None] | None = None
        if self.sparse and cache is None and self.idx_coef > 0.0 and n_tokens > 0:
            assert q_i is not None and k_i_all is not None
            idx_targets = [None] * n_tokens
            total_kl = 0.0
            for i in range(n_tokens):
                sel = selections[i]
                scores_sel = idx_scores_sel[i]
                if not sel or scores_sel is None:
                    continue
                target = [0.0] * len(sel)
                for h in range(H):
                    m = ms[i][h]
                    l = ls[i][h]
                    if l <= 0.0:
                        continue
                    qa = q_abs[i][h]
                    qr = q_rope[i][h]
                    for slot, j in enumerate(sel):
                        s = scale * (_dot(qa, lat_all[j]) + _dot(qr, rk_all[j][0]))
                        if cap > 0.0:
                            s = cap * math.tanh(s / cap)
                        target[slot] += math.exp(s - m) / l
                tot = sum(target)
                if tot <= 0.0:
                    continue
                target = [v / tot for v in target]
                idx_targets[i] = target
                ms_idx = max(scores_sel)
                exps = [math.exp(v - ms_idx) for v in scores_sel]
                log_norm = math.log(sum(exps))
                kl = 0.0
                for p, v in zip(target, scores_sel):
                    if p > 0.0:
                        # log-softmax avoids log(exp(...)) underflow.
                        log_q = (v - ms_idx) - log_norm
                        kl += p * (math.log(p) - log_q)
                total_kl += kl
            self.indexer_loss = self.idx_coef * total_kl / n_tokens

        # Gated output projection (Qwen3-Next style).
        flat_out = _from_heads(out)
        gate_pre = gate_sig = gated = None
        if self.w_gate is not None:
            gate_pre = self.w_gate.forward(x)
            gate_sig = [[_sigmoid(v) for v in row] for row in gate_pre]
            gated = [[flat_out[t][d] * gate_sig[t][d] for d in range(len(flat_out[t]))] for t in range(n_tokens)]
            y = self.wo.forward(gated)
        else:
            y = self.wo.forward(flat_out)

        self._ctx = {
            "positions": positions,
            "n_tokens": n_tokens,
            "q_nope": q_nope,
            "q_rope": q_rope,
            "q_abs": q_abs,
            "latent_all": lat_all,
            "rope_keys_all": rk_all,
            "out_lat": out_lat,
            "out": out,
            "ms": ms,
            "ls": ls,
            "ranges": ranges,
            "selections": selections,
            "past_len": past_len,
            "flat_out": flat_out,
            "gate_pre": gate_pre,
            "gate_sig": gate_sig,
            "gated": gated,
            "idx_q": q_i,
            "idx_w": w_i,
            "idx_k_all": k_i_all,
            "idx_scores_sel": idx_scores_sel,
            "idx_targets": idx_targets,
        }

        if cache is not None:
            new_lat = lat_all
            new_rk = rk_all
            new_ik = k_i_all if self.sparse else None
            new_start = base
            if self.window and len(new_lat) > self.window:
                drop = len(new_lat) - self.window
                new_lat = new_lat[drop:]
                new_rk = new_rk[drop:]
                if new_ik is not None:
                    new_ik = new_ik[drop:]
                new_start += drop
            cache["latent"] = new_lat
            cache["rope_keys"] = new_rk
            cache["start"] = new_start
            if new_ik is not None:
                cache["indexer_keys"] = new_ik

        return y

    def _backward_indexer(self, ctx: dict[str, Any]) -> None:
        """KL-loss gradients for the lightning indexer (input x is detached)."""
        targets = ctx["idx_targets"]
        if targets is None or self.idx_coef <= 0.0:
            return
        n_tokens = ctx["n_tokens"]
        positions = ctx["positions"]
        q_i = ctx["idx_q"]
        w_i = ctx["idx_w"]
        k_i_all = ctx["idx_k_all"]
        score_sel = ctx["idx_scores_sel"]
        selections = ctx["selections"]
        past_len = ctx["past_len"]
        assert q_i is not None and w_i is not None and k_i_all is not None
        HI, idim = self.idx_heads, self.idx_dim
        dq_i = [[[0.0] * idim for _ in range(HI)] for _ in range(n_tokens)]
        dw_i = [[0.0] * HI for _ in range(n_tokens)]
        dk_i_new = [[[0.0] * idim] for _ in range(n_tokens)]
        scale_coef = self.idx_coef / n_tokens

        for t in range(n_tokens):
            sel = selections[t]
            tgt = targets[t]
            scores = score_sel[t]
            if not sel or tgt is None or scores is None:
                continue
            mx = max(scores)
            exps = [math.exp(v - mx) for v in scores]
            inv_e = 1.0 / sum(exps)
            qprobs = [v * inv_e for v in exps]
            for slot, j in enumerate(sel):
                dI = scale_coef * (qprobs[slot] - tgt[slot])
                if dI == 0.0:
                    continue
                kj = k_i_all[j][0]
                gi = j - past_len
                for hh in range(HI):
                    qi = q_i[t][hh]
                    dot = _dot(qi, kj)
                    if dot <= 0.0:
                        continue  # ReLU is flat here
                    dw_i[t][hh] += dI * dot
                    g = dI * w_i[t][hh]
                    for d in range(idim):
                        dq_i[t][hh][d] += g * kj[d]
                        if gi >= 0:
                            dk_i_new[gi][0][d] += g * qi[d]

        # Reverse RoPE -> K norm -> projections.  Returned x-grads are dropped
        # on purpose: the indexer input is detached from the main model graph.
        dq_rot = self.rope.backward_heads(dq_i, positions)
        self.w_iq.backward(_from_heads(dq_rot))
        dk_rot = self.rope.backward_heads(dk_i_new, positions)
        dk_flat = [row[0] for row in dk_rot]
        if self.idx_k_norm is not None:
            dk_flat = self.idx_k_norm.backward(dk_flat)
        self.w_ik.backward(dk_flat)
        self.w_iw.backward(dw_i)

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._ctx is None:
            raise RuntimeError("MultiHeadLatentAttention.backward called before forward")
        ctx = self._ctx
        n_tokens = ctx["n_tokens"]
        H, nope, vd, rd, rank = self.n_heads, self.nope, self.v_dim, self.rope_dim, self.kv_rank
        D = self.cfg.d_model
        scale, cap = self.scale, self.softcap

        gx_gate = None
        if self.w_gate is not None:
            gate_sig = ctx["gate_sig"]
            flat_out = ctx["flat_out"]
            go_gated = self.wo.backward(gy)
            out_width = H * vd
            g_gate: list[list[float]] = []
            go_flat: list[list[float]] = []
            for t in range(n_tokens):
                gsrow = gate_sig[t]
                gog = go_gated[t]
                fo = flat_out[t]
                g_pre_row = [0.0] * out_width
                g_flat_row = [0.0] * out_width
                for d in range(out_width):
                    s = gsrow[d]
                    g_flat_row[d] = gog[d] * s
                    g_pre_row[d] = gog[d] * fo[d] * s * (1.0 - s)
                g_gate.append(g_pre_row)
                go_flat.append(g_flat_row)
            gx_gate = self.w_gate.backward(g_gate)
        else:
            go_flat = self.wo.backward(gy)
        go = _to_heads(go_flat, n_tokens, H, vd)

        q_nope = ctx["q_nope"]
        q_rope = ctx["q_rope"]
        q_abs = ctx["q_abs"]
        lat_all = ctx["latent_all"]
        rk_all = ctx["rope_keys_all"]
        out_lat = ctx["out_lat"]
        out = ctx["out"]
        ms = ctx["ms"]
        ls = ctx["ls"]
        ranges = ctx["ranges"]
        selections = ctx["selections"]
        past_len = ctx["past_len"]
        W_uv = self.w_uv.weight.data
        dW_uv = self.w_uv.weight.grad

        dq_abs = [[[0.0] * rank for _ in range(H)] for _ in range(n_tokens)]
        dq_rope = [[[0.0] * rd for _ in range(H)] for _ in range(n_tokens)]
        dlatent_new = [[0.0] * rank for _ in range(n_tokens)]
        dkrope_new = [[[0.0] * rd] for _ in range(n_tokens)]

        for i in range(n_tokens):
            sel = selections[i] if self.sparse else None
            if sel is not None:
                cols: Sequence[int] = sel
            else:
                lo, hi = ranges[i]
                cols = range(lo, hi + 1)
            for h in range(H):
                gO = go[i][h]
                Dg = _dot(gO, out[i][h])
                m = ms[i][h]
                l = ls[i][h]
                qa = q_abs[i][h]
                qr = q_rope[i][h]
                base_v = h * vd
                if self.sinks is not None and l > 0.0 and m != NEG_INF:
                    p_sink = math.exp(self.sinks.data[h] - m) / l
                    self.sinks.grad[h] -= p_sink * Dg

                # Gradients through W_UV: out_h = out_lat_h @ W_UV_h.T.
                g_lat = [0.0] * rank
                ol = out_lat[i][h]
                for d in range(vd):
                    gd = gO[d]
                    if gd == 0.0:
                        continue
                    wrow = W_uv[base_v + d]
                    dW_row = dW_uv[base_v + d]
                    for k in range(rank):
                        g_lat[k] += gd * wrow[k]
                        dW_row[k] += gd * ol[k]

                for j in cols:
                    kj = lat_all[j]
                    rkj = rk_all[j][0]
                    pre = scale * (_dot(qa, kj) + _dot(qr, rkj))
                    if cap > 0.0:
                        th = math.tanh(pre / cap)
                        s = cap * th
                        dcap = 1.0 - th * th
                    else:
                        s = pre
                        dcap = 1.0
                    p = math.exp(s - m) / l
                    dv = _dot(g_lat, kj)
                    ds = p * (dv - Dg)
                    if cap > 0.0:
                        ds *= dcap
                    dpre = ds * scale
                    for k in range(rank):
                        dq_abs[i][h][k] += dpre * kj[k]
                    for k in range(rd):
                        dq_rope[i][h][k] += dpre * rkj[k]
                    if j >= past_len:
                        gi = j - past_len
                        dlat = dlatent_new[gi]
                        dkr = dkrope_new[gi][0]
                        for k in range(rank):
                            dlat[k] += p * g_lat[k] + dpre * qa[k]
                        for k in range(rd):
                            dkr[k] += dpre * qr[k]

        # Reverse absorption through W_UK: q_abs = q_nope @ W_UK_h.
        W_uk = self.w_uk.weight.data
        dW_uk = self.w_uk.weight.grad
        dq_nope_flat = [[0.0] * (H * nope) for _ in range(n_tokens)]
        for i in range(n_tokens):
            out_row = dq_nope_flat[i]
            for h in range(H):
                qh = q_nope[i][h]
                dqa = dq_abs[i][h]
                base = h * nope
                for a in range(nope):
                    wrow = W_uk[base + a]
                    ssum = 0.0
                    for j in range(rank):
                        ssum += wrow[j] * dqa[j]
                    out_row[base + a] = ssum
                    wgrad_row = dW_uk[base + a]
                    qval = qh[a]
                    for j in range(rank):
                        wgrad_row[j] += qval * dqa[j]

        gx_uq = self.w_uq.backward(dq_nope_flat)
        dq_rope_rot = self.rope.backward_heads(dq_rope, ctx["positions"])
        gx_qr = self.w_qr.backward(_from_heads(dq_rope_rot))

        if self.w_dq is not None:
            q_lat_grad = [
                [gx_uq[t][j] + gx_qr[t][j] for j in range(self.q_rank)] for t in range(n_tokens)
            ]
            if self.q_norm is not None:
                q_lat_grad = self.q_norm.backward(q_lat_grad)
            gxq = self.w_dq.backward(q_lat_grad)
        else:
            gxq = [
                [gx_uq[t][j] + gx_qr[t][j] for j in range(D)] for t in range(n_tokens)
            ]

        # KV latent path.
        dlatent = dlatent_new
        if self.kv_norm is not None:
            dlatent = self.kv_norm.backward(dlatent)
        gx_kv = self.w_dkv.backward(dlatent)

        # Shared RoPE key path.
        dkrope_rot = self.rope.backward_heads(dkrope_new, ctx["positions"])
        dkrope_flat = [row[0] for row in dkrope_rot]
        gx_kr = self.w_kr.backward(dkrope_flat)

        gx = [
            [gxq[t][d] + gx_kv[t][d] + gx_kr[t][d] for d in range(D)] for t in range(n_tokens)
        ]
        if gx_gate is not None:
            for t in range(n_tokens):
                gt = gx[t]
                gg = gx_gate[t]
                for d in range(D):
                    gt[d] += gg[d]

        self._backward_indexer(ctx)
        return gx


# -----------------------------------------------------------------------------
# Feed-forward networks and sparse mixture of experts
# -----------------------------------------------------------------------------


class SwiGLU:
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        rng: random.Random,
        init_std: float,
        resid_std: float,
        prefix: str,
        zero_init_residual: bool = False,
    ) -> None:
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = Linear(d_model, d_ff, rng, init_std, f"{prefix}.w_gate")
        self.w_up = Linear(d_model, d_ff, rng, init_std, f"{prefix}.w_up")
        self.w_down = Linear(
            d_ff,
            d_model,
            rng,
            resid_std,
            f"{prefix}.w_down",
            zero_init=zero_init_residual,
        )
        self._gate_pre: list[list[float]] | None = None
        self._up_pre: list[list[float]] | None = None
        self._hidden: list[list[float]] | None = None

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        out.extend(self.w_gate.parameters())
        out.extend(self.w_up.parameters())
        out.extend(self.w_down.parameters())
        return out

    def forward(self, x: list[list[float]]) -> list[list[float]]:
        gate_pre = self.w_gate.forward(x)
        up_pre = self.w_up.forward(x)
        n, d = len(x), self.d_ff
        hidden = [[0.0] * d for _ in range(n)]
        for t in range(n):
            gr = gate_pre[t]
            ur = up_pre[t]
            hr = hidden[t]
            for j in range(d):
                hr[j] = _silu(gr[j]) * ur[j]
        self._gate_pre = gate_pre
        self._up_pre = up_pre
        self._hidden = hidden
        return self.w_down.forward(hidden)

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._gate_pre is None or self._up_pre is None or self._hidden is None:
            raise RuntimeError("SwiGLU.backward called before forward")
        g_hidden = self.w_down.backward(gy)
        gate_pre = self._gate_pre
        up_pre = self._up_pre
        n, d = len(gate_pre), self.d_ff
        g_gate = [[0.0] * d for _ in range(n)]
        g_up = [[0.0] * d for _ in range(n)]
        for t in range(n):
            for j in range(d):
                hg = g_hidden[t][j]
                gp = gate_pre[t][j]
                g_gate[t][j] = hg * up_pre[t][j] * _silu_grad(gp)
                g_up[t][j] = hg * _silu(gp)
        gx1 = self.w_gate.backward(g_gate)
        gx2 = self.w_up.backward(g_up)
        return [[gx1[t][j] + gx2[t][j] for j in range(self.d_model)] for t in range(n)]


class MoEFFN:
    """Sparse top-k mixture of experts with shared experts and load balancing.

    Routing
    -------
    router_logits = x @ W_router.T
    p = softmax(router_logits) over all experts
    top = k experts with the largest p; gates = p[top] / sum(p[top])
    y = sum_s shared_expert_s(x) + sum_{e in top} gate_e * expert_e(x)

    The auxiliary loss (Switch-style, gradient flows through p) is
        coef * E * sum_e f_e * P_e
    where f_e is the fraction of routed slots assigned to e and P_e is the
    mean router probability of e over tokens.  It is added to the reported
    loss and its gradient is added inside backward() automatically.

    Auxiliary-loss-free bias routing (DeepSeek-V3, router_bias_update_speed>0):
    each expert has a scalar bias that is added only to its top-k selection
    score.  Gate values still use the original probabilities.  The bias gets
    no gradient; update_bias() moves overloaded experts down and underloaded
    experts up by a fixed step after a training step.
    """

    def __init__(self, cfg: TransformerConfig, layer_idx: int, rng: random.Random) -> None:
        assert cfg.moe_d_ff is not None and cfg.d_ff is not None
        self.n_experts = cfg.n_experts
        self.top_k = cfg.n_experts_per_tok
        self.coef = cfg.router_aux_loss_coef
        self.d_model = cfg.d_model
        prefix = f"layers.{layer_idx}.ffn"
        self.router = Linear(cfg.d_model, self.n_experts, rng, cfg.init_std, f"{prefix}.router")
        self.bias_speed = cfg.router_bias_update_speed
        self.router_bias = (
            Parameter([0.0] * self.n_experts, f"{prefix}.router_bias", decay=False)
            if self.bias_speed > 0.0
            else None
        )
        self._load_accum = [0] * self.n_experts
        resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layers)
        self.experts = [
            SwiGLU(
                cfg.d_model,
                cfg.moe_d_ff,
                rng,
                cfg.init_std,
                resid_std,
                f"{prefix}.experts.{e}",
                zero_init_residual=cfg.zero_init_residual,
            )
            for e in range(self.n_experts)
        ]
        self.shared_experts = [
            SwiGLU(
                cfg.d_model,
                cfg.d_ff,
                rng,
                cfg.init_std,
                resid_std,
                f"{prefix}.shared.{s}",
                zero_init_residual=cfg.zero_init_residual,
            )
            for s in range(cfg.n_shared_experts)
        ]
        self.aux_loss = 0.0
        self._ctx: dict[str, Any] | None = None

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        out.extend(self.router.parameters())
        if self.router_bias is not None:
            out.append(self.router_bias)
        for expert in self.experts:
            out.extend(expert.parameters())
        for shared in self.shared_experts:
            out.extend(shared.parameters())
        return out

    def forward(self, x: list[list[float]]) -> list[list[float]]:
        n = len(x)
        E, K, D = self.n_experts, self.top_k, self.d_model
        logits = self.router.forward(x)
        probs: list[list[float]] = []
        selections: list[list[tuple[int, float]]] = []
        assignments: list[list[tuple[int, int, float]]] = [[] for _ in range(E)]
        y = [[0.0] * D for _ in range(n)]

        bias = self.router_bias.data if self.router_bias is not None else None
        for t in range(n):
            p = _softmax(logits[t])
            probs.append(p)
            if bias is not None:
                # Bias decides only which experts are selected, not the gates.
                top = sorted(range(E), key=lambda e: (-(p[e] + bias[e]), e))[:K]
            else:
                top = sorted(range(E), key=lambda e: (-p[e], e))[:K]
            total = sum(p[e] for e in top)
            sel: list[tuple[int, float]] = []
            for slot, e in enumerate(top):
                gate = p[e] / total
                sel.append((e, gate))
                assignments[e].append((t, slot, gate))
            selections.append(sel)

        for e in range(E):
            self._load_accum[e] += len(assignments[e])

        # Shared experts are always active and added with weight 1.
        for shared in self.shared_experts:
            so = shared.forward(x)
            for t in range(n):
                for d in range(D):
                    y[t][d] += so[t][d]

        # Routed experts process only the tokens assigned to them.
        expert_outputs: list[list[list[float]] | None] = [None] * E
        for e in range(E):
            assign = assignments[e]
            if not assign:
                continue
            sub_x = [x[t] for (t, _slot, _gate) in assign]
            outs = self.experts[e].forward(sub_x)
            expert_outputs[e] = outs
            for local, (t, _slot, gate) in enumerate(assign):
                out_row = outs[local]
                yr = y[t]
                for d in range(D):
                    yr[d] += gate * out_row[d]

        # Auxiliary load-balancing loss, logged and differentiated in backward.
        if self.coef > 0.0 and n > 0:
            aux = 0.0
            for e in range(E):
                f_e = len(assignments[e]) / (n * K)
                p_bar = sum(probs[t][e] for t in range(n)) / n
                aux += f_e * p_bar
            self.aux_loss = self.coef * E * aux
        else:
            self.aux_loss = 0.0

        self._ctx = {
            "probs": probs,
            "selections": selections,
            "assignments": assignments,
            "expert_outputs": expert_outputs,
            "n": n,
        }
        return y

    def update_bias(self) -> bool:
        """Apply one aux-loss-free load-balancing step using accumulated load."""
        accum = self._load_accum
        total = sum(accum)
        if self.router_bias is not None and total > 0:
            target = total / self.n_experts
            data = self.router_bias.data
            for e in range(self.n_experts):
                gap = target - accum[e]
                if gap > 1e-12:
                    data[e] += self.bias_speed
                elif gap < -1e-12:
                    data[e] -= self.bias_speed
        self._load_accum = [0] * self.n_experts
        return self.router_bias is not None and total > 0

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        if self._ctx is None:
            raise RuntimeError("MoEFFN.backward called before forward")
        ctx = self._ctx
        n = ctx["n"]
        E, K, D = self.n_experts, self.top_k, self.d_model
        probs = ctx["probs"]
        selections = ctx["selections"]
        assignments = ctx["assignments"]
        expert_outputs = ctx["expert_outputs"]

        gx = [[0.0] * D for _ in range(n)]

        # Shared experts.
        for shared in self.shared_experts:
            gs = shared.backward(gy)
            for t in range(n):
                for d in range(D):
                    gx[t][d] += gs[t][d]

        # Routed experts and gate derivatives.
        a_by_token = [[0.0] * K for _ in range(n)]
        for e in range(E):
            assign = assignments[e]
            if not assign:
                continue
            outs = expert_outputs[e]
            assert outs is not None
            grad_rows: list[list[float]] = []
            for local, (t, slot, gate) in enumerate(assign):
                a = _dot(gy[t], outs[local])
                a_by_token[t][slot] = a
                gyrow = gy[t]
                grad_rows.append([gate * gyrow[d] for d in range(D)])
            egx = self.experts[e].backward(grad_rows)
            for local, (t, _slot, _gate) in enumerate(assign):
                for d in range(D):
                    gx[t][d] += egx[local][d]

        # dL/d(router_logits).  For a selected expert e, the gate derivative is
        # (a_e - da) / S, where S is the top-k probability sum and
        # da = sum_s gate_s * a_s.  The softmax Jacobian term drops out because
        # sum over selected s of p_s * (a_s - da) / S == 0.  Unselected experts
        # have no gate gradient.
        g_logits = [[0.0] * E for _ in range(n)]
        for t in range(n):
            sel = selections[t]
            S = 0.0
            da = 0.0
            for slot, (e, gate) in enumerate(sel):
                S += probs[t][e]
                da += a_by_token[t][slot] * gate
            for slot, (e, _gate) in enumerate(sel):
                dp = (a_by_token[t][slot] - da) / S
                g_logits[t][e] += probs[t][e] * dp

        # Gradient of the auxiliary load-balancing loss.
        # aux = coef * E * sum_e f_e * P_e with P_e = mean_t p_{t,e}.
        # Through the softmax, dP_e/dz_i = p_e * (delta_ei - p_i), so
        # d aux / dz_{t,i} = coef * E / n * p_{t,i} * (f_i - sum_e f_e p_{t,e}).
        if self.coef > 0.0 and n > 0:
            f = [len(assignments[e]) / (n * K) for e in range(E)]
            for t in range(n):
                weighted_f = 0.0
                for e in range(E):
                    weighted_f += f[e] * probs[t][e]
                for e in range(E):
                    pe = probs[t][e]
                    g_logits[t][e] += (self.coef * E / n) * pe * (f[e] - weighted_f)

        gr = self.router.backward(g_logits)
        for t in range(n):
            for d in range(D):
                gx[t][d] += gr[t][d]
        return gx


# -----------------------------------------------------------------------------
# Transformer block and full model
# -----------------------------------------------------------------------------


class TransformerBlock:
    """Pre-norm block: x + Attention(Norm(x)); x + FFN(Norm(x))."""

    def __init__(
        self,
        cfg: TransformerConfig,
        layer_idx: int,
        rng: random.Random,
        rope: Rope,
    ) -> None:
        self.cfg = cfg
        prefix = f"layers.{layer_idx}"
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps, f"{prefix}.norm1")
        if cfg.attention_type == "mla":
            self.attn = MultiHeadLatentAttention(cfg, layer_idx, rng, rope)
        else:
            self.attn = GroupedQueryAttention(cfg, layer_idx, rng, rope)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps, f"{prefix}.norm2")
        self.is_moe = cfg.layer_is_moe(layer_idx)
        if self.is_moe:
            self.ffn: SwiGLU | MoEFFN = MoEFFN(cfg, layer_idx, rng)
        else:
            assert cfg.d_ff is not None
            resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layers)
            self.ffn = SwiGLU(
                cfg.d_model,
                cfg.d_ff,
                rng,
                cfg.init_std,
                resid_std,
                f"{prefix}.ffn",
                zero_init_residual=cfg.zero_init_residual,
            )

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        out.extend(self.norm1.parameters())
        out.extend(self.attn.parameters())
        out.extend(self.norm2.parameters())
        out.extend(self.ffn.parameters())
        return out

    def forward(
        self,
        x: list[list[float]],
        positions: Sequence[int],
        cache: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        h1 = self.norm1.forward(x)
        a = self.attn.forward(h1, positions, cache)
        D = self.cfg.d_model
        x1 = [[x[t][d] + a[t][d] for d in range(D)] for t in range(len(x))]
        h2 = self.norm2.forward(x1)
        f = self.ffn.forward(h2)
        return [[x1[t][d] + f[t][d] for d in range(D)] for t in range(len(x))]

    def backward(self, gy: list[list[float]]) -> list[list[float]]:
        gh2 = self.ffn.backward(gy)
        gn2 = self.norm2.backward(gh2)
        D = self.cfg.d_model
        n = len(gy)
        gx1 = [[gy[t][d] + gn2[t][d] for d in range(D)] for t in range(n)]
        ga = self.attn.backward(gx1)
        gn1 = self.norm1.backward(ga)
        return [[gx1[t][d] + gn1[t][d] for d in range(D)] for t in range(n)]


class ModernTransformer:
    """Decoder-only Transformer language model."""

    def __init__(self, cfg: TransformerConfig, seed: int = 42) -> None:
        self.config = cfg
        rng = random.Random(seed)
        self.rope = Rope(cfg)
        self.token_emb = Parameter(
            _randn_matrix(rng, cfg.vocab_size, cfg.d_model, cfg.init_std),
            "token_emb.weight",
            decay=False,
        )
        self.layers = [TransformerBlock(cfg, i, rng, self.rope) for i in range(cfg.n_layers)]
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps, "norm_f")
        self.lm_head = Linear(cfg.d_model, cfg.vocab_size, rng, cfg.init_std, "lm_head")
        if cfg.tie_embeddings:
            # One Parameter object is shared by both paths; parameters() dedupes it.
            self.lm_head.weight = self.token_emb
        self.last_aux_loss = 0.0
        self.last_indexer_loss = 0.0
        self._ctx: dict[str, Any] | None = None
        self._param_cache: list[Parameter] | None = None

    def parameters(self) -> list[Parameter]:
        if self._param_cache is not None:
            return self._param_cache
        params: list[Parameter] = []
        seen: set[int] = set()

        def add(p: Parameter) -> None:
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)

        add(self.token_emb)
        for layer in self.layers:
            for p in layer.parameters():
                add(p)
        for p in self.norm_f.parameters():
            add(p)
        for p in self.lm_head.parameters():
            add(p)
        self._param_cache = params
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, tokens: Sequence[int], cache: KVCache | None = None) -> list[list[float]]:
        if not tokens:
            raise ValueError("tokens must not be empty")
        n = len(tokens)
        for tok in tokens:
            if not (0 <= tok < self.config.vocab_size):
                raise ValueError(f"token id {tok} is outside vocab_size={self.config.vocab_size}")
        start_pos = cache.pos if cache is not None else 0
        positions = list(range(start_pos, start_pos + n))

        D = self.config.d_model
        x = [self.token_emb.data[tok][:] for tok in tokens]
        aux_total = 0.0
        idx_total = 0.0
        for i, layer in enumerate(self.layers):
            layer_cache = cache.layers[i] if cache is not None else None
            x = layer.forward(x, positions, layer_cache)
            if isinstance(layer.ffn, MoEFFN):
                aux_total += layer.ffn.aux_loss
            if isinstance(layer.attn, MultiHeadLatentAttention):
                idx_total += layer.attn.indexer_loss

        h = self.norm_f.forward(x)
        raw = self.lm_head.forward(h)
        cap = self.config.final_logit_softcap
        if cap > 0.0:
            logits = [[cap * math.tanh(v / cap) for v in row] for row in raw]
        else:
            logits = raw

        if cache is not None:
            cache.pos = start_pos + n

        self.last_aux_loss = aux_total
        self.last_indexer_loss = idx_total
        self._ctx = {"tokens": tokens, "raw_logits": raw, "hidden_states": h}
        return logits

    def update_router_biases(self) -> int:
        """Update aux-loss-free MoE routing biases after one training step."""
        layers_updated = 0
        for layer in self.layers:
            if isinstance(layer.ffn, MoEFFN) and layer.ffn.update_bias():
                layers_updated += 1
        return layers_updated

    def apply_qk_clip(self, tau: float) -> int:
        """Apply MuonClip-style QK-Clip to all attention layers."""
        clipped = 0
        for layer in self.layers:
            attn = layer.attn
            if hasattr(attn, "clip_qk") and attn.clip_qk(tau):
                clipped += 1
        return clipped

    def backward(self, g_logits: list[list[float]], *,
                 g_hidden: list[list[float]] | None = None) -> None:
        """Backpropagate LM logits and an optional symbolic-head hidden gradient.

        g_hidden is dL/dh after the final RMSNorm, before the language head.
        Existing calls remain unchanged; the new path shares the same cache.
        """
        if self._ctx is None:
            raise RuntimeError("ModernTransformer.backward called before forward")
        ctx = self._ctx
        raw = ctx["raw_logits"]
        cap = self.config.final_logit_softcap
        if cap > 0.0:
            g_raw: list[list[float]] = []
            for t, row in enumerate(raw):
                grow = g_logits[t]
                g_raw.append([
                    grow[j] * (1.0 - math.tanh(row[j] / cap) ** 2) for j in range(len(row))
                ])
        else:
            g_raw = g_logits

        if g_hidden is not None:
            if len(g_hidden) != len(raw) or any(len(row) != self.config.d_model for row in g_hidden):
                raise ValueError("g_hidden shape must be [sequence_length][d_model]")
            if any(not math.isfinite(v) for row in g_hidden for v in row):
                raise ValueError("g_hidden must contain finite values")
        gh = self.lm_head.backward(g_raw)
        if g_hidden is not None:
            gh = [[a + b for a, b in zip(row, extra)] for row, extra in zip(gh, g_hidden)]
        gx = self.norm_f.backward(gh)
        for layer in reversed(self.layers):
            gx = layer.backward(gx)

        # Embedding lookup transpose: scatter-add token gradients.
        emb_grad = self.token_emb.grad
        tokens = ctx["tokens"]
        for t, tok in enumerate(tokens):
            row = emb_grad[tok]
            gt = gx[t]
            for d in range(self.config.d_model):
                row[d] += gt[d]

    # -- Introspection -------------------------------------------------------

    def parameter_count(self) -> int:
        total = 0

        def count(x: Any) -> int:
            if isinstance(x, list):
                return sum(count(v) for v in x)
            return 1

        for p in self.parameters():
            total += count(p.data)
        return total

    def active_parameter_count(self) -> int:
        """Approximate parameter count used for one token (shared experts always active)."""
        cfg = self.config

        def count(x: Any) -> int:
            if isinstance(x, list):
                return sum(count(v) for v in x)
            return 1

        total = cfg.vocab_size * cfg.d_model  # token embedding
        total += cfg.vocab_size * cfg.d_model if not cfg.tie_embeddings else 0
        total += cfg.d_model  # final norm
        for i in range(cfg.n_layers):
            layer = self.layers[i]
            for p in layer.attn.parameters():
                total += count(p.data)
            for p in layer.norm1.parameters():
                total += count(p.data)
            for p in layer.norm2.parameters():
                total += count(p.data)
            if layer.is_moe:
                assert isinstance(layer.ffn, MoEFFN)
                moe = layer.ffn
                for p in moe.router.parameters():
                    total += count(p.data)
                if moe.router_bias is not None:
                    total += count(moe.router_bias.data)
                routed_active = moe.top_k * sum(count(p.data) for p in moe.experts[0].parameters())
                shared_active = sum(
                    count(p.data) for shared in moe.shared_experts for p in shared.parameters()
                )
                total += routed_active + shared_active
            else:
                for p in layer.ffn.parameters():
                    total += count(p.data)
        return total

    def kv_cache_elements_per_token(self) -> int:
        """KV-cache values per token for all layers (the baseline, no window)."""
        cfg = self.config
        if cfg.attention_type == "mla":
            assert cfg.kv_lora_rank is not None and cfg.qk_rope_head_dim is not None
            per_layer = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            if cfg.sparse_attention == "dsa":
                assert cfg.indexer_head_dim is not None
                per_layer += cfg.indexer_head_dim
            return cfg.n_layers * per_layer
        return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim

    def summary(self) -> str:
        cfg = self.config
        total = self.parameter_count()
        active = self.active_parameter_count()
        mha_kv = 2 * cfg.n_heads * cfg.head_dim
        if cfg.attention_type == "mla":
            assert cfg.kv_lora_rank is not None and cfg.qk_rope_head_dim is not None
            assert cfg.q_lora_rank is not None and cfg.qk_nope_head_dim is not None
            assert cfg.v_head_dim is not None
            per_layer_kv = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            attn_line = (
                f"  attention: MLA  q_lora={cfg.q_lora_rank}  kv_lora={cfg.kv_lora_rank}"
                f"  nope={cfg.qk_nope_head_dim}  v={cfg.v_head_dim}  rope={cfg.qk_rope_head_dim}"
            )
            if cfg.sparse_attention == "dsa":
                assert cfg.indexer_head_dim is not None
                per_layer_kv += cfg.indexer_head_dim
                attn_line += (
                    f"  DSA(top_k={cfg.dsa_top_k}, indexer={cfg.indexer_n_heads}x{cfg.indexer_head_dim},"
                    f" loss_coef={cfg.indexer_loss_coef})"
                )
            attn_line += (
                f"  gate={cfg.attn_output_gate}  qk_norm={cfg.qk_norm}  sink={cfg.attention_sink}"
                f"  window={cfg.sliding_window}  global_every={cfg.global_attention_every}"
            )
        else:
            per_layer_kv = 2 * cfg.n_kv_heads * cfg.head_dim
            attn_line = (
                f"  attention: {'GQA' if cfg.n_kv_heads < cfg.n_heads else 'MHA'}"
                f"  qk_norm={cfg.qk_norm}  gate={cfg.attn_output_gate}  sink={cfg.attention_sink}"
                f"  window={cfg.sliding_window}  global_every={cfg.global_attention_every}"
            )
        lines = [
            "ModernTransformer summary",
            f"  vocab_size={cfg.vocab_size}  d_model={cfg.d_model}  n_layers={cfg.n_layers}",
            f"  heads={cfg.n_heads}  kv_heads={cfg.n_kv_heads}  head_dim={cfg.head_dim}  d_ff={cfg.d_ff}  moe_d_ff={cfg.moe_d_ff}",
            attn_line,
            f"  positions: rope={cfg.rope_scaling} factor={cfg.rope_factor} partial={cfg.partial_rotary_factor} rotary_dim={cfg.rotary_dim}",
            f"  norm: RMSNorm eps={cfg.norm_eps}; softcaps: attn={cfg.attn_logit_softcap}, final={cfg.final_logit_softcap}; qk_clip_tau={cfg.qk_clip_tau}",
            f"  MoE layers: {list(cfg.moe_layers) if cfg.moe_layers else 'none'}"
            + (
                f"  experts={cfg.n_experts}  top_k={cfg.n_experts_per_tok}  shared={cfg.n_shared_experts}"
                f"  bias_speed={cfg.router_bias_update_speed}  aux_coef={cfg.router_aux_loss_coef}"
                if cfg.moe_layers else ""
            ),
            f"  parameters: {total:,} total, {active:,} active per token",
            f"  KV cache: {per_layer_kv} values/token/layer; MHA would use {mha_kv} ({mha_kv / per_layer_kv:.1f}x more)",
        ]
        return "\n".join(lines)


# =============================================================================
# 3. Loss, optimizer, training, and sampling
# =============================================================================


def cross_entropy_loss(
    logits: list[list[float]], targets: Sequence[int]
) -> tuple[float, list[list[float]]]:
    """Mean token cross-entropy and its gradient with respect to logits."""
    n = len(targets)
    if n == 0:
        raise ValueError("targets must not be empty")
    loss = 0.0
    grad: list[list[float]] = []
    inv_n = 1.0 / n
    for t in range(n):
        row = logits[t]
        target = targets[t]
        if not (0 <= target < len(row)):
            raise ValueError(f"target {target} outside vocabulary")
        m = max(row)
        denom = 0.0
        for v in row:
            denom += math.exp(v - m)
        inv_denom = 1.0 / denom
        g = [math.exp(v - m) * inv_denom for v in row]
        g[target] -= 1.0
        grad.append([v * inv_n for v in g])
        loss += (m + math.log(denom) - row[target])
    return loss * inv_n, grad


def _sum_sq_nested(x: Any) -> float:
    # Specialized for 1-D vectors and 2-D matrices, which covers every parameter.
    if not x:
        return 0.0
    if isinstance(x[0], list):
        total = 0.0
        for row in x:
            s = 0.0
            for v in row:
                s += v * v
            total += s
        return total
    total = 0.0
    for v in x:
        total += v * v
    return total


def _scale_grads(grad: Any, factor: float) -> None:
    if isinstance(grad, list):
        if grad and isinstance(grad[0], list):
            for row in grad:
                _scale_grads(row, factor)
        else:
            for i in range(len(grad)):
                grad[i] *= factor


def clip_grad_norm(params: Iterable[Parameter], max_norm: float) -> float:
    if max_norm <= 0:
        return 0.0
    total = 0.0
    for p in params:
        total += _sum_sq_nested(p.grad)
    norm = math.sqrt(total)
    if norm > max_norm and norm > 0.0:
        factor = max_norm / norm
        for p in params:
            _scale_grads(p.grad, factor)
    return norm


class AdamW:
    """AdamW with decoupled weight decay, bias correction, and cautious masking."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        cautious: bool = False,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.cautious = cautious
        self.step_count = 0
        self.m = [_zeros_like(p.data) for p in self.params]
        self.v = [_zeros_like(p.data) for p in self.params]

    def _update_vec(
        self,
        data: list[float],
        grad: list[float],
        m: list[float],
        v: list[float],
        lr: float,
        wd: float,
        bc1: float,
        bc2: float,
    ) -> None:
        b1, b2, eps = self.beta1, self.beta2, self.eps
        for i in range(len(data)):
            g = grad[i]
            mi = b1 * m[i] + (1.0 - b1) * g
            vi = b2 * v[i] + (1.0 - b2) * g * g
            m[i] = mi
            v[i] = vi
            mhat = mi / bc1
            vhat = vi / bc2
            update = mhat / (math.sqrt(vhat) + eps)
            if self.cautious and update * g <= 0.0:
                update = 0.0
            if wd != 0.0:
                update += wd * data[i]
            data[i] -= lr * update

    def _update(self, data: Any, grad: Any, m: Any, v: Any, lr: float, wd: float, bc1: float, bc2: float) -> None:
        if data and isinstance(data[0], list):
            for i in range(len(data)):
                self._update(data[i], grad[i], m[i], v[i], lr, wd, bc1, bc2)
        else:
            self._update_vec(data, grad, m, v, lr, wd, bc1, bc2)

    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count
        for idx, p in enumerate(self.params):
            wd = self.weight_decay if p.decay else 0.0
            self._update(p.data, p.grad, self.m[idx], self.v[idx], self.lr, wd, bc1, bc2)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


def _transpose(matrix: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*matrix)]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Small dense matrix product using C-level sum(map(mul, ...))."""
    cols = list(zip(*b))
    return [[sum(map(_mul, row, col)) for col in cols] for row in a]


def _newton_schulz_update(matrix: list[list[float]], steps: int = 5) -> list[list[float]]:
    """Orthogonalize a 2-D update with Newton-Schulz iterations (Muon)."""
    rows, cols = len(matrix), len(matrix[0])
    transposed = rows > cols
    x = _transpose(matrix) if transposed else [row[:] for row in matrix]
    norm = math.sqrt(sum(v * v for row in x for v in row))
    if norm == 0.0:
        return [[0.0] * cols for _ in range(rows)]
    inv = 1.0 / (norm + 1e-7)
    x = [[v * inv for v in row] for row in x]
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        xt = _transpose(x)
        gram = _matmul(x, xt)
        gram2 = _matmul(gram, gram)
        n = len(gram)
        bmat = [[b * gram[i][j] + c * gram2[i][j] for j in range(n)] for i in range(n)]
        bx = _matmul(bmat, x)
        x = [[a * x[i][j] + bx[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    if transposed:
        x = _transpose(x)
    scale = 0.2 * math.sqrt(max(rows, cols))
    return [[v * scale for v in row] for row in x]


class Muon:
    """Muon orthogonalized-momentum optimizer with an AdamW fallback.

    Used by recent large models (Kimi K2, GLM-4.5, DeepSeek-V4).  Hidden 2-D
    weight matrices get momentum updates orthogonalized by Newton-Schulz; the
    update RMS is matched to AdamW.  Embeddings, lm_head, norms and biases use
    AdamW.  With cautious=True (Cautious Optimizers, 2024), update coordinates
    that point against the gradient are set to zero.  This often lowers the
    number of training steps needed for the same loss.
    """

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        ns_steps: int = 5,
        cautious: bool = False,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.cautious = cautious
        self.step_count = 0
        self.m = [_zeros_like(p.data) for p in self.params]
        self.v = [_zeros_like(p.data) for p in self.params]
        self.is_muon = [self._use_muon(p) for p in self.params]

    @staticmethod
    def _use_muon(p: Parameter) -> bool:
        if "token_emb" in p.name or "lm_head" in p.name:
            return False
        data = p.data
        return bool(
            data and isinstance(data[0], list) and len(data) >= 2 and len(data[0]) >= 2
        )

    def _update_adam_vec(
        self,
        data: list[float],
        grad: list[float],
        m: list[float],
        v: list[float],
        lr: float,
        wd: float,
        bc1: float,
        bc2: float,
    ) -> None:
        b1, b2, eps = self.beta1, self.beta2, self.eps
        for i in range(len(data)):
            g = grad[i]
            mi = b1 * m[i] + (1.0 - b1) * g
            vi = b2 * v[i] + (1.0 - b2) * g * g
            m[i] = mi
            v[i] = vi
            update = (mi / bc1) / (math.sqrt(vi / bc2) + eps)
            if self.cautious and update * g <= 0.0:
                update = 0.0
            if wd != 0.0:
                update += wd * data[i]
            data[i] -= lr * update

    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count
        mu = self.momentum
        for idx, p in enumerate(self.params):
            data = p.data
            grad = p.grad
            wd = self.weight_decay if p.decay else 0.0
            if self.is_muon[idx]:
                buf = self.m[idx]
                for i in range(len(buf)):
                    br = buf[i]
                    gr = grad[i]
                    for j in range(len(br)):
                        br[j] = mu * br[j] + gr[j]
                orth = _newton_schulz_update(buf, self.ns_steps)
                for i in range(len(data)):
                    dr = data[i]
                    orow = orth[i]
                    grow = grad[i]
                    for j in range(len(dr)):
                        upd = orow[j]
                        if self.cautious and upd * grow[j] <= 0.0:
                            upd = 0.0
                        dr[j] -= self.lr * (upd + wd * dr[j])
            elif data and isinstance(data[0], list):
                for i in range(len(data)):
                    self._update_adam_vec(
                        data[i], grad[i], self.m[idx][i], self.v[idx][i],
                        self.lr, wd, bc1, bc2,
                    )
            else:
                self._update_adam_vec(
                    data, grad, self.m[idx], self.v[idx], self.lr, wd, bc1, bc2
                )

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


def _lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 0:
        return base_lr
    warmup_steps = max(0, min(warmup_steps, total_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_model(
    model: ModernTransformer,
    data: Sequence[int],
    steps: int = 100,
    batch_size: int = 4,
    seq_len: int = 24,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    optimizer: str = "adamw",
    cautious: bool = True,
    warmup_steps: int | None = None,
    grad_clip: float = 1.0,
    seed: int = 123,
    log_every: int = 0,
    log_fn=print,
) -> list[float]:
    """Train a language model on a token sequence.  Returns per-step total loss."""
    if len(data) <= seq_len:
        raise ValueError("data must be longer than seq_len")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be >= 1")
    if warmup_steps is None:
        warmup_steps = max(1, min(10, steps // 10))
    rng = random.Random(seed)
    params = model.parameters()
    if optimizer == "muon":
        opt: Any = Muon(params, lr=lr, weight_decay=weight_decay, cautious=cautious)
    elif optimizer == "adamw":
        opt = AdamW(params, lr=lr, weight_decay=weight_decay, cautious=cautious)
    else:
        raise ValueError("optimizer must be 'muon' or 'adamw'")
    history: list[float] = []
    n_data = len(data)

    for step in range(steps):
        model.zero_grad()
        loss_sum = 0.0
        for _ in range(batch_size):
            start = rng.randrange(0, n_data - seq_len)
            x = list(data[start:start + seq_len])
            y = list(data[start + 1:start + seq_len + 1])
            logits = model.forward(x)
            ce, g = cross_entropy_loss(logits, y)
            # The language-model gradient and the indexer KL gradient go to
            # separate parameters.  MoE aux gradients are added in backward.
            model.backward(g)
            loss_sum += ce + model.last_aux_loss + model.last_indexer_loss
        inv_b = 1.0 / batch_size
        for p in params:
            _scale_grads(p.grad, inv_b)
        clip_grad_norm(params, grad_clip)
        opt.lr = _lr_at(step, steps, lr, warmup_steps)
        opt.step()
        model.update_router_biases()
        if model.config.qk_clip_tau > 0.0:
            model.apply_qk_clip(model.config.qk_clip_tau)
        mean_loss = loss_sum * inv_b
        history.append(mean_loss)
        if log_every and ((step + 1) % log_every == 0 or step == 0 or step + 1 == steps):
            log_fn(f"  step {step + 1:4d}/{steps}  loss {mean_loss:.4f}  lr {opt.lr:.2e}")
    model.zero_grad()
    return history


def sample_next_token(
    logits: Sequence[float],
    rng: random.Random,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seen_tokens: Sequence[int] | None = None,
) -> int:
    """Sample one token from raw logits with temperature, top-k, top-p, and penalty."""
    row = list(logits)
    if seen_tokens and repetition_penalty != 1.0:
        penalty = repetition_penalty
        for tok in set(seen_tokens):
            if 0 <= tok < len(row):
                if row[tok] > 0:
                    row[tok] /= penalty
                else:
                    row[tok] *= penalty
    if temperature <= 0.0:
        return max(range(len(row)), key=lambda i: (row[i], -i))

    scaled = [v / temperature for v in row]
    # Work with sorted probabilities; this supports top-k and top-p together.
    order = sorted(range(len(scaled)), key=lambda i: (-scaled[i], i))
    if top_k > 0:
        order = order[:min(top_k, len(order))]
    m = max(scaled[i] for i in order)
    exps = [math.exp(scaled[i] - m) for i in order]
    total = sum(exps)
    probs = [v / total for v in exps]
    if 0.0 < top_p < 1.0:
        kept: list[float] = []
        cum = 0.0
        for p in probs:
            kept.append(p)
            cum += p
            if cum >= top_p:
                break
        order = order[:len(kept)]
        total = sum(kept)
        probs = [p / total for p in kept]
    r = rng.random()
    cum = 0.0
    for idx, p in zip(order, probs):
        cum += p
        if r <= cum:
            return idx
    return order[-1]


def generate(
    model: ModernTransformer,
    prompt: Sequence[int],
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int = 0,
    use_cache: bool = True,
    stop_token: int | None = None,
) -> list[int]:
    """Autoregressive generation from a prompt token list.  Returns full sequence."""
    if not prompt:
        raise ValueError("prompt must not be empty")
    rng = random.Random(seed)
    tokens = list(prompt)
    generated: list[int] = []
    cache = KVCache(model.config.n_layers) if use_cache else None

    logits = model.forward(tokens, cache=cache)
    for _ in range(max_new_tokens):
        next_tok = sample_next_token(
            logits[-1],
            rng,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seen_tokens=tokens,
        )
        tokens.append(next_tok)
        generated.append(next_tok)
        if stop_token is not None and next_tok == stop_token:
            break
        if cache is not None:
            logits = model.forward([next_tok], cache=cache)
        else:
            logits = model.forward(tokens)
    return generated


# =============================================================================
# 4. Checkpoints and a character tokenizer for the demos
# =============================================================================


def save_checkpoint(
    model: ModernTransformer,
    path: str | Path,
    chars: Sequence[str] | None = None,
) -> None:
    payload = {
        "format": "modern-transformer-v1",
        "config": model.config.to_dict(),
        "state": {p.name: p.data for p in model.parameters()},
        "chars": list(chars) if chars is not None else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint(path: str | Path) -> tuple[ModernTransformer, list[str] | None]:
    """Load a checkpoint made by save_checkpoint.  Only load trusted files."""
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict) or payload.get("format") != "modern-transformer-v1":
        raise ValueError("not a modern-transformer-v1 checkpoint")
    cfg = TransformerConfig.from_dict(payload["config"])
    model = ModernTransformer(cfg, seed=0)
    state = payload["state"]
    params = {p.name: p for p in model.parameters()}
    missing = [name for name in params if name not in state]
    if missing:
        raise ValueError(f"checkpoint is missing parameters: {missing[:5]}")
    for name, p in params.items():
        p.data = copy.deepcopy(state[name])
        p.grad = _zeros_like(p.data)
    chars = payload.get("chars")
    return model, (list(chars) if chars is not None else None)


class CharTokenizer:
    """Minimal character-level tokenizer for the built-in demos."""

    def __init__(self, chars: Sequence[str]) -> None:
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = list(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(list(text))

    @classmethod
    def from_chars(cls, chars: Sequence[str]) -> "CharTokenizer":
        """Rebuild the exact saved character order of a checkpoint."""
        tok = cls.__new__(cls)
        tok.chars = list(chars)
        tok.stoi = {ch: i for i, ch in enumerate(tok.chars)}
        tok.itos = list(tok.chars)
        return tok

    def encode(self, text: str, fallback: int = 0) -> list[int]:
        return [self.stoi.get(ch, fallback) for ch in text]

    def decode(self, tokens: Iterable[int]) -> str:
        out: list[str] = []
        for tok in tokens:
            if 0 <= tok < len(self.itos):
                out.append(self.itos[tok])
            else:
                out.append("?")
        return "".join(out)


# =============================================================================
# 5. Self-tests and benchmark
# =============================================================================


def _max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    best = 0.0
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            best = max(best, abs(x - y))
    return best


def _causal_test(model: ModernTransformer, rng: random.Random) -> float:
    n = min(8, model.config.max_seq_len)
    tokens = [rng.randrange(model.config.vocab_size) for _ in range(n)]
    logits1 = model.forward(tokens)
    changed = list(tokens)
    changed[-1] = (changed[-1] + 1) % model.config.vocab_size
    logits2 = model.forward(changed)
    # Prefix positions 0..n-2 must be identical; the last position may change.
    return _max_abs_diff(logits1[:-1], logits2[:-1])


def _cache_equivalence(model: ModernTransformer, rng: random.Random, n: int = 16, split: int = 5) -> float:
    tokens = [rng.randrange(model.config.vocab_size) for _ in range(n)]
    full = model.forward(tokens)
    cache = KVCache(model.config.n_layers)
    prefill = model.forward(tokens[:split], cache=cache)
    collected = [prefill[-1]]
    for tok in tokens[split:]:
        out = model.forward([tok], cache=cache)
        collected.append(out[-1])
    return _max_abs_diff(full[split - 1:], collected)


def _grad_check(
    model: ModernTransformer,
    rng: random.Random,
    eps: float = 1e-5,
    max_params: int = 60,
) -> tuple[float, int]:
    """Central finite-difference check on parameters sampled from every group."""
    cfg = model.config
    n = 5
    tokens = [rng.randrange(cfg.vocab_size) for _ in range(n)]
    targets = [rng.randrange(cfg.vocab_size) for _ in range(n)]

    def objective(indexer_only: bool = False) -> float:
        logits = model.forward(tokens)
        if indexer_only:
            return model.last_indexer_loss
        ce, _ = cross_entropy_loss(logits, targets)
        return ce + model.last_aux_loss

    # All params once for analytic gradient.
    model.zero_grad()
    logits = model.forward(tokens)
    _, g = cross_entropy_loss(logits, targets)
    model.backward(g)

    # Sample across every differentiable parameter.  The MoE routing bias is a
    # non-differentiable controller updated by a rule, so skip it.  Indexer KL
    # gradients are checked against the KL loss alone; all other parameters are
    # checked against CE + aux (the KL target is detached for them).
    candidates = [p for p in model.parameters() if not p.name.endswith(".router_bias")]
    sampled: list[tuple[Parameter, tuple[int, ...]]] = []
    if candidates and max_params > 0:
        if len(candidates) <= max_params:
            base = max_params // len(candidates)
            extra = max_params % len(candidates)
            for idx, p in enumerate(candidates):
                count = base + (1 if idx < extra else 0)
                for pos in _sample_positions(p, count, rng):
                    sampled.append((p, pos))
        else:
            for p in rng.sample(candidates, max_params):
                pos = _sample_positions(p, 1, rng)[0]
                sampled.append((p, pos))

    def get_val(p: Parameter, pos: tuple[int, ...]) -> float:
        x: Any = p.data
        for idx in pos:
            x = x[idx]
        return float(x)

    def set_val(p: Parameter, pos: tuple[int, ...], value: float) -> None:
        x: Any = p.data
        for idx in pos[:-1]:
            x = x[idx]
        x[pos[-1]] = value

    def get_grad(p: Parameter, pos: tuple[int, ...]) -> float:
        x: Any = p.grad
        for idx in pos:
            x = x[idx]
        return float(x)

    worst = 0.0
    for p, pos in sampled:
        orig = get_val(p, pos)
        indexer_param = ".idx_" in p.name
        set_val(p, pos, orig + eps)
        lp = objective(indexer_param)
        set_val(p, pos, orig - eps)
        lm = objective(indexer_param)
        set_val(p, pos, orig)
        num = (lp - lm) / (2.0 * eps)
        ana = get_grad(p, pos)
        denom = max(1.0, abs(num), abs(ana))
        err = abs(num - ana) / denom
        worst = max(worst, err)
    # Restore analytic gradients (finite-difference forwards overwrote module caches).
    model.zero_grad()
    logits = model.forward(tokens)
    _, g = cross_entropy_loss(logits, targets)
    model.backward(g)
    return worst, len(sampled)


def _sample_positions(p: Parameter, count: int, rng: random.Random) -> list[tuple[int, ...]]:
    """Pick up to `count` distinct flat coordinates from a 1-D or 2-D parameter."""
    count = min(count, _count_scalars(p.data))
    if count <= 0:
        return []
    if isinstance(p.data[0], list):
        rows, cols = len(p.data), len(p.data[0])
        total = rows * cols
        picks = rng.sample(range(total), count)
        return [(idx // cols, idx % cols) for idx in picks]
    total = len(p.data)
    picks = rng.sample(range(total), count)
    return [(idx,) for idx in picks]


def _count_scalars(x: Any) -> int:
    if isinstance(x, list):
        return sum(_count_scalars(v) for v in x)
    return 1


def run_selftest(verbose: bool = True) -> bool:
    """Run causality, KV-cache equivalence, and gradient checks."""
    def say(*args: Any) -> None:
        if verbose:
            print(*args)

    ok = True
    rng = random.Random(7)

    say("Self-test 1/8: causality (a future token must not change past logits)")
    cfg = make_preset("tiny")
    cfg.vocab_size = 32
    cfg.max_seq_len = 24
    cfg.sliding_window = 8
    cfg.global_attention_every = 2
    model = ModernTransformer(cfg, seed=3)
    diff = _causal_test(model, rng)
    passed = diff == 0.0
    ok = ok and passed
    say(f"  max prefix difference = {diff:.3e}  {'PASS' if passed else 'FAIL'}")

    say("Self-test 2/8: KV-cache decode equals full forward (GQA, gate, sinks, sliding window, MoE)")
    diff = _cache_equivalence(model, rng, n=18, split=5)
    passed = diff < 1e-9
    ok = ok and passed
    say(f"  max logit difference  = {diff:.3e}  {'PASS' if passed else 'FAIL'}")

    say("Self-test 3/8: KV-cache equivalence with YaRN + partial RoPE + MQA")
    cfg_long = make_preset("long")
    cfg_long.vocab_size = 32
    cfg_long.n_layers = 2
    cfg_long.d_model = 32
    cfg_long.n_heads = 4
    cfg_long.n_kv_heads = 1
    cfg_long.head_dim = 8
    cfg_long.d_ff = 64
    cfg_long.sliding_window = 6
    cfg_long.global_attention_every = 2
    cfg_long.max_seq_len = 64
    cfg_long.rope_original_max_seq_len = 16
    model_long = ModernTransformer(cfg_long, seed=4)
    diff = _cache_equivalence(model_long, rng, n=20, split=7)
    passed = diff < 1e-9
    ok = ok and passed
    say(f"  max logit difference  = {diff:.3e}  {'PASS' if passed else 'FAIL'}")

    say("Self-test 4/8: finite-difference gradients (full tiny GQA model with MoE)")
    cfg_grad = make_preset("tiny")
    cfg_grad.vocab_size = 16
    cfg_grad.d_model = 16
    cfg_grad.n_layers = 2
    cfg_grad.n_heads = 2
    cfg_grad.n_kv_heads = 1
    cfg_grad.head_dim = 8
    cfg_grad.d_ff = 24
    cfg_grad.moe_d_ff = 12
    cfg_grad.n_experts = 3
    cfg_grad.n_experts_per_tok = 2
    cfg_grad.max_seq_len = 16
    cfg_grad.sliding_window = 6
    cfg_grad.global_attention_every = 2
    cfg_grad.attn_logit_softcap = 12.0
    cfg_grad.final_logit_softcap = 10.0
    cfg_grad.router_aux_loss_coef = 0.05
    cfg_grad.attention_block_size = 2
    model_grad = ModernTransformer(cfg_grad, seed=5)
    worst, nchecked = _grad_check(model_grad, rng, eps=1e-5, max_params=96)
    passed = worst < 3e-3
    ok = ok and passed
    say(f"  checked {nchecked} coordinates; worst relative error = {worst:.3e}  {'PASS' if passed else 'FAIL'}")

    say("Self-test 5/8: hard-switch checks (MHA/MQA, untied embeddings, no sinks, linear/NTK RoPE)")
    # MHA with no sinks, untied embeddings, dense SwiGLU, NTK scaling, zero-init residual.
    c = TransformerConfig(
        vocab_size=17,
        d_model=16,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        head_dim=4,
        attention_type="gqa",
        d_ff=24,
        max_seq_len=16,
        qk_norm=False,
        attention_sink=False,
        tie_embeddings=False,
        rope_scaling="ntk",
        rope_factor=4.0,
        moe_layers=(),
        sliding_window=0,
        attention_block_size=3,
        zero_init_residual=True,
    )
    m2 = ModernTransformer(c, seed=6)
    diff = _cache_equivalence(m2, rng, n=12, split=4)
    passed = diff < 1e-9
    # Linear RoPE, MQA, no softcap, all-MoE layers.
    c3 = TransformerConfig(
        vocab_size=17,
        d_model=16,
        n_layers=1,
        n_heads=4,
        n_kv_heads=1,
        head_dim=4,
        d_ff=24,
        max_seq_len=16,
        qk_norm=True,
        attention_sink=True,
        tie_embeddings=True,
        attention_type="gqa",
        attn_output_gate=False,
        rope_scaling="linear",
        rope_factor=2.0,
        partial_rotary_factor=0.5,
        moe_layers=(-1,),
        n_experts=2,
        n_experts_per_tok=1,
        n_shared_experts=0,
        moe_d_ff=8,
        sliding_window=4,
        attention_block_size=2,
    )
    m3 = ModernTransformer(c3, seed=7)
    diff3 = _cache_equivalence(m3, rng, n=12, split=3)
    passed = passed and diff3 < 1e-9
    ok = ok and passed
    say(f"  MHA/no-sink/untied diff = {diff:.3e}; MQA/linear/partial diff = {diff3:.3e}  {'PASS' if passed else 'FAIL'}")

    say("Self-test 6/8: MLA + DSA + gated attention cache equivalence (dense and top-k)")
    cfg_mla = TransformerConfig(
        vocab_size=17,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        max_seq_len=16,
        attention_type="mla",
        attn_output_gate=True,
        qk_norm=True,
        attention_sink=True,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        sparse_attention="dsa",
        dsa_top_k=16,          # all visible keys selected -> smooth gradients below
        indexer_n_heads=2,
        indexer_head_dim=4,
        indexer_loss_coef=0.5,
        moe_layers=(1,),
        n_experts=2,
        n_experts_per_tok=1,
        n_shared_experts=0,
        moe_d_ff=12,
        router_aux_loss_coef=0.02,
        router_bias_update_speed=0.01,
        sliding_window=6,
        global_attention_every=2,
        attention_block_size=2,
        qk_clip_tau=0.5,
        attn_logit_softcap=12.0,
        final_logit_softcap=10.0,
        tie_embeddings=True,
    )
    model_mla = ModernTransformer(cfg_mla, seed=8)
    diff_mla = _cache_equivalence(model_mla, rng, n=12, split=4)
    cfg_sparse = copy.deepcopy(cfg_mla)
    cfg_sparse.dsa_top_k = 3
    model_sparse = ModernTransformer(cfg_sparse, seed=9)
    diff_sparse = _cache_equivalence(model_sparse, rng, n=14, split=5)
    passed = diff_mla < 1e-9 and diff_sparse < 1e-9
    ok = ok and passed
    say(
        f"  MLA dense-selection diff = {diff_mla:.3e}; top-3 sparse diff = {diff_sparse:.3e}"
        f"  {'PASS' if passed else 'FAIL'}"
    )

    say("Self-test 7/8: finite-difference gradients (MLA + DSA indexer + gate + MoE + bias rule)")
    worst_mla, nchecked_mla = _grad_check(model_mla, rng, eps=1e-5, max_params=120)
    bias_ok = False
    moe_layer = model_mla.layers[1].ffn
    if isinstance(moe_layer, MoEFFN) and moe_layer.router_bias is not None:
        before = list(moe_layer.router_bias.data)
        moe_layer._load_accum = [4, 0]  # expert 0 overloaded, expert 1 underloaded
        changed = moe_layer.update_bias()
        after = list(moe_layer.router_bias.data)
        bias_ok = changed and after[0] < before[0] and after[1] > before[1]
    pass_grad = worst_mla < 3e-3
    passed = pass_grad and bias_ok
    ok = ok and passed
    say(
        f"  checked {nchecked_mla} coordinates; worst relative error = {worst_mla:.3e};"
        f" bias rule {'ok' if bias_ok else 'bad'}  {'PASS' if passed else 'FAIL'}"
    )

    say("Self-test 8/8: QK-Clip bounds MLA peak logits and a Muon step is finite")
    model_clip = ModernTransformer(cfg_mla, seed=11)
    clip_tokens = [rng.randrange(cfg_mla.vocab_size) for _ in range(6)]
    model_clip.forward(clip_tokens)
    tau = 1e-4
    clipped_layers = model_clip.apply_qk_clip(tau)
    model_clip.forward(clip_tokens)
    peaks = [max(layer.attn.max_logits) for layer in model_clip.layers]
    clip_ok = clipped_layers >= 1 and max(peaks) <= tau * 1.000001 + 1e-9
    p = Parameter([[1.0, -0.5], [0.25, 0.75]], "muon_test", decay=False)
    before_muon = [row[:] for row in p.data]
    p.grad = [[1.0, 0.0], [0.0, -1.0]]
    opt_muon = Muon([p], lr=0.05, momentum=0.0, weight_decay=0.0)
    opt_muon.step()
    muon_ok = all(math.isfinite(v) for row in p.data for v in row) and p.data != before_muon
    passed = clip_ok and muon_ok
    ok = ok and passed
    say(
        f"  clipped layers = {clipped_layers}, peak after clip = {max(peaks):.3e};"
        f" muon finite/moved = {muon_ok}  {'PASS' if passed else 'FAIL'}"
    )

    say(f"Self-test result: {'ALL PASS' if ok else 'FAILED'}")
    return ok


def run_benchmark(preset: str = "tiny", prompt_len: int = 24, decode_tokens: int = 24) -> None:
    cfg = make_preset(preset)
    model = ModernTransformer(cfg, seed=1)
    rng = random.Random(2)
    prompt = [rng.randrange(cfg.vocab_size) for _ in range(min(prompt_len, cfg.max_seq_len))]
    print(model.summary())

    # Forward timing.
    model.forward(prompt)
    t0 = time.perf_counter()
    reps = 3
    for _ in range(reps):
        model.forward(prompt)
    fwd_ms = (time.perf_counter() - t0) * 1000.0 / reps

    # Cached decode.
    cache = KVCache(cfg.n_layers)
    t0 = time.perf_counter()
    logits = model.forward(prompt, cache=cache)
    prefill_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(decode_tokens):
        tok = max(range(len(logits[-1])), key=lambda i: logits[-1][i])
        logits = model.forward([tok], cache=cache)
    cached_s = time.perf_counter() - t0

    # Uncached decode (recompute the whole prefix every step).
    tokens = list(prompt)
    logits = model.forward(tokens)
    t0 = time.perf_counter()
    for _ in range(decode_tokens):
        tok = max(range(len(logits[-1])), key=lambda i: logits[-1][i])
        tokens.append(tok)
        logits = model.forward(tokens)
    uncached_s = time.perf_counter() - t0

    print("\nBenchmark (wall clock, includes Python overhead; use for relative comparison only)")
    print(f"  forward, {len(prompt)} tokens       : {fwd_ms:.2f} ms")
    print(f"  prefill cache, {len(prompt)} tokens : {prefill_s * 1000.0:.2f} ms")
    print(f"  cached decode, {decode_tokens} steps : {cached_s * 1000.0:.2f} ms  ({decode_tokens / cached_s:.1f} tok/s)")
    print(f"  uncached decode, {decode_tokens} steps: {uncached_s * 1000.0:.2f} ms  ({decode_tokens / uncached_s:.1f} tok/s)")
    print(f"  decode speedup from KV cache    : {uncached_s / cached_s:.2f}x")
    print(f"  cached KV values currently held : {cache.n_elements():,}")


# =============================================================================
# 6. Built-in demo corpus and CLI commands
# =============================================================================


# The demo overfits one repeated sentence.  That keeps the tiny model's
# training time short and makes it obvious when the full loop works.
DEMO_CORPUS = "the cat sat on the mat.\n" * 12


def cmd_demo(args: argparse.Namespace) -> int:
    data = DEMO_CORPUS
    tok = CharTokenizer.from_text(data)
    cfg = make_preset(args.preset)
    cfg.vocab_size = len(tok.chars)
    # Keep the demo quick unless the user asks for a larger run.
    steps = args.steps
    batch_size = args.batch_size
    seq_len = min(args.seq_len, cfg.max_seq_len, len(data) - 2)
    print(f"Demo corpus: {len(data)} chars, {len(tok.chars)} unique characters")
    print(f"Tokenizer characters: {''.join(tok.chars)!r}")
    model = ModernTransformer(cfg, seed=args.seed)
    print(model.summary())
    print(
        f"\nTraining: steps={steps} batch={batch_size} seq_len={seq_len} lr={args.lr}"
        f" optimizer={args.optimizer} cautious={not args.no_cautious}"
    )
    print("  (A tiny model memorizes one repeated sentence; this checks the loop, not language quality.)")

    token_data = tok.encode(data)
    t0 = time.perf_counter()
    history = train_model(
        model,
        token_data,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=args.lr,
        optimizer=args.optimizer,
        cautious=not args.no_cautious,
        warmup_steps=max(1, steps // 10),
        seed=args.seed + 1,
        log_every=max(1, steps // 6),
    )
    elapsed = time.perf_counter() - t0
    first = sum(history[:max(1, len(history) // 10)]) / max(1, len(history) // 10)
    last = sum(history[-max(1, len(history) // 10):]) / max(1, len(history) // 10)
    print(f"Done in {elapsed:.1f}s.  Loss: {first:.3f} -> {last:.3f} (window averages)")

    print("\nGreedy generation (10 tokens):")
    greedy = generate(model, tok.encode("the cat "), max_new_tokens=10, temperature=0.0, use_cache=True)
    print("  " + ("the cat " + tok.decode(greedy)).replace("\n", "\\n"))
    print(f"\nSampled generation ({args.tokens} tokens, temperature=0.3, top_k=6, top_p=0.95):")
    sample = generate(
        model,
        tok.encode("the "),
        max_new_tokens=args.tokens,
        temperature=0.3,
        top_k=6,
        top_p=0.95,
        seed=args.seed + 99,
        use_cache=True,
    )
    print("  " + tok.decode(sample).replace("\n", "\\n"))

    if args.save:
        save_checkpoint(model, args.save, chars=tok.chars)
        print(f"\nSaved checkpoint to {args.save}")
        print(f"Try: python3 {Path(__file__).name} generate --checkpoint {args.save} --prompt 'the ' --tokens 80")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    path = Path(args.corpus_file)
    text = path.read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    cfg = make_preset(args.preset)
    if len(tok.chars) > args.max_vocab:
        print(f"Corpus has {len(tok.chars)} unique characters, more than --max-vocab {args.max_vocab}.")
        print("Use a smaller corpus or raise --max-vocab.  (This demo tokenizer is character-level.)")
        return 1
    cfg.vocab_size = len(tok.chars)
    model = ModernTransformer(cfg, seed=args.seed)
    print(f"Corpus: {len(text)} chars, vocabulary: {cfg.vocab_size} chars")
    print(model.summary())
    seq_len = min(args.seq_len, cfg.max_seq_len, len(text) - 2)
    token_data = tok.encode(text)
    t0 = time.perf_counter()
    history = train_model(
        model,
        token_data,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=seq_len,
        lr=args.lr,
        optimizer=args.optimizer,
        cautious=not args.no_cautious,
        seed=args.seed + 1,
        log_every=max(1, args.steps // 10),
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s; final loss {history[-1]:.4f}")
    if args.save:
        save_checkpoint(model, args.save, chars=tok.chars)
        print(f"Saved checkpoint to {args.save}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    model, chars = load_checkpoint(args.checkpoint)
    if chars is None:
        print("Checkpoint has no tokenizer characters; cannot decode text.")
        return 1
    tok = CharTokenizer.from_chars(chars)
    prompt_ids = tok.encode(args.prompt, fallback=0)
    if not prompt_ids:
        print("Prompt is empty after encoding.")
        return 1
    out = generate(
        model,
        prompt_ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        use_cache=not args.no_cache,
    )
    print(tok.decode(prompt_ids + out))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    cfg = make_preset(args.preset)
    model = ModernTransformer(cfg, seed=0)
    print(model.summary())
    if cfg.attention_type == "mla":
        assert cfg.kv_lora_rank is not None and cfg.qk_rope_head_dim is not None
        kv_per_token_per_layer = cfg.kv_lora_rank + cfg.qk_rope_head_dim
        if cfg.sparse_attention == "dsa":
            assert cfg.indexer_head_dim is not None
            kv_per_token_per_layer += cfg.indexer_head_dim
    else:
        kv_per_token_per_layer = 2 * cfg.n_kv_heads * cfg.head_dim
    n_global = sum(1 for i in range(cfg.n_layers) if cfg.layer_window(i) == 0)
    kv_per_token_global = n_global * kv_per_token_per_layer
    kv_per_token_all_global = model.kv_cache_elements_per_token()
    print(f"  KV values/token if all layers were global: {kv_per_token_all_global:,} "
          f"({kv_per_token_all_global * 2 * cfg.max_seq_len / (1024 * 1024):.2f} MiB at fp16, {cfg.max_seq_len} tokens)")
    print(f"  KV values/token on global layers only     : {kv_per_token_global:,}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    return 0 if run_selftest(verbose=True) else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    run_benchmark(args.preset, prompt_len=args.prompt_len, decode_tokens=args.tokens)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transformer_symbolic.py",
        description="Pure-Python Transformer with trainable symbolic constraints and checked proofs.",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("demo", help="train a tiny model on the built-in corpus and generate text")
    p.add_argument("--preset", default="mla", choices=["mla", "tiny", "moe", "long", "dense"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument(
        "--optimizer",
        default="adamw",
        choices=["adamw", "muon"],
        help="adamw (fast small CPU default) or muon (orthogonalized momentum)",
    )
    p.add_argument("--no-cautious", action="store_true", help="disable cautious update masking")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokens", type=int, default=60)
    p.add_argument("--save", default=None, help="optional checkpoint path")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("train", help="train on a UTF-8 text file (character tokenizer)")
    p.add_argument("--corpus-file", required=True)
    p.add_argument("--preset", default="mla", choices=["mla", "tiny", "moe", "long", "dense"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument(
        "--optimizer",
        default="adamw",
        choices=["adamw", "muon"],
        help="adamw (fast small CPU default) or muon (orthogonalized momentum)",
    )
    p.add_argument("--no-cautious", action="store_true", help="disable cautious update masking")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-vocab", type=int, default=256)
    p.add_argument("--save", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("generate", help="generate text from a saved checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="the ")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("inspect", help="print config, parameter counts, and KV-cache figures")
    p.add_argument("--preset", default="mla", choices=["mla", "tiny", "moe", "long", "dense"])
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("selftest", help="run causality, cache-equivalence, and gradient checks")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("benchmark", help="time forward and cached vs uncached decoding")
    p.add_argument("--preset", default="mla", choices=["mla", "tiny", "moe", "long", "dense"])
    p.add_argument("--prompt-len", type=int, default=24)
    p.add_argument("--tokens", type=int, default=24)
    p.set_defaults(func=cmd_benchmark)
    add_logic_commands(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["demo"]
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))


# =============================================================================
# 7. Neuro-symbolic research extension (standard library only)
# =============================================================================
# The exact executor and the differentiable training objective intentionally have
# different semantics. Neural probabilities NEVER become accepted facts here.
# Research background and limitations are documented in README.md.

import hashlib
import itertools
import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping


class LogicLimitError(RuntimeError):
    """A declared reasoning/compilation/decoding budget was exhausted."""


class UnsatisfiableConstraints(ValueError):
    """The Boolean constraint event is empty; no semantic-loss gradient exists."""


_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TERM_RE = re.compile(r"(?:\?[A-Za-z_][A-Za-z0-9_]*|[A-Za-z0-9_]+)\Z")
_ATOM_RE = re.compile(r"(~?)([A-Za-z_][A-Za-z0-9_]*)\(([^()]*)\)\Z")


@dataclass(frozen=True, order=True)
class Atom:
    """Function-free relational atom. ~p(a) is explicit negative evidence.

    Variables start with '?'. Constants are opaque symbols, NOT Python values.
    Explicit negation is not negation-as-failure; missing p does not imply ~p.
    """

    predicate: str
    terms: tuple[str, ...] = ()
    negative: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", tuple(self.terms))
        if not isinstance(self.predicate, str) or not _SYMBOL_RE.fullmatch(self.predicate):
            raise ValueError("invalid predicate name")
        if len(self.predicate) > 64 or len(self.terms) > 32:
            raise ValueError("predicate length/arity exceeds reference limits")
        if type(self.negative) is not bool:
            raise ValueError("negative must be bool")
        for term in self.terms:
            if not isinstance(term, str) or len(term) > 64 or not _TERM_RE.fullmatch(term):
                raise ValueError(f"invalid term: {term!r}")

    @property
    def ground(self) -> bool:
        return not any(t.startswith("?") for t in self.terms)

    @property
    def key(self) -> tuple[str, int, bool]:
        return self.predicate, len(self.terms), self.negative

    def opposite(self) -> "Atom":
        return Atom(self.predicate, self.terms, not self.negative)

    def substitute(self, bindings: Mapping[str, str]) -> "Atom":
        return Atom(self.predicate, tuple(bindings.get(t, t) for t in self.terms), self.negative)

    def __str__(self) -> str:
        return ("~" if self.negative else "") + self.predicate + "(" + ",".join(self.terms) + ")"


def parse_atom(text: str) -> Atom:
    if not isinstance(text, str):
        raise ValueError("atom must be a string")
    match = _ATOM_RE.fullmatch(text.strip())
    if not match:
        raise ValueError(f"expected p(a,?x) or ~p(a), got {text!r}")
    sign, pred, inner = match.groups()
    terms = tuple(t.strip() for t in inner.split(",")) if inner.strip() else ()
    return Atom(pred, terms, bool(sign))


def _split_atom_list(text: str) -> tuple[Atom, ...]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
        if depth < 0 or depth > 1:
            raise ValueError("unbalanced or nested terms; function symbols are unsupported")
    if depth:
        raise ValueError("unbalanced parentheses")
    parts.append(text[start:])
    return tuple(parse_atom(p) for p in parts)


@dataclass(frozen=True)
class HornRule:
    name: str
    head: Atom
    body: tuple[Atom, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))
        if not isinstance(self.name, str) or not _SYMBOL_RE.fullmatch(self.name):
            raise ValueError("rule needs a simple identifier")
        if not isinstance(self.head, Atom) or any(not isinstance(a, Atom) for a in self.body):
            raise ValueError("rules contain Atom objects")
        if len(self.body) > 32:
            raise ValueError("at most 32 premises per reference rule")
        head_vars = {t for t in self.head.terms if t.startswith("?")}
        body_vars = {t for a in self.body for t in a.terms if t.startswith("?")}
        if not head_vars <= body_vars:
            raise ValueError("unsafe rule: every head variable must occur in a body atom")
        if len(self.variables) > 32:
            raise ValueError("too many rule variables")

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(sorted({t for a in (self.head,) + self.body for t in a.terms if t.startswith("?")}))

    def __str__(self) -> str:
        return f"{self.name}: {self.head}" + (" :- " + ", ".join(map(str, self.body)) if self.body else "") + "."


@dataclass(frozen=True)
class LogicProgram:
    """Immutable, function-free Horn program with explicit signed predicates."""

    facts: tuple[Atom, ...]
    rules: tuple[HornRule, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "facts", tuple(sorted(set(self.facts))))
        object.__setattr__(self, "rules", tuple(sorted(self.rules, key=lambda r: r.name)))
        if any(not isinstance(a, Atom) or not a.ground for a in self.facts):
            raise ValueError("all input facts must be ground atoms")
        if len({r.name for r in self.rules}) != len(self.rules):
            raise ValueError("duplicate rule name")
        arities: dict[str, int] = {}
        for atom in itertools.chain(self.facts, *(r.body + (r.head,) for r in self.rules)):
            old = arities.setdefault(atom.predicate, len(atom.terms))
            if old != len(atom.terms):
                raise ValueError(f"inconsistent arity for {atom.predicate}")

    @classmethod
    def parse(cls, text: str) -> "LogicProgram":
        """One fact/rule per line, # comments, optional final period. Never eval."""
        facts: list[Atom] = []
        rules: list[HornRule] = []
        for line_no, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            line = line[:-1].rstrip() if line.endswith(".") else line
            try:
                if ":-" in line:
                    lhs, rhs = line.split(":-", 1)
                    if ":" not in lhs:
                        raise ValueError("rule must be named: rule_id: head :- body")
                    name, head = lhs.split(":", 1)
                    rules.append(HornRule(name.strip(), parse_atom(head.strip()), _split_atom_list(rhs)))
                elif ":" in line:
                    name, head = line.split(":", 1)
                    rules.append(HornRule(name.strip(), parse_atom(head.strip()), ()))
                else:
                    facts.append(parse_atom(line))
            except ValueError as exc:
                raise ValueError(f"line {line_no}: {exc}") from exc
        return cls(tuple(facts), tuple(rules))

    @property
    def fingerprint(self) -> str:
        payload = {"semantics": "signed-horn-v1", "facts": [str(a) for a in self.facts],
                   "rules": [str(r) for r in self.rules]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def without_fact(self, fact: Atom | str) -> "LogicProgram":
        """Counterfactual/retraction: build a NEW program and recompute, never reuse stale proofs."""
        fact = parse_atom(fact) if isinstance(fact, str) else fact
        if fact not in self.facts:
            raise ValueError("cannot remove a fact that is not an input assumption")
        return LogicProgram(tuple(a for a in self.facts if a != fact), self.rules)


@dataclass(frozen=True)
class ProofStep:
    atom: Atom
    rule: str | None = None
    parents: tuple[int, ...] = ()
    bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "bindings", tuple(tuple(pair) for pair in self.bindings))


@dataclass(frozen=True)
class ProofCertificate:
    program_hash: str
    query: Atom
    steps: tuple[ProofStep, ...]
    root: int

    def to_dict(self) -> dict[str, Any]:
        return {"format": "horn-proof-v1", "program_hash": self.program_hash,
                "query": str(self.query), "root": self.root,
                "steps": [{"atom": str(s.atom), "rule": s.rule, "parents": list(s.parents),
                           "bindings": [list(p) for p in s.bindings]} for s in self.steps]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], max_steps: int = 100000) -> "ProofCertificate":
        if data.get("format") != "horn-proof-v1":
            raise ValueError("unsupported certificate format")
        raw = data["steps"]
        if not isinstance(raw, list) or len(raw) > max_steps:
            raise ValueError("invalid certificate size")
        return cls(data["program_hash"], parse_atom(data["query"]),
                   tuple(ProofStep(parse_atom(s["atom"]), s["rule"], tuple(s["parents"]),
                                   tuple(tuple(x) for x in s["bindings"])) for s in raw), data["root"])


@dataclass(frozen=True)
class VerificationReport:
    valid: bool
    reason: str
    checked_steps: int


def _check_proof_step(program: LogicProgram, rules: Mapping[str, HornRule],
                      step: ProofStep, previous: Sequence[ProofStep]) -> None:
    """Small checking kernel: no neural scores and no forward-search algorithm."""
    if not isinstance(step.atom, Atom) or not step.atom.ground:
        raise ValueError("proof conclusion must be ground")
    if step.rule is None:
        if step.parents or step.bindings or step.atom not in program.facts:
            raise ValueError("untrusted axiom or malformed fact step")
        return
    if step.rule not in rules:
        raise ValueError("unknown rule")
    rule = rules[step.rule]
    if len(step.parents) != len(rule.body):
        raise ValueError("wrong number of premises")
    if any(type(i) is not int or i < 0 or i >= len(previous) for i in step.parents):
        raise ValueError("premise must refer to an earlier proof step")
    bindings = dict(step.bindings)
    if len(bindings) != len(step.bindings) or set(bindings) != set(rule.variables):
        raise ValueError("incomplete, extra, or duplicate substitution")
    if any(not isinstance(v, str) or v.startswith("?") or not _TERM_RE.fullmatch(v)
           for v in bindings.values()):
        raise ValueError("substitution must map variables to constant symbols")
    if rule.head.substitute(bindings) != step.atom:
        raise ValueError("conclusion does not follow from the stated substitution")
    for template, parent in zip(rule.body, step.parents):
        if template.substitute(bindings) != previous[parent].atom:
            raise ValueError("stated premise does not match the rule")


def verify_proof(program: LogicProgram, proof: ProofCertificate,
                 max_steps: int = 100000) -> VerificationReport:
    """Replay a proof against THIS program; its own claimed assumptions are not trusted."""
    checked = 0
    try:
        if proof.program_hash != program.fingerprint:
            raise ValueError("knowledge-base revision mismatch")
        if not proof.query.ground:
            raise ValueError("query must be ground")
        if not 0 < len(proof.steps) <= max_steps:
            raise ValueError("empty or oversized certificate")
        if type(proof.root) is not int or not 0 <= proof.root < len(proof.steps):
            raise ValueError("bad root index")
        rules = {r.name: r for r in program.rules}
        previous: list[ProofStep] = []
        for step in proof.steps:
            _check_proof_step(program, rules, step, previous)
            previous.append(step)
            checked += 1
        if proof.steps[proof.root].atom != proof.query:
            raise ValueError("root proves a different query")
        return VerificationReport(True, "accepted", checked)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return VerificationReport(False, str(exc), checked)


@dataclass(frozen=True)
class LogicLimits:
    max_facts: int = 20000
    max_rounds: int = 200
    max_join_attempts: int = 1000000
    max_frontier: int = 20000

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError("logic limits must be positive integers")


@dataclass(frozen=True)
class SaturationReport:
    complete: bool
    reason: str
    fact_count: int
    rounds: int
    join_attempts: int


class DatalogEngine:
    """Semi-naive finite signed-Horn evaluation with checked provenance.

    Completeness is claimed only after a fixpoint. Budget exits retain sound
    evidence but MUST NOT be interpreted as evidence of non-entailment.
    Strongly negated predicates are separate relations: contradictions do not
    trigger explosion. No functions, negation-as-failure, arithmetic or equality.
    """

    def __init__(self, program: LogicProgram, limits: LogicLimits | None = None) -> None:
        self.program = program
        self.limits = limits or LogicLimits()
        self._rules = {r.name: r for r in program.rules}
        self._steps: list[ProofStep] = []
        self._known: dict[Atom, int] = {}
        self._index: dict[tuple[str, int, bool], list[Atom]] = defaultdict(list)
        self.join_attempts = 0
        self.rounds = 0
        self.complete = False
        self.stop_reason = "not_started"
        for fact in program.facts:
            self._insert(ProofStep(fact))
        for rule in program.rules:
            if not rule.body:
                self.apply(ProofStep(rule.head, rule.name))

    @property
    def facts(self) -> frozenset[Atom]:
        return frozenset(self._known)

    def _insert(self, step: ProofStep) -> bool:
        if step.atom in self._known:
            return False
        if len(self._known) >= self.limits.max_facts:
            raise LogicLimitError("max_facts")
        self._known[step.atom] = len(self._steps)
        self._steps.append(step)
        self._index[step.atom.key].append(step.atom)
        self.complete = False
        return True

    def apply(self, step: ProofStep) -> bool:
        """Accept only an actual licensed inference. Never execute code in model text."""
        _check_proof_step(self.program, self._rules, step, self._steps)
        return self._insert(step)

    def _match_rule(self, rule: HornRule, anchor: int | None = None,
                    delta_index: Mapping[tuple[str, int, bool], Sequence[Atom]] | None = None):
        if not rule.body:
            return
        # Bind using smaller relations first; parent order stays the rule's order.
        def relation(i: int) -> Sequence[Atom]:
            source = delta_index if i == anchor else self._index
            return source.get(rule.body[i].key, ()) if source is not None else ()
        order = sorted(range(len(rule.body)), key=lambda i: (len(relation(i)), i))
        parents = [-1] * len(rule.body)

        def visit(depth: int, env: dict[str, str]):
            if depth == len(order):
                yield ProofStep(rule.head.substitute(env), rule.name, tuple(parents), tuple(sorted(env.items())))
                return
            slot = order[depth]
            template = rule.body[slot]
            for fact in relation(slot):
                if self.join_attempts >= self.limits.max_join_attempts:
                    raise LogicLimitError("max_join_attempts")
                self.join_attempts += 1
                local = dict(env)
                good = True
                for t, value in zip(template.terms, fact.terms):
                    if t.startswith("?"):
                        if t in local and local[t] != value:
                            good = False
                            break
                        local[t] = value
                    elif t != value:
                        good = False
                        break
                if good:
                    parents[slot] = self._known[fact]
                    yield from visit(depth + 1, local)
        yield from visit(0, {})

    def _frontier(self, delta: set[Atom] | None = None) -> list[ProofStep]:
        delta_index: dict[tuple[str, int, bool], list[Atom]] = defaultdict(list)
        if delta is not None:
            for atom in sorted(delta):
                delta_index[atom.key].append(atom)
        candidates: dict[tuple[Any, ...], ProofStep] = {}
        for rule in self.program.rules:
            anchors = range(len(rule.body)) if delta is not None else (None,)
            for anchor in anchors:
                if anchor is not None and not delta_index.get(rule.body[anchor].key):
                    continue
                for step in self._match_rule(rule, anchor, delta_index):
                    if step.atom in self._known:
                        continue
                    key = (str(step.atom), step.rule, step.parents, step.bindings)
                    if key not in candidates:
                        if len(candidates) >= self.limits.max_frontier:
                            raise LogicLimitError("max_frontier")
                        candidates[key] = step
        return [candidates[k] for k in sorted(candidates)]

    def frontier(self) -> list[ProofStep]:
        """Complete applicable frontier, or explicit budget error; never silently top-k prune."""
        return self._frontier()

    def saturate(self) -> SaturationReport:
        delta = set(self._known)
        self.complete = False
        self.stop_reason = "max_rounds"
        try:
            for _ in range(self.limits.max_rounds):
                self.rounds += 1
                candidates = self._frontier(delta)
                next_delta: set[Atom] = set()
                for step in candidates:
                    if self.apply(step):
                        next_delta.add(step.atom)
                if not next_delta:
                    self.complete = True
                    self.stop_reason = "fixpoint"
                    break
                delta = next_delta
        except LogicLimitError as exc:
            self.stop_reason = str(exc)
        return SaturationReport(self.complete, self.stop_reason, len(self._known),
                                self.rounds, self.join_attempts)

    def query(self, atom: Atom | str) -> dict[str, Any]:
        atom = parse_atom(atom) if isinstance(atom, str) else atom
        if not atom.ground:
            raise ValueError("queries must be ground")
        pos, neg = atom in self._known, atom.opposite() in self._known
        status = "both" if pos and neg else "entailed" if pos else "refuted" if neg else "unknown"
        return {"query": str(atom), "evidence_status": status,
                "positive_evidence": pos, "negative_evidence": neg,
                "complete": self.complete, "stop_reason": self.stop_reason}

    def certificate(self, query: Atom | str) -> ProofCertificate:
        query = parse_atom(query) if isinstance(query, str) else query
        if query not in self._known:
            raise ValueError("no established proof for this query")
        root = self._known[query]
        needed: set[int] = set()
        todo = [root]
        while todo:
            idx = todo.pop()
            if idx not in needed:
                needed.add(idx)
                todo.extend(self._steps[idx].parents)
        ids = sorted(needed)  # Earlier parents ensure a topological order.
        remap = {old: new for new, old in enumerate(ids)}
        steps = tuple(ProofStep(self._steps[i].atom, self._steps[i].rule,
                                tuple(remap[p] for p in self._steps[i].parents),
                                self._steps[i].bindings) for i in ids)
        cert = ProofCertificate(self.program.fingerprint, query, steps, remap[root])
        check = verify_proof(self.program, cert)
        if not check.valid:
            raise RuntimeError(f"internal certificate error: {check.reason}")
        return cert

    def proof_text(self, query: Atom | str) -> str:
        proof = self.certificate(query)
        lines = []
        for i, step in enumerate(proof.steps):
            why = "input assumption" if step.rule is None else f"{step.rule} from {list(step.parents)}"
            lines.append(f"{i}: {step.atom}   [{why}]")
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# Boolean knowledge compilation and exact differentiable semantic loss
# -----------------------------------------------------------------------------


def _normalize_cnf(clauses: Iterable[Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    out: set[tuple[int, ...]] = set()
    for clause in clauses:
        lits = set(clause)
        if not lits:
            return ((),)
        if any(-lit in lits for lit in lits):
            continue
        out.add(tuple(sorted(lits, key=lambda v: (abs(v), v))))
    return tuple(sorted(out, key=lambda c: (len(c), c)))


def _softplus_scalar(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def _logaddexp_scalar(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


@dataclass(frozen=True)
class SemanticLossResult:
    loss: float
    log_probability: float
    probability: float
    gradient_logits: tuple[float, ...]
    conditional_marginals: tuple[float, ...]


class BooleanTheory:
    """Named Boolean variables and CNF (1-based signed integer literals).

    This is classical Boolean constraint semantics, NOT Datalog least-model
    semantics. Signed Datalog atoms become distinct Boolean variables. Logical
    consistency between p and ~p is added only when explicitly requested.
    """

    def __init__(self, names: Sequence[str], clauses: Iterable[Iterable[int]]) -> None:
        self.names = tuple(names)
        if len(set(self.names)) != len(self.names) or any(not isinstance(s, str) or not s for s in self.names):
            raise ValueError("Boolean variable names must be unique nonempty strings")
        raw = tuple(tuple(c) for c in clauses)
        for clause in raw:
            if any(type(lit) is not int or lit == 0 or abs(lit) > len(self.names) for lit in clause):
                raise ValueError("CNF literals must be nonzero integer indices within names")
        self.clauses = _normalize_cnf(raw)

    def compile(self, max_nodes: int = 50000, max_states: int = 100000) -> "CompiledBooleanTheory":
        return CompiledBooleanTheory(self, max_nodes=max_nodes, max_states=max_states)

    def satisfies(self, assignment: Sequence[bool]) -> bool:
        if len(assignment) != len(self.names) or any(type(v) is not bool for v in assignment):
            raise ValueError("one Boolean value per named variable is required")
        return all(any(assignment[abs(lit) - 1] == (lit > 0) for lit in clause) for clause in self.clauses)

    @classmethod
    def from_program(cls, program: LogicProgram, *, assert_facts: bool = True,
                     require_consistency: bool = False, max_groundings: int = 10000,
                     max_atoms: int = 128) -> "BooleanTheory":
        """Explicit active-domain grounding; refuses excessive expansions.

        Horn clauses do not encode least-model minimality. Never use their
        marginals as probability of a Datalog proof. No closed-world negatives.
        """
        if max_groundings < 1 or max_atoms < 1:
            raise ValueError("grounding budgets must be positive")
        constants = sorted({t for a in itertools.chain(program.facts,
                           *(r.body + (r.head,) for r in program.rules))
                           for t in a.terms if not t.startswith("?")})
        atoms = set(program.facts)
        ground_rules: list[tuple[Atom, tuple[Atom, ...]]] = []
        count = 0
        for rule in program.rules:
            vars_ = rule.variables
            for values in itertools.product(constants, repeat=len(vars_)):
                count += 1
                if count > max_groundings:
                    raise LogicLimitError("max_groundings")
                env = dict(zip(vars_, values))
                head = rule.head.substitute(env)
                body = tuple(a.substitute(env) for a in rule.body)
                atoms.update((head,) + body)
                if len(atoms) > max_atoms:
                    raise LogicLimitError("max_atoms")
                ground_rules.append((head, body))
        if len(atoms) > max_atoms:
            raise LogicLimitError("max_atoms")
        ordered = sorted(atoms, key=str)
        index = {a: i + 1 for i, a in enumerate(ordered)}
        clauses: list[tuple[int, ...]] = []
        if assert_facts:
            clauses.extend((index[a],) for a in program.facts)
        for head, body in ground_rules:
            clauses.append(tuple(-index[a] for a in body) + (index[head],))
        if require_consistency:
            for atom in ordered:
                if not atom.negative and atom.opposite() in index:
                    clauses.append((-index[atom], -index[atom.opposite()]))
        return cls([str(a) for a in ordered], clauses)


class CompiledBooleanTheory:
    """Reduced ordered BDD + log-domain WMC + reverse-mode exact derivatives.

    Exact means the finite Boolean semantics, up to floating-point arithmetic;
    compilation can be exponential. Resource exhaustion raises, never fabricates
    UNSAT. The Bernoulli prior is explicitly factorized across named atoms.
    """

    def __init__(self, theory: BooleanTheory, max_nodes: int = 50000,
                 max_states: int = 100000) -> None:
        if max_nodes < 2 or max_states < 1:
            raise ValueError("invalid BDD budget")
        if len(theory.names) > 128:
            raise LogicLimitError("reference BDD supports at most 128 named variables")
        self.theory = theory
        self.nvars = len(theory.names)
        self.nodes: list[tuple[int, int, int] | None] = [None, None]  # false, true
        unique: dict[tuple[int, int, int], int] = {}
        memo: dict[tuple[tuple[int, ...], ...], int] = {}
        states = 0

        def build(cnf: tuple[tuple[int, ...], ...]) -> int:
            nonlocal states
            if not cnf:
                return 1
            if cnf == ((),):
                return 0
            if cnf in memo:
                return memo[cnf]
            states += 1
            if states > max_states:
                raise LogicLimitError("BDD max_states")
            variable = min(abs(lit) for clause in cnf for lit in clause)

            def restrict(value: bool) -> tuple[tuple[int, ...], ...]:
                chosen = variable if value else -variable
                return _normalize_cnf(tuple(lit for lit in clause if lit != -chosen)
                                      for clause in cnf if chosen not in clause)
            low, high = build(restrict(False)), build(restrict(True))
            if low == high:
                result = low
            else:
                key = (variable - 1, low, high)
                if key not in unique:
                    if len(self.nodes) >= max_nodes:
                        raise LogicLimitError("BDD max_nodes")
                    unique[key] = len(self.nodes)
                    self.nodes.append(key)
                result = unique[key]
            memo[cnf] = result
            return result

        self.root = build(theory.clauses)
        self.compile_states = states

    @property
    def satisfiable(self) -> bool:
        return self.root != 0

    def weighted_model_count(self, probabilities: Sequence[float]) -> float:
        if len(probabilities) != self.nvars or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("one probability in [0,1] per atom is required")
        values = [0.0, 1.0]
        for node in self.nodes[2:]:
            assert node is not None
            v, low, high = node
            p = probabilities[v]
            values.append((1 - p) * values[low] + p * values[high])
        return values[self.root]

    def semantic_loss(self, logits: Sequence[float]) -> SemanticLossResult:
        if len(logits) != self.nvars or any(not math.isfinite(z) for z in logits):
            raise ValueError("one finite logit per atom is required")
        if self.root == 0:
            raise UnsatisfiableConstraints("constraints are UNSAT; correct the theory, not the weights")
        logp = [-_softplus_scalar(-z) for z in logits]
        logq = [-_softplus_scalar(z) for z in logits]
        probabilities = [_sigmoid(z) for z in logits]
        values = [NEG_INF, 0.0]
        for node in self.nodes[2:]:
            assert node is not None
            v, low, high = node
            values.append(_logaddexp_scalar(logq[v] + values[low], logp[v] + values[high]))
        logz = values[self.root]
        # Reverse derivatives of log Z. BDD IDs are child-before-parent.
        adjoint = [0.0] * len(self.nodes)
        adjoint[self.root] = 1.0
        grad = [0.0] * self.nvars
        for idx in range(len(self.nodes) - 1, 1, -1):
            if adjoint[idx] == 0.0 or values[idx] == NEG_INF:
                continue
            node = self.nodes[idx]
            assert node is not None
            v, low, high = node
            w_low = math.exp(logq[v] + values[low] - values[idx]) if values[low] != NEG_INF else 0.0
            w_high = math.exp(logp[v] + values[high] - values[idx]) if values[high] != NEG_INF else 0.0
            a = adjoint[idx]
            grad[v] += a * (probabilities[v] - w_high)
            adjoint[low] += a * w_low
            adjoint[high] += a * w_high
        posterior = tuple(min(1.0, max(0.0, p - g)) for p, g in zip(probabilities, grad))
        return SemanticLossResult(-logz, logz, math.exp(logz), tuple(grad), posterior)

    def map_assignment(self, logits: Sequence[float]) -> tuple[tuple[bool, ...], float]:
        """Most likely complete satisfying assignment, NOT an entailed statement."""
        if len(logits) != self.nvars or any(not math.isfinite(z) for z in logits):
            raise ValueError("one finite logit per atom is required")
        if self.root == 0:
            raise UnsatisfiableConstraints("no satisfying assignment")
        logp = [-_softplus_scalar(-z) for z in logits]
        logq = [-_softplus_scalar(z) for z in logits]
        free = [max(p, q) for p, q in zip(logp, logq)]
        prefix = [0.0]
        for val in free:
            prefix.append(prefix[-1] + val)

        def nextvar(idx: int) -> int:
            if idx < 2:
                return self.nvars
            node = self.nodes[idx]
            assert node is not None
            return node[0]

        best = [NEG_INF, 0.0]
        choices = [False, False]
        for node in self.nodes[2:]:
            assert node is not None
            v, low, high = node
            a = logq[v] + prefix[nextvar(low)] - prefix[v + 1] + best[low]
            b = logp[v] + prefix[nextvar(high)] - prefix[v + 1] + best[high]
            choose = b > a
            best.append(b if choose else a)
            choices.append(choose)
        values = [z > 0 for z in logits]
        idx = self.root
        while idx >= 2:
            node = self.nodes[idx]
            assert node is not None
            v, low, high = node
            values[v] = choices[idx]
            idx = high if choices[idx] else low
        result = tuple(values)
        if not self.theory.satisfies(result):
            raise RuntimeError("internal MAP assignment failed exact recheck")
        return result, prefix[nextvar(self.root)] + best[self.root]

    def counterexample(self, name: str, claimed_value: bool = True) -> dict[str, bool] | None:
        """A model refuting a claim, or None if no countermodel exists.

        UNSAT premises raise instead of reporting vacuous entailment.
        """
        if not self.satisfiable:
            raise UnsatisfiableConstraints("inconsistent premises; entailment is not reported")
        if type(claimed_value) is not bool:
            raise ValueError("claim value must be Boolean")
        index = self.theory.names.index(name) + 1
        opposite = -index if claimed_value else index
        candidate = BooleanTheory(self.theory.names, self.theory.clauses + ((opposite,),)).compile()
        if not candidate.satisfiable:
            return None
        values, _ = candidate.map_assignment([0.0] * self.nvars)
        return dict(zip(self.theory.names, values))


# -----------------------------------------------------------------------------
# Neural/logic fusion: semantic gradients really enter the supplied Transformer.
# -----------------------------------------------------------------------------


class NeuroSymbolicModel:
    """A named predicate bottleneck on the final input token's hidden state.

    The head is trainable and the semantic-loss gradient reaches the original
    token embeddings/attention/FFN through ModernTransformer.backward(g_hidden=).
    Predicted probabilities are proposals, not asserted facts. This wrapper does
    not pretend that arbitrary natural language has been correctly formalized.
    """

    def __init__(self, model: ModernTransformer, atom_names: Sequence[str], seed: int = 0) -> None:
        names = tuple(atom_names)
        if not names or len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("provide unique, nonempty predicate names")
        self.model = model
        self.atom_names = names
        self.logic_head = Linear(model.config.d_model, len(names), random.Random(seed),
                                 model.config.init_std, "symbolic.predicate_head")
        self._logits: list[list[float]] | None = None
        self._atom_logits: list[float] | None = None
        self._forward_ctx: dict[str, Any] | None = None
        self._used_backward = False

    def parameters(self) -> list[Parameter]:
        return self.model.parameters() + self.logic_head.parameters()

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def forward(self, tokens: Sequence[int]) -> dict[str, Any]:
        self._logits = self.model.forward(tokens)
        ctx = self.model._ctx
        assert ctx is not None
        self._atom_logits = self.logic_head.forward([ctx["hidden_states"][-1]])[0]
        self._forward_ctx = ctx
        self._used_backward = False
        return {"lm_logits": self._logits, "atom_logits": list(self._atom_logits),
                "atom_probabilities": dict(zip(self.atom_names, map(_sigmoid, self._atom_logits)))}

    def loss_backward(self, *, targets: Sequence[int] | None = None,
                      atom_labels: Mapping[str, bool] | None = None,
                      constraints: CompiledBooleanTheory | None = None,
                      lm_weight: float = 1.0, label_weight: float = 1.0,
                      semantic_weight: float = 1.0) -> dict[str, float]:
        if self._logits is None or self._atom_logits is None or self._forward_ctx is None:
            raise RuntimeError("call forward before loss_backward")
        if self.model._ctx is not self._forward_ctx:
            raise RuntimeError("another model.forward overwrote the manual-backprop cache")
        if self._used_backward:
            raise RuntimeError("call forward again before a second backward")
        weights = (lm_weight, label_weight, semantic_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("loss weights must be finite and nonnegative")
        if targets is None and not atom_labels and constraints is None:
            raise ValueError("at least one training objective is required")
        logits, z = self._logits, self._atom_logits
        lm_loss = 0.0
        g_logits = [[0.0] * len(row) for row in logits]
        if targets is not None:
            if len(targets) != len(logits):
                raise ValueError("one LM target per input token is required")
            lm_loss, g_logits = cross_entropy_loss(logits, targets)
            for row in g_logits:
                for j in range(len(row)):
                    row[j] *= lm_weight
        atom_grad = [0.0] * len(z)
        label_loss = 0.0
        if atom_labels:
            if not set(atom_labels) <= set(self.atom_names):
                raise ValueError("unknown atom in labels")
            if any(type(v) is not bool for v in atom_labels.values()):
                raise ValueError("atom labels must be Boolean, not confidence values")
            inv = 1.0 / len(atom_labels)
            for name, label in atom_labels.items():
                j = self.atom_names.index(name)
                label_loss += (_softplus_scalar(-z[j]) if label else _softplus_scalar(z[j])) * inv
                atom_grad[j] += label_weight * (_sigmoid(z[j]) - int(label)) * inv
        semantic_loss = 0.0
        log_probability = 0.0
        if constraints is not None:
            if constraints.theory.names != self.atom_names:
                raise ValueError("constraint names/order must exactly match the predicate head")
            result = constraints.semantic_loss(z)
            semantic_loss, log_probability = result.loss, result.log_probability
            for j, g in enumerate(result.gradient_logits):
                atom_grad[j] += semantic_weight * g
        # Validate all objectives before modifying gradients.
        g_last = self.logic_head.backward([atom_grad])[0]
        g_hidden = [[0.0] * self.model.config.d_model for _ in logits]
        g_hidden[-1] = g_last
        self.model.backward(g_logits, g_hidden=g_hidden)
        self._used_backward = True
        aux = self.model.last_aux_loss + self.model.last_indexer_loss
        return {"loss": lm_weight * lm_loss + label_weight * label_loss + semantic_weight * semantic_loss + aux,
                "lm_loss": lm_loss, "label_loss": label_loss, "semantic_loss": semantic_loss,
                "constraint_log_probability": log_probability, "auxiliary_loss": aux}

    def save(self, path: str | Path) -> None:
        """Safe JSON WEIGHTS snapshot. Does not claim optimizer/resume state."""
        payload = {"format": "neurosymbolic-weights-v1", "config": self.model.config.to_dict(),
                   "atom_names": list(self.atom_names),
                   "parameters": {p.name: p.data for p in self.parameters()}}
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NeuroSymbolicModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "neurosymbolic-weights-v1":
            raise ValueError("unsupported neuro-symbolic checkpoint")
        model = cls(ModernTransformer(TransformerConfig.from_dict(payload["config"]), seed=0),
                    payload["atom_names"])
        saved = payload["parameters"]
        if set(saved) != {p.name for p in model.parameters()}:
            raise ValueError("checkpoint parameter names do not match")

        def validate_shape(actual: Any, template: Any) -> None:
            if isinstance(template, list):
                if not isinstance(actual, list) or len(actual) != len(template):
                    raise ValueError("checkpoint tensor shape mismatch")
                for a, b in zip(actual, template):
                    validate_shape(a, b)
            elif type(actual) not in (int, float) or not math.isfinite(actual):
                raise ValueError("checkpoint tensors must contain finite numbers")
        for p in model.parameters():
            validate_shape(saved[p.name], p.data)
            p.data = saved[p.name]
            p.zero_grad()
        return model


# -----------------------------------------------------------------------------
# Constrained inference actions: neural choice, symbolic acceptance.
# -----------------------------------------------------------------------------


class ByteTokenizer:
    """Deterministic UTF-8 bytes, no pretrained tokenizer and no unknown-token fallback."""
    vocab_size = 256

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(tokens: Iterable[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="strict")


class TokenTrie:
    """Finite, prefix-free language of permitted token sequences."""
    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self.children: dict[int, TokenTrie] = {}
        self.terminal = False
        if not sequences:
            raise ValueError("no allowed continuations")
        for sequence in sequences:
            if not sequence:
                raise ValueError("empty continuation is unsupported")
            node = self
            for token in sequence:
                if type(token) is not int or token < 0:
                    raise ValueError("token IDs must be nonnegative integers")
                if node.terminal:
                    raise ValueError("continuations must be prefix-free; include a terminator")
                if token not in node.children:
                    child = object.__new__(TokenTrie)
                    child.children, child.terminal = {}, False
                    node.children[token] = child
                node = node.children[token]
            if node.children or node.terminal:
                raise ValueError("duplicate or non-prefix-free continuation")
            node.terminal = True


def constrained_generate(model: ModernTransformer, prompt: Sequence[int],
                         allowed: Sequence[Sequence[int]], *, max_new_tokens: int = 128,
                         temperature: float = 0.0, seed: int = 0) -> list[int]:
    """Decode exactly one whitelisted continuation. Budget failure never accepts a prefix."""
    if not prompt:
        raise ValueError("prompt must not be empty")
    if max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("invalid decoding budget or temperature")
    if any(t >= model.config.vocab_size for seq in allowed for t in seq):
        raise ValueError("allowed token outside model vocabulary")
    longest = max((len(seq) for seq in allowed), default=0)
    if longest > max_new_tokens:
        raise LogicLimitError("continuation exceeds max_new_tokens")
    if len(prompt) + longest > model.config.max_seq_len:
        raise LogicLimitError("prompt plus action exceeds configured context; no silent truncation")
    node = TokenTrie(allowed)
    cache = KVCache(model.config.n_layers)
    logits = model.forward(prompt, cache=cache)[-1]
    rng = random.Random(seed)
    generated: list[int] = []
    while not node.terminal:
        choices = sorted(node.children)
        scores = [logits[i] for i in choices]
        if any(not math.isfinite(z) for z in scores):
            raise ValueError("nonfinite allowed-token logits")
        chosen = choices[sample_next_token(scores, rng, temperature=temperature)]
        generated.append(chosen)
        node = node.children[chosen]
        if not node.terminal:
            logits = model.forward([chosen], cache=cache)[-1]
    return generated


class TransformerProofPolicy:
    """Select a legal inference by finite-language decoding through the uploaded model.

    The input includes the full current state and candidate list. Oversized
    contexts are rejected rather than dropping premises. An untrained model is
    still an untrained policy; legal decoding alone is not learned reasoning.
    """

    def __init__(self, model: ModernTransformer, tokenizer: Any | None = None,
                 max_candidates: int = 128) -> None:
        self.model = model
        self.tokenizer = tokenizer or ByteTokenizer()
        self.max_candidates = max_candidates

    def __call__(self, engine: DatalogEngine, goal: Atom, choices: Sequence[ProofStep]) -> int:
        if not choices or len(choices) > self.max_candidates:
            raise LogicLimitError("empty or oversized neural action frontier")
        rows = [f"GOAL {goal}", "FACTS " + " ".join(map(str, sorted(engine.facts))),
                "RULES " + " ".join(map(str, engine.program.rules))]
        for i, step in enumerate(choices):
            rows.append(f"{i}: {step.atom} BY {step.rule} {dict(step.bindings)}")
        prompt = "\n".join(rows) + "\nCHOOSE "
        options = [f"{i}\n" for i in range(len(choices))]

        def encode_exact(text: str) -> list[int]:
            tokens = self.tokenizer.encode(text)
            if self.tokenizer.decode(tokens) != text:
                raise ValueError("tokenizer would silently lose symbolic information")
            return tokens
        encoded = [encode_exact(s) for s in options]
        result = constrained_generate(self.model, encode_exact(prompt), encoded,
                                      max_new_tokens=max(map(len, encoded)))
        return encoded.index(result)


@dataclass(frozen=True)
class GuidedProofResult:
    status: str
    steps_taken: int
    certificate: ProofCertificate | None
    reason: str


def guided_prove(engine: DatalogEngine, query: Atom | str,
                 policy: Callable[[DatalogEngine, Atom, Sequence[ProofStep]], int],
                 max_steps: int = 100) -> GuidedProofResult:
    """Neural/rule-policy scheduled proof construction. No hidden oracle fallback."""
    goal = parse_atom(query) if isinstance(query, str) else query
    if not goal.ground or max_steps < 0:
        raise ValueError("ground query and nonnegative max_steps are required")
    count = 0
    try:
        while count < max_steps:
            if goal in engine.facts:
                return GuidedProofResult("proved", count, engine.certificate(goal), "checked_certificate")
            choices = engine.frontier()
            if not choices:
                engine.complete, engine.stop_reason = True, "fixpoint"
                return GuidedProofResult("not_derived", count, None, "complete_fixpoint_not_false")
            selected = policy(engine, goal, choices)
            if type(selected) is not int or not 0 <= selected < len(choices):
                return GuidedProofResult("rejected", count, None, "policy returned an invalid action index")
            engine.apply(choices[selected])
            count += 1
        if goal in engine.facts:
            return GuidedProofResult("proved", count, engine.certificate(goal), "checked_certificate")
        return GuidedProofResult("incomplete", count, None, "max_steps")
    except LogicLimitError as exc:
        return GuidedProofResult("incomplete", count, None, str(exc))


# -----------------------------------------------------------------------------
# Runnable demos and CLI integration
# -----------------------------------------------------------------------------


LOGIC_DEMO_PROGRAM = """\
member(unit7).
blocked(unit9).
r1: registered(?x) :- member(?x).
r2: recorded(?x) :- registered(?x).
r3: ~eligible(?x) :- blocked(?x).
"""


def cmd_logic_demo(args: argparse.Namespace) -> int:
    program = LogicProgram.parse(LOGIC_DEMO_PROGRAM)
    engine = DatalogEngine(program)
    print(json.dumps(asdict(engine.saturate()), indent=2))
    print(json.dumps(engine.query("recorded(unit7)"), indent=2))
    proof = engine.certificate("recorded(unit7)")
    print(engine.proof_text("recorded(unit7)"))
    print("Independent proof replay:", verify_proof(program, proof))
    print("Open-world missing evidence:", engine.query("eligible(unit8)"))
    print("Explicit negative evidence:", engine.query("eligible(unit9)"))
    revised = program.without_fact("member(unit7)")
    other = DatalogEngine(revised)
    other.saturate()
    print("After withdrawing member(unit7):", other.query("recorded(unit7)"))
    print("Old proof under new assumptions:", verify_proof(revised, proof))
    theory = BooleanTheory(("member", "registered", "recorded"), ((-1, 2), (-2, 3)))
    compiled = theory.compile()
    result = compiled.semantic_loss([2.0, -2.0, -2.0])
    print("Semantic loss (factorized prior, not proof confidence):", asdict(result))
    print("Constraint-satisfying MAP assignment:", compiled.map_assignment([2.0, -2.0, -2.0]))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(proof.to_dict(), indent=2), encoding="utf-8")
    return 0


def cmd_logic_solve(args: argparse.Namespace) -> int:
    program = LogicProgram.parse(Path(args.program).read_text(encoding="utf-8"))
    engine = DatalogEngine(program, LogicLimits(max_facts=args.max_facts,
                                               max_rounds=args.max_rounds,
                                               max_join_attempts=args.max_joins))
    report = engine.saturate()
    answer = engine.query(args.query)
    payload: dict[str, Any] = {"answer": answer, "execution": asdict(report),
                               "program_hash": program.fingerprint}
    for key, query in (("positive_proof", parse_atom(args.query)),
                       ("negative_proof", parse_atom(args.query).opposite())):
        if query in engine.facts:
            payload[key] = engine.certificate(query).to_dict()
    print(json.dumps(payload, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if report.complete else 2


def cmd_logic_verify(args: argparse.Namespace) -> int:
    program = LogicProgram.parse(Path(args.program).read_text(encoding="utf-8"))
    data = json.loads(Path(args.certificate).read_text(encoding="utf-8"))
    proof = ProofCertificate.from_dict(data)
    result = verify_proof(program, proof)
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.valid else 1


def cmd_logic_train_demo(args: argparse.Namespace) -> int:
    if args.steps < 1:
        raise ValueError("steps must be positive")
    theory = BooleanTheory(("member", "registered", "recorded"), ((-1, 2), (-2, 3))).compile()
    cfg = TransformerConfig(vocab_size=8, d_model=12, n_layers=1, n_heads=2,
                            n_kv_heads=1, head_dim=6, d_ff=24, max_seq_len=16,
                            attention_type="gqa", qk_norm=False, attention_sink=False,
                            attn_output_gate=False)
    hybrid = NeuroSymbolicModel(ModernTransformer(cfg, seed=args.seed), theory.theory.names, seed=args.seed + 1)
    opt = AdamW(hybrid.parameters(), lr=0.02, weight_decay=0.0)
    history: list[dict[str, float]] = []
    print("Toy optimization check only: two examples, no held-out/generalization claim.")
    for step in range(args.steps):
        total = 0.0
        hybrid.zero_grad()
        for token, truth in ((0, True), (1, False)):
            hybrid.forward([token])
            metrics = hybrid.loss_backward(atom_labels={name: truth for name in hybrid.atom_names},
                                            constraints=theory, semantic_weight=0.3)
            total += metrics["loss"]
        for p in hybrid.parameters():
            _scale_grads(p.grad, 0.5)
        clip_grad_norm(hybrid.parameters(), 1.0)
        opt.step()
        hybrid.model.update_router_biases()
        if hybrid.model.config.qk_clip_tau > 0:
            hybrid.model.apply_qk_clip(hybrid.model.config.qk_clip_tau)
        history.append({"step": step + 1, "mean_loss": total / 2})
        if step == 0 or step + 1 == args.steps or (step + 1) % max(1, args.steps // 5) == 0:
            print(f"step={step + 1} loss={total / 2:.6f}")
    for token in (0, 1):
        out = hybrid.forward([token])
        result = theory.semantic_loss(out["atom_logits"])
        print(json.dumps({"input_token": token, "proposed_probabilities": out["atom_probabilities"],
                          "constraint_probability": result.probability}, indent=2))
    if args.save:
        hybrid.save(args.save)
        print(f"Saved inference weights (not optimizer resume state): {args.save}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(history, indent=2), encoding="utf-8")
    return 0


def add_logic_commands(sub: Any) -> None:
    p = sub.add_parser("logic-demo", help="checked Horn reasoning, retraction, and semantic-loss demo")
    p.add_argument("--json-out", default=None, help="write the standalone proof certificate")
    p.set_defaults(func=cmd_logic_demo)
    p = sub.add_parser("logic-solve", help="saturate a signed Horn program and export evidence")
    p.add_argument("--program", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--json-out", default=None)
    p.add_argument("--max-facts", type=int, default=20000)
    p.add_argument("--max-rounds", type=int, default=200)
    p.add_argument("--max-joins", type=int, default=1000000)
    p.set_defaults(func=cmd_logic_solve)
    p = sub.add_parser("logic-verify", help="independently replay a standalone proof certificate")
    p.add_argument("--program", required=True)
    p.add_argument("--certificate", required=True)
    p.set_defaults(func=cmd_logic_verify)
    p = sub.add_parser("logic-train-demo", help="train the actual Transformer through a symbolic bottleneck")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save", default=None)
    p.add_argument("--json-out", default=None)
    p.set_defaults(func=cmd_logic_train_demo)


__all__ += ["Atom", "parse_atom", "HornRule", "LogicProgram", "ProofStep", "ProofCertificate",
            "verify_proof", "VerificationReport", "LogicLimits", "DatalogEngine", "SaturationReport",
            "BooleanTheory", "CompiledBooleanTheory", "SemanticLossResult", "NeuroSymbolicModel",
            "ByteTokenizer", "TokenTrie", "constrained_generate", "TransformerProofPolicy",
            "guided_prove", "GuidedProofResult", "LogicLimitError", "UnsatisfiableConstraints"]



if __name__ == "__main__":
    raise SystemExit(main())
