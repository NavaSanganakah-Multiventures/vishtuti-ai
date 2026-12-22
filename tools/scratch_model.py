"""Experimental from-scratch causal decoder with bounded dilated SDPA.

This is not a standard pretrained architecture or full global attention.
The maximum position configuration is not a demonstrated context-quality score.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def apply_rope(x, theta, max_positions):
    # x: [batch, heads, tokens, head_dim]; no learned position table.
    length, head_dim = x.shape[-2:]
    if length > max_positions or head_dim % 2:
        raise ValueError("RoPE position limit or odd head dimension")
    positions = torch.arange(length, device=x.device, dtype=torch.float32)
    inv = theta ** (-torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    angle = positions[:, None] * inv[None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even*cos - odd*sin, even*sin + odd*cos), dim=-1).flatten(-2)


def bounded_dilated_attention(q, k, v, *, dilation, window, query_block, phase_group):
    """Causal same-phase local attention, using only bounded rectangular masks.

    For absolute positions i,j: j <= i, (i-j) % dilation == 0,
    and (i-j)//dilation < window. Padded phase tails are strictly future
    to every real query and removed after attention. No T x T mask.
    """
    batch, heads, tokens, dim = q.shape
    if tokens < 1 or min(dilation, window, query_block, phase_group) < 1:
        raise ValueError("Invalid attention bounds")
    if k.shape != v.shape or heads % k.shape[1] or k.shape[0] != batch or k.shape[2:] != (tokens, dim):
        raise ValueError("Incompatible attention tensors")
    phases = min(dilation, tokens)
    pad = (-tokens) % phases
    phase_len = (tokens + pad) // phases

    def interleave(x):
        # Group tokens by absolute position modulo dilation.
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        h = x.shape[1]
        return x.reshape(batch, h, phase_len, phases, dim).permute(0, 3, 1, 2, 4).reshape(
            batch*phases, h, phase_len, dim)

    qp, kp, vp = map(interleave, (q, k, v))
    repeat = heads // k.shape[1]
    phase_outputs = []
    for start_phase in range(0, batch*phases, phase_group):
        stop_phase = min(batch*phases, start_phase + phase_group)
        blocks = []
        for start in range(0, phase_len, query_block):
            stop = min(phase_len, start + query_block)
            left = max(0, start-window+1)
            query_index = torch.arange(start, stop, device=q.device)[:, None]
            key_index = torch.arange(left, stop, device=q.device)[None, :]
            difference = query_index - key_index
            allowed = (difference >= 0) & (difference < window)
            qb = qp[start_phase:stop_phase, :, start:stop, :]
            kb = kp[start_phase:stop_phase, :, left:stop, :]
            vb = vp[start_phase:stop_phase, :, left:stop, :]
            # Explicit per-block GQA expansion is portable across SDPA backends.
            if repeat != 1:
                kb = kb.repeat_interleave(repeat, dim=1)
                vb = vb.repeat_interleave(repeat, dim=1)
            blocks.append(F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=allowed, dropout_p=0.0, is_causal=False))
        phase_outputs.append(torch.cat(blocks, dim=2))
    phases_out = torch.cat(phase_outputs, dim=0)
    return phases_out.reshape(batch, phases, heads, phase_len, dim).permute(
        0, 2, 3, 1, 4).reshape(batch, heads, phase_len*phases, dim)[:, :, :tokens, :]


class RMSNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, config, dilation):
        super().__init__()
        hidden = config["hidden_size"]
        self.heads, self.kv_heads = config["num_heads"], config["num_kv_heads"]
        self.dim = hidden // self.heads
        self.q = nn.Linear(hidden, self.heads*self.dim, bias=False)
        self.k = nn.Linear(hidden, self.kv_heads*self.dim, bias=False)
        self.v = nn.Linear(hidden, self.kv_heads*self.dim, bias=False)
        self.o = nn.Linear(self.heads*self.dim, hidden, bias=False)
        self.config, self.dilation = config, dilation

    def forward(self, x):
        batch, tokens, _ = x.shape
        def heads(proj, n):
            return proj(x).reshape(batch, tokens, n, self.dim).transpose(1, 2)
        q = heads(self.q, self.heads)
        k = heads(self.k, self.kv_heads)
        v = heads(self.v, self.kv_heads)
        q = apply_rope(q, self.config["rope_theta"], self.config["max_position_embeddings"])
        k = apply_rope(k, self.config["rope_theta"], self.config["max_position_embeddings"])
        out = bounded_dilated_attention(q, k, v, dilation=self.dilation,
            window=self.config["window"], query_block=self.config["query_block"],
            phase_group=self.config["phase_group"])
        return self.o(out.transpose(1, 2).reshape(batch, tokens, -1))


class Block(nn.Module):
    def __init__(self, config, dilation):
        super().__init__()
        h, ff = config["hidden_size"], config["intermediate_size"]
        self.norm1, self.norm2 = RMSNorm(h), RMSNorm(h)
        self.attention = Attention(config, dilation)
        self.gate, self.up = nn.Linear(h, ff, bias=False), nn.Linear(h, ff, bias=False)
        self.down = nn.Linear(ff, h, bias=False)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        z = self.norm2(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))


class ScratchLM(nn.Module):
    """Randomly initialized decoder; tied token embedding/output projection."""
    def __init__(self, config, activation_checkpointing=True):
        super().__init__()
        self.config = dict(config)
        self.embedding = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = nn.ModuleList(Block(config, dilation) for dilation in config["dilations"])
        self.norm = RMSNorm(config["hidden_size"])
        self.activation_checkpointing = activation_checkpointing
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def hidden(self, input_ids):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config["max_position_embeddings"]:
            raise ValueError("Invalid token sequence length")
        x = self.embedding(input_ids)
        for layer in self.layers:
            if self.training and self.activation_checkpointing:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.norm(x)

    def forward(self, input_ids):
        # Short-probe output only; training uses chunked loss below.
        return F.linear(self.hidden(input_ids), self.embedding.weight)

    def next_token_loss(self, ids, block_tokens=128):
        """Predict every next token once, with bounded logits; no padding."""
        if ids.ndim != 2 or ids.shape[1] < 2 or block_tokens < 1:
            raise ValueError("Need at least two tokens for causal next-token loss")
        hidden = self.hidden(ids[:, :-1])
        targets = ids[:, 1:]
        def loss_block(hidden_chunk, target_chunk):
            logits = F.linear(hidden_chunk, self.embedding.weight)
            return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                   target_chunk.reshape(-1), reduction="sum")
        losses = []
        for start in range(0, targets.shape[1], block_tokens):
            stop = start + block_tokens
            args = (hidden[:, start:stop], targets[:, start:stop])
            if self.training and self.activation_checkpointing:
                losses.append(checkpoint(loss_block, *args, use_reentrant=False))
            else:
                losses.append(loss_block(*args))
        return torch.stack(losses).sum() / targets.numel()
