# Copyright (c) 2026 STARGO Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""A compact, correct Swin Transformer encoder (paper §3.2: 4-layer, 8-head).

Implements windowed multi-head self-attention with learnable relative position
bias and cyclic window shifting, following the reference Swin formulation
(Liu et al., 2021). The board is padded so the token grid is divisible by the
window size; attention is O((W^2)^2) per window rather than over the whole
board, which is the point of the Swin design.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def window_partition(x: Tensor, window_size: int) -> Tensor:
    """(B, H, W, C) with H,W divisible by window_size -> (B*nW, W, W, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows: Tensor, window_size: int, B: int, H: int, W: int) -> Tensor:
    """(B*nW, W, W, C) -> (B, H, W, C)."""
    return (
        windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(B, H, W, -1)
    )


def build_attn_mask(H: int, W: int, window_size: int, shift: int, device: torch.device) -> Tensor:
    """Attention mask for a cyclically shifted window partition.

    Returns shape (num_windows, window_size^2, window_size^2) with -100.0 where a
    query and key fall in different windows after the shift (0.0 otherwise).
    """
    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (slice(0, -window_size), slice(-window_size, -shift), slice(-shift, None))
    w_slices = (slice(0, -window_size), slice(-window_size, -shift), slice(-shift, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
    return attn_mask


class WindowAttention(nn.Module):
    """Windowed multi-head attention with learned relative position bias."""

    def __init__(self, dim: int, window_size: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # Relative position bias table: (2*Wh-1)*(2*Ww-1) entries, one vector per head.
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )

        # Compute fixed relative position index.
        # For a window_size x window_size window, relative positions range from
        # -(ws-1) to +(ws-1) in each dimension. We map (dr, dc) to index:
        #   idx = (dr + ws - 1) * (2*ws - 1) + (dc + ws - 1)
        # which ranges from 0 to (2*ws-1)² - 1.
        coords = torch.meshgrid(
            torch.arange(window_size), torch.arange(window_size), indexing="ij"
        )
        coords = torch.stack((coords[0], coords[1]), dim=-1).reshape(-1, 2)  # (W², 2)
        # relative_coords[i, j] = coords[j] - coords[i]
        relative_coords = coords[None, :, :] - coords[:, None, :]  # (W², W², 2)
        # Shift to [0, 2*ws-2] range
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        # Flatten to 1D index
        relative_position_index = (
            relative_coords[:, :, 0] * (2 * window_size - 1) + relative_coords[:, :, 1]
        ).long()  # (W², W²)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        """x: (B*nW, W^2, dim). mask: (nW, W^2, W^2) or None."""
        B_, L, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, L, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B_, heads, L, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Relative position bias.
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        )
        bias = bias.permute(2, 0, 1)  # (heads, L, L)
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, L, L)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, L, L)

        attn = self.softmax(attn)
        attn = (attn @ v).transpose(1, 2).reshape(B_, L, C)
        return self.proj(attn)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, shift_size: int = 0, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(0.0),
        )

    def forward(self, x: Tensor, H: int, W: int, attn_mask: Tensor | None) -> Tensor:
        B, L, C = x.shape
        assert L == H * W
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift.
        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted = x
        windows = window_partition(shifted, self.window_size)  # (B*nW, Ws, Ws, C)
        windows = windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(windows, attn_mask)  # (B*nW, Ws^2, C)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_back = window_reverse(attn_windows, self.window_size, B, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_back, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_back
        x = x.view(B, H * W, C)
        x = shortcut + x

        x = x + self.mlp(self.norm2(x))
        return x


class SwinEncoder(nn.Module):
    """Swin Transformer over the padded board, outputting a pooled feature vector."""

    def __init__(
        self,
        in_channels: int = 22,
        board: int = 19,
        dim: int = 192,
        depth: int = 4,
        num_heads: int = 8,
        window_size: int = 5,
        patch_size: int = 2,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        # Pad board so the post-patch grid is divisible by the window size.
        spatial = board + (-board % patch_size)  # 19 -> 20
        grid = spatial // patch_size  # 10
        assert grid % window_size == 0, f"grid {grid} not divisible by window {window_size}"
        self.grid = grid
        self.pad = spatial - board  # 1
        self.shift = window_size // 2

        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [
                SwinBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=self.shift if (i % 2 == 1) else 0,
                    mlp_ratio=mlp_ratio,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, C, board, board) -> (B, dim)."""
        if self.pad > 0:
            x = F.pad(x, (0, self.pad, 0, self.pad))
        x = self.patch_embed(x)  # (B, dim, grid, grid)
        x = x.flatten(2).transpose(1, 2)  # (B, grid^2, dim)
        H = W = self.grid

        for blk in self.blocks:
            # Standard Swin semantics (Liu et al., 2021): the cyclic-shift
            # mask applies only to shifted blocks; unshifted blocks have
            # aligned windows and must attend across the whole window
            # (mask=None). An earlier version let the mask persist across
            # iterations, leaking a shifted block's mask into the following
            # unshifted block — fixed 2026-12-12.
            attn_mask = None
            if blk.shift_size > 0:
                attn_mask = build_attn_mask(H, W, blk.window_size, blk.shift_size, x.device)
            x = blk(x, H, W, attn_mask)

        x = self.norm(x)
        return x.mean(dim=1)  # (B, dim) global average pooling
