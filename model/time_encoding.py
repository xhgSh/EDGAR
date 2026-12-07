import torch
import numpy as np
from torch import nn


class CountEncode(torch.nn.Module):
    def __init__(self, dimension, hidden=None, **_deprecated):
        super(CountEncode, self).__init__()
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError('CountEncode dimension must be > 0')
        hidden = hidden if hidden is not None else max(self.dimension // 2, 32)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.dimension),
        )
        for p in self.mlp.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, counts):
        x = torch.log1p(counts.float().unsqueeze(-1))
        return self.mlp(x)


class GapFreqEncode(torch.nn.Module):
    def __init__(self, dimension, seq_len, dropout=0.1):
        super(GapFreqEncode, self).__init__()
        self.dimension = int(dimension)
        self.seq_len = int(seq_len)
        if self.dimension <= 0 or self.seq_len <= 0:
            raise ValueError('GapFreqEncode dimension and seq_len must be > 0')
        self.proj = nn.Sequential(
            nn.Linear(2 * self.seq_len, self.dimension),
            nn.LayerNorm(self.dimension),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def inter_event_gaps(event_times, pad_mask=None):
        # Shift-invariant inter-event gaps
        times = event_times.float()
        if pad_mask is None:
            pad_mask = times == 0
        else:
            pad_mask = pad_mask.bool()
        gaps = torch.zeros_like(times)
        gaps[:, 1:] = times[:, 1:] - times[:, :-1]
        gaps = gaps.masked_fill(pad_mask, 0.0)
        prev_is_pad = torch.ones_like(pad_mask)
        prev_is_pad[:, 1:] = pad_mask[:, :-1]
        first_real = (~pad_mask) & prev_is_pad
        gaps = gaps.masked_fill(first_real, 0.0)
        return gaps, pad_mask

    def _fit_length(self, x):
        if x.size(-1) == self.seq_len:
            return x
        if x.size(-1) < self.seq_len:
            pad = x.new_zeros(x.size(0), self.seq_len - x.size(-1))
            return torch.cat([pad, x], dim=-1)
        return x[:, -self.seq_len:]

    def forward(self, gaps, gap_mask=None):
        x = gaps.float()
        if gap_mask is not None:
            x = x.masked_fill(gap_mask, 0.0)
        x = self._fit_length(x)
        fft_result = torch.fft.fft(x, dim=1)
        freq_features = torch.cat([fft_result.real, fft_result.imag], dim=-1)
        return self.proj(freq_features)


class Fixed_time_encode(torch.nn.Module):
    def __init__(self, dimension):
        super(Fixed_time_encode, self).__init__()
        self.dimension = dimension
        self.w = torch.nn.Linear(1, dimension)
        self.reset_parameters()

    def reset_parameters(self):
        self.w.weight = torch.nn.Parameter(
            (torch.from_numpy(1 / 10 ** np.linspace(0, 9, self.dimension, dtype=np.float32)))
            .reshape(self.dimension, -1)
        )
        self.w.bias = torch.nn.Parameter(torch.zeros(self.dimension))
        self.w.weight.requires_grad = False
        self.w.bias.requires_grad = False

    @torch.no_grad()
    def forward(self, t):
        t = t.unsqueeze(dim=2)
        return torch.cos(self.w(t))
