import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm, spectral_norm

from rvc.lib.algorithm.discriminators.multi.pqmf import PQMF

def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)

# tSBD1, tSBD2, tSBD3, fSBD
_SBD_FILTERS = [
    [64, 128, 256, 256, 256],
    [64, 128, 256, 256, 256],
    [64, 128, 256, 256, 256],
    [32, 64, 128, 128, 128],
]

_SBD_STRIDES = [
    [1, 1, 3, 3, 1],
    [1, 1, 3, 3, 1],
    [1, 1, 3, 3, 1],
    [1, 1, 3, 3, 1],
]

_SBD_KERNEL_SIZES = [
    [[7, 7, 7], [7, 7, 7], [7, 7, 7], [7, 7, 7], [7, 7, 7]],
    [[5, 5, 5], [5, 5, 5], [5, 5, 5], [5, 5, 5], [5, 5, 5]],
    [[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
    [[5, 5, 5], [5, 5, 5], [5, 5, 5], [5, 5, 5], [5, 5, 5]],
]

_SBD_DILATIONS = [
    [[5, 7, 11], [5, 7, 11], [5, 7, 11], [5, 7, 11], [5, 7, 11]],
    [[3, 5, 7], [3, 5, 7], [3, 5, 7], [3, 5, 7], [3, 5, 7]],
    [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]],
    [[1, 2, 3], [1, 2, 3], [1, 2, 3], [2, 3, 5], [2, 3, 5]],
]

_SBD_BAND_RANGES = [[0, 6], [0, 11], [0, 16], [0, 64]]

# tSBD1-3 operate on time axis directly; fSBD operates on transposed sub-band axis
_SBD_TRANSPOSE = [False, False, False, True]

_PQMF_SBD = [16, 256, 0.03, 10.0]   # N=16, used by tSBD1-3
_PQMF_FSBD = [64, 256, 0.1, 9.0]    # M=64, used by fSBD


class MDC(torch.nn.Module):
    def __init__(self, in_channels, out_channels, strides, kernel_size, dilations, use_spectral_norm=False):
        super().__init__()
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.d_convs = nn.ModuleList()
        for _k, _d in zip(kernel_size, dilations):
            self.d_convs.append(
                norm_f(nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=_k,
                    dilation=_d,
                    padding=get_padding(_k, _d),
                ))
            )
        self.post_conv = norm_f(nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=strides,
            padding=get_padding(_k, _d),
        ))

    def forward(self, x):
        _out = None
        for _l in self.d_convs:
            _x = torch.unsqueeze(_l(x), -1)
            _x = F.leaky_relu(_x, 0.2)
            _out = _x if _out is None else torch.cat([_out, _x], dim=-1)
        x = torch.sum(_out, dim=-1)
        x = self.post_conv(x)
        x = F.leaky_relu(x, 0.2)
        return x


class SBDBlock(torch.nn.Module):
    def __init__(self, segment_dim, strides, filters, kernel_size, dilations, use_spectral_norm=False):
        super().__init__()
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.convs = nn.ModuleList()
        filters_in_out = [(segment_dim, filters[0])]
        for i in range(len(filters) - 1):
            filters_in_out.append([filters[i], filters[i + 1]])

        for _s, _f, _k, _d in zip(strides, filters_in_out, kernel_size, dilations):
            self.convs.append(MDC(
                in_channels=_f[0],
                out_channels=_f[1],
                strides=_s,
                kernel_size=_k,
                dilations=_d,
                use_spectral_norm=use_spectral_norm,
            ))
        self.post_conv = norm_f(nn.Conv1d(
            in_channels=_f[1], out_channels=1, kernel_size=3, stride=1, padding=1,
        ))

    def forward(self, x):
        fmap = []
        for _l in self.convs:
            x = _l(x)
            fmap.append(x)
        x = self.post_conv(x)
        return x, fmap


class DiscriminatorSBD(torch.nn.Module):
    """
    Sub-Band Discriminator from Avocodo
    """

    def __init__(self, segment_size_samples: int, use_spectral_norm: bool = False):
        super().__init__()

        self.pqmf = PQMF(*_PQMF_SBD)
        self.f_pqmf = PQMF(*_PQMF_FSBD)

        self.band_ranges = _SBD_BAND_RANGES
        self.transpose = _SBD_TRANSPOSE

        self.blocks = torch.nn.ModuleList()
        for _f, _k, _d, _s, br, tr in zip(
            _SBD_FILTERS, _SBD_KERNEL_SIZES, _SBD_DILATIONS, _SBD_STRIDES,
            _SBD_BAND_RANGES, _SBD_TRANSPOSE,
        ):
            segment_dim = (segment_size_samples // br[1]) - br[0] if tr else (br[1] - br[0])
            self.blocks.append(SBDBlock(
                segment_dim=segment_dim, filters=_f, kernel_size=_k,
                dilations=_d, strides=_s, use_spectral_norm=use_spectral_norm,
            ))

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []

        y_in = self.pqmf.analysis(y)
        y_hat_in = self.pqmf.analysis(y_hat)
        y_in_f = self.f_pqmf.analysis(y)
        y_hat_in_f = self.f_pqmf.analysis(y_hat)

        for d, br, tr in zip(self.blocks, self.band_ranges, self.transpose):
            if tr:
                _y = torch.transpose(y_in_f[:, br[0]:br[1], :], 1, 2)
                _y_hat = torch.transpose(y_hat_in_f[:, br[0]:br[1], :], 1, 2)
            else:
                _y = y_in[:, br[0]:br[1], :]
                _y_hat = y_hat_in[:, br[0]:br[1], :]

            y_d_r, fmap_r = d(_y)
            y_d_g, fmap_g = d(_y_hat)

            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs