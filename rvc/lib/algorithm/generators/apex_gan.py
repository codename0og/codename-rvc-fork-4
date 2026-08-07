import math
from typing import Optional, Tuple, List
from itertools import chain

import torch
from torch import Tensor
import numpy as np
from torchaudio.transforms import Resample as torch_audio_resample

import torch.nn as nn
import torch.nn.init as init

from torch.nn import Conv1d, Linear
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

import torch.nn.functional as F
from torch.amp import autocast  # guard

from rvc.lib.algorithm.generators.apex_gan_modules import FusedDirichlet, TorchSTFT, PchipF0UpsamplerTorch, TVLPC, levinson_durbin_fused, lpc_forward


def get_conv1d_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)

def apply_mask(tensor: torch.Tensor, mask: Optional[torch.Tensor]):
    return tensor * mask if mask is not None else tensor

def remove_weight_norm_legacy_safe(module):
    if is_parametrized(module, "weight"):
        remove_parametrizations(module, "weight", leave_parametrized=True)
    else:
        remove_weight_norm(module)

def _remove_wn_if_present(module: nn.Module) -> None:
    if any(
        hook.__module__ == "torch.nn.utils.parametrizations.weight_norm"
        and hook.__class__.__name__ == "WeightNorm"
        for hook in module._forward_pre_hooks.values()
    ):
        remove_weight_norm_legacy_safe(module)

def create_resblock_conv1d_layer(channels, kernel_size, dilation, snake_init_variant='normal', init_value=None):
    conv = Conv1d(channels, channels, kernel_size, dilation=dilation, padding=get_conv1d_padding(kernel_size, dilation))
    return weight_norm(conv)

def init_zero_bias(module: nn.Module) -> None:
    """Zero every conv bias in the model.
    """
    if isinstance(module, (Conv1d)):
        if module.bias is not None:
            module.bias.data.zero_()


class ResBlock(nn.Module):
    """
    A residual block module that applies a series of 1D convolutional layers
    with residual connections.
    """
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: Tuple[int] = (1, 3, 5),
    ):
        super().__init__()
        self.convs1 = self._create_convs(channels, kernel_size, dilations)
        self.convs2 = self._create_convs(channels, kernel_size, [1] * len(dilations))

    @staticmethod
    def _create_convs(channels: int, kernel_size: int, dilations: Tuple[int]):
        return nn.ModuleList([create_resblock_conv1d_layer(channels, kernel_size, d) for d in dilations])

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor = None):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            x_residual = x # Residual store

            xt = F.leaky_relu(x, 0.1) # Activation 1
            xt = conv1(xt) # Conv 1

            xt = F.leaky_relu(xt, 0.1) # Activation 2
            xt = conv2(xt) # Conv 2

            x = xt + x_residual # Residual connection

        return x

    def remove_weight_norm(self):
        for conv in chain(self.convs1, self.convs2):
            remove_weight_norm_legacy_safe(conv)


class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization as noise injection.

    Adds channel-wise learned Gaussian noise to features, then applies activation.
    Acts as both a regularizer and the stochastic texture source.
    """
    def __init__(self, channels: int, prelu_slope_init: float = 0.2, noise_init: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels) * noise_init)
        self.activation = nn.LeakyReLU(prelu_slope_init)
        #self.activation = nn.PReLU(num_parameters=channels, init=prelu_slope_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gaussian = torch.randn_like(x) * self.weight[None, :, None]
        return self.activation(x + gaussian)


class AdaINResBlock(nn.Module):
    """AdaIN -> ResBlock -> AdaIN (same pattern as RefineGAN ParallelResBlock)."""
    def __init__(self, channels, kernel_size, dilations, prelu_slope_init=0.2, noise_init=0.1):
        super().__init__()
        self.pre = AdaIN(channels, prelu_slope_init, noise_init)
        self.resblock = ResBlock(channels, kernel_size, dilations)
        self.post = AdaIN(channels, prelu_slope_init, noise_init)

    def forward(self, x):
        return self.post(self.resblock(self.pre(x)))

    def remove_weight_norm(self):
        self.resblock.remove_weight_norm()


def pcph_generator(
    f0: torch.Tensor,
    hop_length: int,
    sample_rate: int,
    random_init_phase: bool = False,
    power_factor: float = 0.1,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pseudo-Constant-Power Harmonics (PCPH) excitation signal generator.
    Returns (signal [B,1,T_audio], f0_upsampled [B,1,T_audio]).
    """
    batch, _, frames = f0.size()
    device = f0.device

    if torch.all(f0 == 0.0):
        zeros = torch.zeros((batch, 1, frames * hop_length), device=device)
        return zeros, zeros

    upsampler = PchipF0UpsamplerTorch(scale_factor=hop_length).to(device)
    f0_upsampled = upsampler(f0)

    voiced_mask = (f0_upsampled > 1.0).float()

    phase_increment_f64 = f0_upsampled.double() / sample_rate
    if random_init_phase:
        init_phase = torch.rand((1, 1), device=device, dtype=torch.float64)
        phase_increment_f64[:, :, :1] += init_phase

    # Phase for FusedDirichlet: cumulative cycles in [0, 1), unwrapped then remainder
    phase_cycles_f64 = torch.cumsum(phase_increment_f64, dim=2)
    phase_cycles_f64 = torch.remainder(phase_cycles_f64, 1.0).float()

    # Dynamic harmonic count: max harmonics below Nyquist at each sample
    safe_f0 = torch.clamp(f0_upsampled, min=1.0)
    N = torch.floor(sample_rate / (2.0 * safe_f0))

    # Fused kernel for PCPH (Dirichlet sines sum)
    harmonics = FusedDirichlet.apply(phase_cycles_f64, N, epsilon)

    # Normalization: pseudo-constant power across varying harmonic count
    amp_scale = power_factor * torch.sqrt(2.0 / torch.clamp(N, min=1.0))
    signal = harmonics * amp_scale * voiced_mask

    return signal, f0_upsampled


class ExcitationSynthesizer(nn.Module):
    """
    HN-NSF-Style excitation synthesizer.

    Generates an excitation signal:
    - Voiced: harmonics + weak texture noise
    - Unvoiced: stronger noise, no harmonics
    Sharp V/UV boundaries are enforced via a hard voicing mask.

    Details regarding F0 contours we use:
        - F0 predictor: RMVPE
        - Units: Hertz (Hz)
        - 0.0 Hz: unvoiced
        - Voiced range (RMVPE):
            - Minimum: ~31.77 Hz (31.772575194...)
            - Maximum: ~2005.35 Hz (2005.352282957...)

    Note:
        F0 values are continuous (float), not quantized. RMVPE estimates
        pitch using sub-bin interpolation in the cents domain, so fractional
        frequencies (e.g. 196.37 Hz) are expected.
    """
    def __init__(
        self,
        sample_rate: int,
        hop_length: int = 480,
        random_init_phase: bool = False,
        power_factor: float = 0.1,
        voiced_noise_scale: float = 1.0,  # knob: voiced texture noise = voiced_noise_scale * power_factor/33 (1.0 = original)
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.random_init_phase = random_init_phase
        self.power_factor = power_factor
        self.voiced_noise_scale = voiced_noise_scale

    def forward(self, f0, upsample_factor = None):
        hop = upsample_factor if upsample_factor is not None else self.hop_length

        with autocast('cuda', enabled=False):
            f0 = f0.float()

            with torch.no_grad():
                harmonic_signal, f0_upsampled = pcph_generator(
                    f0,
                    hop_length=hop,
                    sample_rate=self.sample_rate,
                    random_init_phase=self.random_init_phase,
                    power_factor=self.power_factor,
                )

            # Hard voicing mask for sharp V/UV boundary decisions
            voiced_mask = (f0_upsampled > 1.0).float()

            # HN-NSF noise: weak noise in voiced (texture), strong in unvoiced (excitation)
            noise_std = self.voiced_noise_scale * self.power_factor / 33.0
            noise_amp_uv = self.power_factor / 3.0
            base_noise = torch.randn_like(harmonic_signal)
            voiced_noise = base_noise * (noise_std * voiced_mask)
            uv_noise = base_noise * (noise_amp_uv * (1 - voiced_mask))

            # Mix: harmonics hard-gated + noise
            #mix_output = harmonic_signal + voiced_noise + uv_noise
            #mix_output = output.to(dtype=f0.dtype)
            voiced_signal = (harmonic_signal + voiced_noise).to(dtype=f0.dtype)
            uv_noise = uv_noise.to(dtype=f0.dtype)

        return voiced_signal, uv_noise  # (B, 1, T_audio), (B, 1, T_audio)


class FormantShaper(nn.Module):
    """
    Neural time-varying LPC (TVLPC) formant shaper.

    Predicts stable PARCOR coefficients from F0, phonetic features, and speaker conditioning,
    converts them to LPC coefficients with Levinson-Durbin, and applies a time-varying all-pole filter to the voiced excitation.

    Note:
        For streaming inference, set `self.streaming = True` and call `reset_state()`
        at the start of each new stream to preserve the filter state across chunks and produce continuous,
        bit-identical output to single-pass synthesis.
    """
    def __init__(self, gin_channels: int, in_channels: int = 192, order: int = 16, hidden: int = 64, sample_rate: int = 48000, max_parcor: float = 0.7):
        super().__init__()
        self.order = order
        self.sample_rate = sample_rate
        self.max_parcor = max_parcor
        self.f0_net = Conv1d(1, hidden, 5, padding=2)
        self.x_net = Conv1d(in_channels, hidden, 5, padding=2)
        self.g_net = Linear(gin_channels, hidden) if gin_channels else None
        self.k_head = Conv1d(hidden, order, 1)
        init.zeros_(self.k_head.weight)
        init.zeros_(self.k_head.bias)
        self.streaming = False
        self._state = None

    def reset_state(self):
        """Drop the streaming history buffer (call at stream start/switch)."""
        self._state = None

    def forward(self, x: torch.Tensor, g: torch.Tensor = None, f0: torch.Tensor = None, state: torch.Tensor = None, x_ctx: torch.Tensor = None) -> torch.Tensor:
        # x: (B, 1, T) full-rate excitation; g: (B, gin[, 1]); f0: (B, 1, F)
        # state: optional external contiguous (B, order) filter-history buffer (overrides the internal streaming buffer when provided).
        # x_ctx: (B, in_channels, F) phonetic content features at frame rate (mixed in so the filter can shape vowel-appropriate formants).
        if f0 is None:
            return x
        T = x.size(-1)

        # Log-scale f0 (Hz -> [0,1]) so raw magnitudes don't blow up f0_net.
        f0_n = torch.log1p(f0) / math.log1p(2000.0)

        h = F.leaky_relu(self.f0_net(f0_n), 0.1)  # (B, hidden, F)
        if x_ctx is not None:
            h = h + F.leaky_relu(self.x_net(x_ctx), 0.1)  # phonetic context
        if self.g_net is not None and g is not None:
            gg = g.squeeze(-1) if g.dim() > 2 else g
            h = h + self.g_net(gg)[:, :, None]

        k = self.max_parcor * torch.tanh(self.k_head(h))  # (B, order, F) in (-0.7, 0.7)

        # Interpolate PARCOR to per-sample ( smooth in time )
        # The unit cube is convex, so every interpolated k is itself a valid PARCOR vector 
        # and Levinson yields a stable filter at every sample; linear interpolation of `a` leaves the (non-convex)
        # Schur stability region ~14% of the way between two stable frames.
        K = F.interpolate(k, size=T, mode="linear", align_corners=False).transpose(1, 2)
        # K: (B, T, order). levinson_durbin_fused runs the recursion in a fused Triton kernel
        A = levinson_durbin_fused(K).contiguous()  # (B, T, order) = A

        x1 = x.squeeze(1)
        A = A.contiguous()
        if state is None and self.streaming:
            if self._state is None or self._state.device != x.device or self._state.shape != (x.size(0), self.order):
                self._state = torch.zeros(x.size(0), self.order, device=x.device, dtype=x.dtype)
            state = self._state
        if state is not None:
            y = lpc_forward(x1, A, state=state)
        else:
            y = TVLPC.apply(x1, A)
        return y[:, None, :]

    def remove_weight_norm(self):
        pass


class APEX_GAN_Generator(nn.Module):
    """
    APEX: Adaptive Pitch EXcitation GAN vocoder.

    A neural source-filter waveform generator combining:
        A — Adaptive harmonic excitation:
            F0-dependent PCPH harmonic synthesis with voiced/unvoiced noise.

        P — Pyramid excitation injection:
            Multi-scale excitation fusion throughout the upsampling hierarchy.

        EX — EXpressive excitation shaping:
            Neural TVLPC formant shaping and AdaIN residual refinement for
            learned vocal-tract resonance and stochastic texture modeling.

    The generator progressively upsamples linguistic features while injecting
    an explicit pitch-dependent excitation path conditioned by speaker
    identity, phonetic content, and F0 to improve harmonic structure and
    vocal timbre.
    """

    def __init__(
        self,
        initial_channel,              # 192
        resblock_kernel_sizes,        # [3, 7, 11]
        resblock_dilation_sizes,      # [[1,3,5], [1,3,5], [1,3,5]]
        upsample_rates,               # e.g. [12, 10, 2, 2]  for 48 kHz
        upsample_initial_channel,     # 512
        upsample_kernel_sizes,        # UNUSED DUE TO LINEAR INTERPOLATION
        gin_channels,                 # 256
        sr,                           # 24000, 32000, 40000 and 48000
        gen_istft_n_fft: int = 24,    # UNUSED - Gets absorbed
        gen_istft_hop_size: int = 4,  # UNUSED - Gets absorbed
        checkpointing: bool = False,  # UNUSED - Gets absorbed
        zero_bias_init: bool = True,  # Zero every conv bias at init

    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.sr = sr

        # Total upsampling factor
        self.total_ups_factor = math.prod(upsample_rates)

        self.excitation_synthesizer = ExcitationSynthesizer(
            sample_rate=sr,
            hop_length=self.total_ups_factor,
            random_init_phase=False,
            power_factor=0.1,
            voiced_noise_scale=3.0, # 1.0 = power_factor/33
        )

        self.conv_pre = weight_norm(Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)) # Pre convolution
        self.ups = nn.ModuleList()             #  Upsamplers
        self.downsamplers = nn.ModuleList()    #  Excitation downsamplers
        self.exc_proj = nn.ModuleList()        #  Excitation projections
        self.fusion_proj = nn.ModuleList()     #  Post-cat joint projections
        self.adain_resblocks = nn.ModuleList() #  AdaIN-Wrapped ResBlocks

        current_ch = upsample_initial_channel  # 512
        stage_cumulative = 1

        # Time-varying all-pole (LPC) formant shaper for the raw full-rate
        # Zero-initialized -> identity at step 0.
        self.formant_shaper = FormantShaper(
            gin_channels=gin_channels, in_channels=initial_channel, order=16, hidden=64, sample_rate=sr
        )

        #            Stage 0            Stage 1            Stage 2            Stage 3
        #    SR      u | cum | rate     u | cum | rate     u | cum | rate     u | cum | rate
        #    --------------------------------------------------------------------------------
        #    48k    12 |  12 | 1.2k    10 | 120 |  12k     2 | 240 |  24k     2 | 480 |  48k
        #    40k    10 |  10 | 1.0k    10 | 100 |  10k     2 | 200 |  20k     2 | 400 |  40k
        #    32k    10 |  10 | 1.0k     8 |  80 |   8k     2 | 160 |  16k     2 | 320 |  32k
        #    24k    10 |  10 | 1.0k     6 |  60 |   6k     2 | 120 |  12k     2 | 240 |  24k

        for i, u in enumerate(upsample_rates):
            stage_cumulative *= u
            stage_rate = int(sr * stage_cumulative // self.total_ups_factor)

            out_ch = current_ch // 2          # ch per stage: 256, 128, 64, 32
            out_ch_exc = out_ch // 4          # ch per stage: 64,  32,  16, 8
            fusion_ch = out_ch + out_ch_exc   # cat width:    320, 160, 80,  40

            # Features upsampler
            # 4 stages: (512->256), (256->128), (128->64), (64->32)
            self.ups.append(nn.Sequential(
                nn.Upsample(scale_factor=u, mode="linear"),
                weight_norm(Conv1d(current_ch, out_ch, 7, 1, padding=3))
            ))

            # Excitation downsampler
            if i < self.num_upsamples - 1: # Last stage is full sr rate so we skip downsampling
                self.downsamplers.append(torch_audio_resample(
                    orig_freq=self.sr,
                    new_freq=stage_rate,
                    lowpass_filter_width=64,
                    rolloff=0.9475937167399596,
                    resampling_method="sinc_interp_kaiser",
                    beta=14.769656459379492,
                ))

            # Excitation projections: 1-channel -> 1/4 of stage width
            self.exc_proj.append(weight_norm(Conv1d(1, out_ch_exc, 1)))

            # Joint fusion: cat(feats, excitation) -> stage width (dense k7)
            self.fusion_proj.append(weight_norm(Conv1d(fusion_ch, out_ch, 7, 1, padding=3)))

            # AdaIN wrapped ResBlocks
            for kk, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.adain_resblocks.append(AdaINResBlock(out_ch, kk, d, noise_init=0.1))

            current_ch = out_ch

        # Post convolution
        self.conv_post = weight_norm(
            Conv1d(current_ch, 1, 7, 1, padding=3, bias=False)
        )

        # Speaker embedding conditioning
        if gin_channels != 0:
            self.cond = Conv1d(gin_channels, upsample_initial_channel, 1)

        # zero every conv bias
        if zero_bias_init:
            self.apply(init_zero_bias)


    def forward(self, x: torch.Tensor, f0: torch.Tensor, g: Optional[torch.Tensor] = None):
        # x:  [B, 192, T]  For given SRs, frame counts: 48k, 40k, 32k, 24k ; 36f, 38f, 40f, 42f
        # f0: [B, T]

        # ---- Prepare frame-level f0 -> (B, 1, T_frames)
        if f0.dim() == 2:
            f0 = f0.unsqueeze(1)  # (B, 1, T_frames)

        # ---- Full-rate excitation via ExcitationSynthesizer
        exc_voiced, uv_noise = self.excitation_synthesizer(f0)

        # ---- Mold the voiced excitation with the time-varying LPC formant shaper
        exc_voiced = self.formant_shaper(exc_voiced, g, f0, x_ctx=x)
        exc_full = exc_voiced + uv_noise

        # ---- Initial convolution; channels expansion + speaker conditioning
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)

        # ---- Upsample stages with resampled harmonic injection
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, negative_slope=0.1, inplace=False)
            x = self.ups[i](x)

            # Resample full excitation to this stage's native rate
            if i == self.num_upsamples - 1:
                exc_stage = exc_full
            else:
                exc_stage = self.downsamplers[i](exc_full)

            # Cat features + excitation, then jointly project to stage width
            x = torch.cat([x, self.exc_proj[i](exc_stage)], dim=1)
            x = self.fusion_proj[i](x)

            # ResBlocks processing ( AdaIN -> ResBlock -> AdaIN )
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.adain_resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.adain_resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        # ---- Final convolution; 32ch -> 1ch ( mono waveform )
        x = F.leaky_relu(x, negative_slope=0.01, inplace=False)
        x = self.conv_post(x)

        # Tanh
        x = torch.tanh(x)
        # Clamp
        #x = torch.clamp(x, min=-1.0, max=1.0)

        return x  # (B, 1, T_audio)


    def remove_weight_norm(self):
        remove_weight_norm_legacy_safe(self.conv_pre)
        remove_weight_norm_legacy_safe(self.conv_post)
        for m in self.ups:
            remove_weight_norm_legacy_safe(m[1])

        for m in self.exc_proj:
            remove_weight_norm_legacy_safe(m)

        for m in self.fusion_proj:
            remove_weight_norm_legacy_safe(m)

        if hasattr(self, "cond_stages"):
            for m in self.cond_stages:
                remove_weight_norm_legacy_safe(m)

        for m in self.adain_resblocks:
            m.remove_weight_norm()

    def __prepare_scriptable__(self):
        _remove_wn_if_present(self.conv_pre)
        _remove_wn_if_present(self.conv_post)
        for m in self.ups:
            _remove_wn_if_present(m[1])

        for m in self.exc_proj:
            _remove_wn_if_present(m)

        for m in self.fusion_proj:
            _remove_wn_if_present(m)

        if hasattr(self, "cond_stages"):
            for m in self.cond_stages:
                _remove_wn_if_present(m)

        for arb in self.adain_resblocks:
            for conv in chain(arb.resblock.convs1, arb.resblock.convs2):
                _remove_wn_if_present(conv)
        return self
