import torch
import torch.nn as nn
from torch.nn import functional as F
from torch import Tensor
from typing import Tuple

_MRSTFT_RESOLUTIONS_BY_SR = {
    24000: ((512,  128, 512),  (1024, 256,  1024), (2048, 512,  2048)),
    32000: ((512,  128, 512),  (1024, 256,  1024), (2048, 512,  2048)),
    40000: ((1024, 256, 1024), (2048, 512,  2048), (4096, 1024, 4096)),
    44100: ((1024, 256, 1024), (2048, 512,  2048), (4096, 1024, 4096)),
    48000: ((1024, 256, 1024), (2048, 512,  2048), (4096, 1024, 4096)),
}

def phase_loss(x_fft: torch.Tensor, g_fft: torch.Tensor, reduction: str = 'mean') -> torch.Tensor:
    x_norm = x_fft / (x_fft.abs() + 1e-9)
    g_norm = g_fft / (g_fft.abs() + 1e-9)

    phase_similarity = (x_norm * g_norm.conj()).real
    loss = 1.0 - phase_similarity

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'none':
        return loss
    else:
        raise ValueError(f"Unsupported reduction mode: {reduction}")


def feature_loss(fmap_r, fmap_g):
    """
    Compute the feature loss between reference and generated feature maps.

    Args:
        fmap_r (list of torch.Tensor): List of reference feature maps.
        fmap_g (list of torch.Tensor): List of generated feature maps.
    """
    return sum(
        torch.mean(torch.abs(rl - gl))
        for dr, dg in zip(fmap_r, fmap_g)
        for rl, gl in zip(dr, dg)
    )


def discriminator_loss(disc_real_outputs, disc_generated_outputs, use_hinge_adv_loss=False):
    """
    Compute the discriminator loss for real and generated outputs.

    use_hinge_adv_loss=False: LSGAN (default).
    use_hinge_adv_loss=True:  Hinge loss (bounded margin).

    Returns:
        Tuple of (total_loss, real_loss_sum, fake_loss_sum) aggregated across
        all sub-discriminator heads.
    """
    loss = 0
    loss_real = 0
    loss_fake = 0
    if use_hinge_adv_loss:
        for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
            r_loss = -torch.mean(torch.min(dr.float() - 1, torch.zeros_like(dr)))
            g_loss = -torch.mean(torch.min(-dg.float() - 1, torch.zeros_like(dg)))
            loss += r_loss + g_loss
            loss_real += r_loss
            loss_fake += g_loss
    else:
        for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
            r_loss = torch.mean((1 - dr.float()) ** 2)
            g_loss = torch.mean(dg.float() ** 2)
            loss += r_loss + g_loss
            loss_real += r_loss
            loss_fake += g_loss

    return loss, loss_real, loss_fake


def generator_loss(disc_outputs, use_hinge_adv_loss=False):
    """
    LSGAN Generator Loss:   (1 - dg)^2
    Hinge Generator Loss:   -dg
    """
    loss = 0
    for dg in disc_outputs:
        if use_hinge_adv_loss:
            l = -torch.mean(dg.float())
        else:
            l = torch.mean((1 - dg.float()) ** 2)
        loss += l

    return loss


def envelope_loss(y, y_hat):
    # stride < kernel_size ensures overlapping coverage so no spikes are missed
    m = torch.nn.MaxPool1d(kernel_size=5, stride=3)

    # Positive envelope  (peaks )
    y_env = m(y)
    y_hat_env = m(y_hat)

    # Negative envelope ( troughs )
    y_rev_env = m(-y)
    y_hat_rev_env = m(-y_hat)

    return F.l1_loss(y_env, y_hat_env) + F.l1_loss(y_rev_env, y_hat_rev_env)


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask, z_p2=None):
    """
    Compute the Kullback-Leibler divergence loss.

    Supports 2-sample estimation when z_p2 is provided (variance-reduced
    Monte-Carlo estimate; no free-bits or clamping).

    Args:
        z_p (torch.Tensor): Sampled latent variable transformed by the flow [b, h, t_t].
        logs_q (torch.Tensor): Log variance of the posterior distribution q [b, h, t_t].
        m_p (torch.Tensor): Mean of the prior distribution p [b, h, t_t].
        logs_p (torch.Tensor): Log variance of the prior distribution p [b, h, t_t].
        z_mask (torch.Tensor): Mask for the latent variables [b, h, t_t].
        z_p2 (torch.Tensor, optional): Second independent sample through the flow.
    """
    def _term(zp):
        return logs_p - logs_q - 0.5 + 0.5 * ((zp - m_p) ** 2) * torch.exp(-2 * logs_p)

    if z_p2 is not None:
        kl = (_term(z_p) + _term(z_p2)) * 0.5
    else:
        kl = _term(z_p)

    kl = (kl * z_mask).sum()
    loss = kl / z_mask.sum()

    return loss


class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss for audio reconstruction.

    Computes spectral convergence and log magnitude loss at multiple STFT resolutions.
    """

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (128, 256, 512),
        win_sizes: Tuple[int, ...] = (512, 1024, 2048),
        eps: float = 1e-8,
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_sizes = win_sizes
        self.eps = eps

    @classmethod
    def from_sr(
        cls,
        sr: int,
        eps: float = 1e-8,
    ) -> "MultiScaleSTFTLoss":
        """
        Build a MultiScaleSTFTLoss per given SR ( supported: 24, 32, 40, 44 and 48khz )
        Example:
            loss_fn = MultiScaleSTFTLoss.from_sr(sr=40000)
        """
        try:
            resolutions = _MRSTFT_RESOLUTIONS_BY_SR[sr]
        except KeyError:
            raise ValueError(
                f"MRSTFT doesn't support sr={sr}. "
                f"Supported: {sorted(_MRSTFT_RESOLUTIONS_BY_SR)}"
            )
            
        fft_sizes, hop_sizes, win_sizes = zip(*resolutions)
        return cls(
            fft_sizes=fft_sizes,
            hop_sizes=hop_sizes,
            win_sizes=win_sizes,
            eps=eps,
        )

    def _stft(self, x: torch.Tensor, fft_size: int, hop_size: int, win_size: int) -> torch.Tensor:
        """Compute STFT magnitude."""

        # [B, C, T] -> [B, T]
        x = x.squeeze(1)

        # Pad to avoid edge effects
        x = F.pad(x, (win_size // 2, win_size // 2), mode='reflect')

        window = torch.hann_window(win_size, device=x.device, dtype=x.dtype)
        stft = torch.stft(
            x, fft_size, hop_size, win_size, window,
            return_complex=True, center=False
        )
        return stft.abs()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale STFT log-magnitude L1 loss.

        Args:
            pred: (B, T) or (B, 1, T) predicted audio
            target: (B, T) or (B, 1, T) target audio
        """
        mag_loss = 0.0
        n_valid_scales = 0

        for fft_size, hop_size, win_size in zip(self.fft_sizes, self.hop_sizes, self.win_sizes):
            pred_mag = self._stft(pred, fft_size, hop_size, win_size)      # [B, F, T]
            target_mag = self._stft(target, fft_size, hop_size, win_size)  # [B, F, T]

            log_pred = torch.log(pred_mag.clamp(min=self.eps))
            log_target = torch.log(target_mag.clamp(min=self.eps))
            mag_loss += (log_pred - log_target).abs().mean()

            n_valid_scales += 1

        return mag_loss / n_valid_scales