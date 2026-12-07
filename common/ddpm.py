"""Shared DDPM components: the conditional U-Net backbone, EMA, and the cosine
diffusion schedule.

These definitions are shared by:
  - ``ddpm/train_ddpm.py``           (training)
  - ``optimization/virtual_lab.py``  (sampling inside the NSGA-II loop)

Keeping a single definition here avoids drift between the training and
inference code paths.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal positional encoding for the diffusion timestep."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class ConditionEmbeddings(nn.Module):
    """Sinusoidal encoding of the 4 heat-treatment parameters + MLP projection.

    The input is a normalized (0-1) condition vector of shape [B, 4]; the
    output is a 128-dimensional embedding.
    """

    def __init__(self, input_dim=4, emb_dim=128):
        super().__init__()
        self.emb_dim = emb_dim
        self.half_dim = emb_dim // (input_dim * 2)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * self.half_dim * 2, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x):
        device = x.device
        # Scale by 20 so small parameter differences survive the sine encoding.
        x = x * 20.0

        emb_scale = math.log(10000) / (self.half_dim - 1)
        weights = torch.exp(torch.arange(self.half_dim, device=device) * -emb_scale)
        args = x.unsqueeze(-1) * weights.unsqueeze(0).unsqueeze(0)
        embedded = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        embedded = embedded.view(x.shape[0], -1)
        return self.mlp(embedded)


class ResidualBlock(nn.Module):
    """Residual block with time and condition modulation."""

    def __init__(self, in_ch, out_ch, time_emb_dim, cond_emb_dim, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.cond_mlp = nn.Linear(cond_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.GroupNorm(num_groups=32, num_channels=out_ch)
        self.bnorm2 = nn.GroupNorm(num_groups=32, num_channels=out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t, c):
        h = self.relu(self.bnorm1(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))[:, :, None, None]
        cond_emb = self.relu(self.cond_mlp(c))[:, :, None, None]
        h = h + time_emb + cond_emb
        h = self.relu(self.bnorm2(self.conv2(h)))
        h = self.dropout(h)
        return h + self.shortcut(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention block used in the U-Net bottleneck."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        size = x.shape[-1]
        x_reshaped = x.view(-1, self.channels, size * size).swapaxes(1, 2)
        x_ln = self.ln(x_reshaped)
        attn_val, _ = self.mha(x_ln, x_ln, x_ln)
        attn_val = attn_val + x_reshaped
        attn_val = self.ff_self(attn_val) + attn_val
        return attn_val.swapaxes(2, 1).view(-1, self.channels, size, size)


class DownSample(nn.Module):
    """Strided convolution for spatial downsampling."""

    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 4, 2, 1)

    def forward(self, x, t, c):
        return self.op(x)


class UpSample(nn.Module):
    """Transposed convolution for spatial upsampling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1)

    def forward(self, x, t, c):
        return self.op(x)


class ConditionalUNet(nn.Module):
    """Conditional U-Net that predicts the noise residual from a noisy image.

    Channel progression: 64 -> 128 -> 256 -> 512 -> 1024 with a 4-head
    self-attention bottleneck.
    """

    def __init__(
        self,
        image_channels=1,
        down_channels=(64, 128, 256, 512, 1024),
        up_channels=(1024, 512, 256, 128, 64),
        time_emb_dim=128,
        cond_input_dim=4,
        cond_emb_dim=128,
        dropout_rate=0.1,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.cond_mlp = ConditionEmbeddings(cond_input_dim, cond_emb_dim)
        # Learned "null" condition token for classifier-free guidance.
        self.null_condition = nn.Parameter(torch.ones(cond_input_dim) * -1.0)

        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        self.downs = nn.ModuleList([])
        for i in range(len(down_channels) - 1):
            self.downs.append(
                nn.ModuleList([
                    ResidualBlock(down_channels[i], down_channels[i],
                                  time_emb_dim, cond_emb_dim, dropout_rate),
                    ResidualBlock(down_channels[i], down_channels[i + 1],
                                  time_emb_dim, cond_emb_dim, dropout_rate),
                    DownSample(down_channels[i + 1]),
                ])
            )

        mid_dim = down_channels[-1]
        self.mid_block1 = ResidualBlock(mid_dim, mid_dim, time_emb_dim, cond_emb_dim, dropout_rate)
        self.mid_attn = SelfAttention(mid_dim)
        self.mid_block2 = ResidualBlock(mid_dim, mid_dim, time_emb_dim, cond_emb_dim, dropout_rate)

        self.ups = nn.ModuleList([])
        for i in range(len(up_channels) - 1):
            in_channels_block1 = up_channels[i + 1] + up_channels[i]
            self.ups.append(
                nn.ModuleList([
                    UpSample(up_channels[i], up_channels[i + 1]),
                    ResidualBlock(in_channels_block1, up_channels[i + 1],
                                  time_emb_dim, cond_emb_dim, dropout_rate),
                    ResidualBlock(up_channels[i + 1], up_channels[i + 1],
                                  time_emb_dim, cond_emb_dim, dropout_rate),
                ])
            )

        self.output = nn.Conv2d(up_channels[-1], image_channels, 1)

    def forward(self, x, timestep, condition):
        t = self.time_mlp(timestep)
        c = self.cond_mlp(condition)

        x = self.conv0(x)
        residuals = []
        for block1, block2, down in self.downs:
            x = block1(x, t, c)
            x = block2(x, t, c)
            residuals.append(x)
            x = down(x, t, c)

        x = self.mid_block1(x, t, c)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, c)

        for up, block1, block2 in self.ups:
            x = up(x, t, c)
            residual = residuals.pop()
            if x.shape[-1] != residual.shape[-1]:
                x = F.interpolate(x, size=residual.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((residual, x), dim=1)
            x = block1(x, t, c)
            x = block2(x, t, c)

        return self.output(x)


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def cosine_beta_schedule(timesteps, s=0.008):
    """Cosine noise schedule (Nichol & Dhariwal, 2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.995)


def make_diffusion_schedule(timesteps, device):
    """Build the precomputed diffusion schedule tensors on ``device``.

    Returns
    -------
    betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod
    """
    betas = cosine_beta_schedule(timesteps).to(device)
    alphas = (1.0 - betas).to(device)
    alphas_cumprod = torch.cumprod(alphas, axis=0).to(device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(device)
    return betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod


def extract_index_from_list(vals, t, x_shape):
    """Gather the schedule value at timestep ``t`` and reshape for broadcasting."""
    batch_size = t.shape[0]
    vals = vals.to(t.device)
    out = vals.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def forward_diffusion_sample(x_0, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
    """Sample the closed-form forward diffusion ``x_t`` and the injected noise."""
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = extract_index_from_list(sqrt_alphas_cumprod, t, x_0.shape)
    sqrt_one_minus_alphas_cumprod_t = extract_index_from_list(
        sqrt_one_minus_alphas_cumprod, t, x_0.shape
    )
    x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    return x_t, noise
