"""CNN / temporal Transformer / decoder baseline from the supplied paper.

The input is four one-hot severity channels and one cycle-condition channel.
The data pipeline must put the requested target cycle in the final valid
frame's fifth channel.  This module does not infer cycles from sequence slots.
It predicts four unconstrained class logits; severity monotonicity is a soft
training prior, not an argmax or cumulative-maximum postprocessing rule.
"""

from dataclasses import asdict, dataclass
import inspect
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class PaperModelConfig:
    feat_dim: int = 256
    n_layers: int = 2
    n_heads: int = 8
    dim_ff: int = 1024
    max_seq_len: int = 10
    encoder_channels: Tuple[int, int] = (64, 128)
    dropout: float = 0.1
    temporal_chunk_size: Optional[int] = 1024
    checkpoint_transformer: bool = True

    def __post_init__(self):
        for name in ("feat_dim", "n_layers", "n_heads", "dim_ff", "max_seq_len"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("{} must be a positive integer".format(name))
        if self.feat_dim % self.n_heads:
            raise ValueError("feat_dim must be divisible by n_heads")
        if len(self.encoder_channels) != 2 or any(
            not isinstance(c, int) or isinstance(c, bool) or c < 1
            for c in self.encoder_channels
        ):
            raise ValueError("encoder_channels must contain two positive integers")
        self.encoder_channels = tuple(self.encoder_channels)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.temporal_chunk_size is not None and (
            not isinstance(self.temporal_chunk_size, int)
            or isinstance(self.temporal_chunk_size, bool)
            or self.temporal_chunk_size < 1
        ):
            raise ValueError("temporal_chunk_size must be positive or None")
        if not isinstance(self.checkpoint_transformer, bool):
            raise ValueError("checkpoint_transformer must be bool")

    def to_dict(self):
        return asdict(self)


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class _Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        c1, c2 = config.encoder_channels
        self.enc1 = _conv_block(5, c1)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c1, c2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c2, config.feat_dim))

    def forward(self, frames):
        return self.enc3(self.enc2(self.enc1(frames)))


class _Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        c1, c2 = config.encoder_channels
        self.up2 = nn.ConvTranspose2d(config.feat_dim, c2, 2, stride=2)
        self.dec2 = _conv_block(c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = _conv_block(c1, c1)
        self.output = nn.Conv2d(c1, 4, 1)

    def forward(self, features):
        return self.output(self.dec1(self.up1(self.dec2(self.up2(features)))))


class PaperForecaster(nn.Module):
    """Per-spatial-location temporal attention with padding-aware CNN input.

    Spatial chunks are independent Transformer batch items.  Chunking reduces
    transient memory; checkpointing also avoids retaining all intermediate
    Transformer activations during training.  The CNN is deliberately not
    checkpointed: ordinary checkpoint recomputation would update BatchNorm
    running statistics twice.  Gradient accumulation therefore also retains
    micro-batch BatchNorm statistics, not those of a larger physical batch.
    """

    def __init__(self, config: Optional[PaperModelConfig] = None):
        super().__init__()
        self.config = config if config is not None else PaperModelConfig()
        if not isinstance(self.config, PaperModelConfig):
            raise TypeError("config must be a PaperModelConfig")
        config = self.config
        self.encoder = _Encoder(config)
        self.pos_embedding = nn.Parameter(torch.randn(config.max_seq_len, config.feat_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=config.feat_dim,
            nhead=config.n_heads,
            dim_feedforward=config.dim_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        # PyTorch 1.11 lacks this option.  Newer nested-tensor fast paths assume
        # right padding, whereas this research pipeline left-pads histories.
        kwargs = {}
        if "enable_nested_tensor" in inspect.signature(nn.TransformerEncoder).parameters:
            kwargs["enable_nested_tensor"] = False
        self.temporal = nn.TransformerEncoder(layer, num_layers=config.n_layers, **kwargs)
        self.decoder = _Decoder(config)

    def _validate_inputs(self, seq, valid_mask):
        if seq.ndim != 5 or seq.shape[2] != 5:
            raise ValueError("seq must have shape [B, T, 5, H, W]")
        b, t, _, h, w = seq.shape
        if b < 1 or not 1 <= t <= self.config.max_seq_len:
            raise ValueError("B must be positive and T must be in [1, max_seq_len]")
        if min(h, w) < 4:
            raise ValueError("H and W must be at least 4 for two pooling stages")
        if not seq.is_floating_point():
            raise TypeError("seq must be floating point")
        if valid_mask.dtype != torch.bool or tuple(valid_mask.shape) != (b, t):
            raise ValueError("valid_mask must be bool with shape [B, T]")
        valid_mask = valid_mask.to(device=seq.device)
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("every sequence must contain at least one valid frame")
        return valid_mask

    def _encode_validated(self, seq, valid_mask):
        b, t, c, h, w = seq.shape
        valid_indices = valid_mask.reshape(-1).nonzero(as_tuple=False).flatten()
        valid_frames = seq.reshape(b * t, c, h, w).index_select(0, valid_indices)
        encoded = self.encoder(valid_frames)
        # Allocate from encoded to retain its autocast dtype.  Invalid input
        # values never enter the CNN, even if padding contains NaNs.
        dense = encoded.new_zeros((b * t,) + tuple(encoded.shape[1:]))
        dense = dense.index_copy(0, valid_indices, encoded)
        return dense.reshape(b, t, *encoded.shape[1:])

    def encode(self, seq, valid_mask):
        """Return [B,T,D,H//4,W//4] spatial features; invalid slots are zero."""
        valid_mask = self._validate_inputs(seq, valid_mask)
        return self._encode_validated(seq, valid_mask)

    def _temporal_chunk(self, tokens, padding_mask, last_indices):
        encoded = self.temporal(tokens, src_key_padding_mask=padding_mask)
        rows = torch.arange(encoded.shape[0], device=encoded.device)
        return encoded[rows, last_indices]

    def _aggregate(self, features, valid_mask):
        b, t, d, h4, w4 = features.shape
        n_spatial = h4 * w4
        tokens = features.permute(0, 3, 4, 1, 2).reshape(b * n_spatial, t, d)
        tokens = tokens + self.pos_embedding[:t].unsqueeze(0)
        padding_mask = (~valid_mask).repeat_interleave(n_spatial, dim=0)
        slots = torch.arange(t, device=valid_mask.device).unsqueeze(0).expand(b, t)
        last = slots.masked_fill(~valid_mask, -1).max(dim=1).values
        last = last.repeat_interleave(n_spatial, dim=0)
        chunk_size = self.config.temporal_chunk_size or tokens.shape[0]
        chunks = []
        for start in range(0, tokens.shape[0], chunk_size):
            end = start + chunk_size
            arguments = (tokens[start:end], padding_mask[start:end], last[start:end])
            if self.training and torch.is_grad_enabled() and self.config.checkpoint_transformer:
                # Explicit reentrant mode is supported by both torch 1.11 and
                # 2.2.  RNG preservation keeps dropout identical on recompute.
                output = checkpoint(
                    self._temporal_chunk, *arguments,
                    use_reentrant=True, preserve_rng_state=True,
                )
            else:
                output = self._temporal_chunk(*arguments)
            chunks.append(output)
        merged = torch.cat(chunks, dim=0).reshape(b, h4, w4, d)
        return merged.permute(0, 3, 1, 2).contiguous()

    def forward_with_features(self, seq, valid_mask):
        """Return logits and the last observed frame's encoder feature map.

        Both outputs reuse one CNN pass.  The second output has shape
        [B,D,H//4,W//4] and supports optional training-time supervision from
        that observed frame.  It contains no decoder or future-label feature.
        Adding this method introduces no parameters or checkpoint keys.
        """
        valid_mask = self._validate_inputs(seq, valid_mask)
        features = self._encode_validated(seq, valid_mask)
        output = self.decoder(self._aggregate(features, valid_mask))
        logits = F.interpolate(output, size=seq.shape[-2:], mode="bilinear", align_corners=False)
        slots = torch.arange(seq.shape[1], device=valid_mask.device).unsqueeze(0)
        last = slots.expand_as(valid_mask).masked_fill(~valid_mask, -1).max(dim=1).values
        rows = torch.arange(seq.shape[0], device=features.device)
        return logits, features[rows, last]

    def forward(self, seq, valid_mask):
        """Return raw [B,4,H,W] logits, with no hard severity constraint."""
        return self.forward_with_features(seq, valid_mask)[0]
