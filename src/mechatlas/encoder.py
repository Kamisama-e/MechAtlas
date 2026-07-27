from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

import torch
from torch import nn


MAX_SEQUENCE_LENGTH: Final = 500
MAX_VARIABLES: Final = 12
ENCODER_FEATURE_DIM: Final = 256
ADAPTER_RANK: Final = 8
ADAPTER_PARAMETER_COUNT: Final = 4_873
MINMAX_EPSILON: Final = 1e-8
PADDING_STANDARD_DEVIATION: Final = 0.01


class EncoderNormalization(str, Enum):
    """Frozen input policies; the global policy is a diagnostic control only."""

    PAPER_PER_VARIABLE = "paper_per_variable"
    GLOBAL_MINMAX_CONTROL = "global_minmax_control"


@dataclass(frozen=True)
class PreparedEncoderInput:
    values: torch.Tensor
    normalized_observed: torch.Tensor
    null_background: torch.Tensor
    observed_length: int
    n_variables: int
    normalization: EncoderNormalization
    padding_seed: int


@dataclass(frozen=True)
class EncoderInvariantReport:
    trainable_parameter_count: int
    backbone_frozen: bool
    backbone_eval: bool
    adapter_output_shape: tuple[int, ...]
    no_target_specific_state: bool
    padding_seed_replay: bool
    source_readout_receptive_radius: int
    source_readout_causal_warmup: int


def gaussian_null_background(
    *,
    padding_seed: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Replay the frozen Gaussian canvas without consuming global RNG state."""

    if isinstance(padding_seed, bool) or not isinstance(padding_seed, int):
        raise TypeError("padding_seed must be an integer")
    if padding_seed < 0:
        raise ValueError("padding_seed must be nonnegative")
    if not dtype.is_floating_point:
        raise TypeError("encoder padding requires a floating-point dtype")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(padding_seed)
    background = torch.normal(
        mean=0.0,
        std=PADDING_STANDARD_DEVIATION,
        size=(MAX_SEQUENCE_LENGTH, MAX_VARIABLES),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return background.to(device=device, dtype=dtype)


def _validate_observed(values: torch.Tensor) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise TypeError("encoder input must be a torch.Tensor")
    if values.ndim != 2:
        raise ValueError("encoder input must have shape [T, V]")
    if values.shape[0] < 1:
        raise ValueError("encoder input must contain at least one timestep")
    if not 1 <= values.shape[1] <= MAX_VARIABLES:
        raise ValueError("encoder input must contain between one and twelve variables")
    if not torch.isfinite(values).all().item():
        raise ValueError("encoder input must contain only finite values")
    if not values.is_floating_point():
        values = values.to(dtype=torch.float32)
    return values


def normalize_observed_prefix(
    values: torch.Tensor,
    *,
    normalization: EncoderNormalization | str = EncoderNormalization.PAPER_PER_VARIABLE,
) -> torch.Tensor:
    """Truncate first, then normalize only the unpadded observed prefix."""

    observed = _validate_observed(values)[:MAX_SEQUENCE_LENGTH]
    policy = EncoderNormalization(normalization)
    if policy is EncoderNormalization.PAPER_PER_VARIABLE:
        minimum = observed.amin(dim=0, keepdim=True)
        maximum = observed.amax(dim=0, keepdim=True)
    else:
        minimum = observed.amin().reshape(1, 1)
        maximum = observed.amax().reshape(1, 1)
    return (observed - minimum) / (maximum - minimum + MINMAX_EPSILON)


def prepare_encoder_input(
    values: torch.Tensor,
    *,
    padding_seed: int,
    normalization: EncoderNormalization | str = EncoderNormalization.PAPER_PER_VARIABLE,
) -> PreparedEncoderInput:
    """Apply the frozen truncate/normalize/Gaussian-pad policy."""

    policy = EncoderNormalization(normalization)
    normalized = normalize_observed_prefix(values, normalization=policy)
    observed_length, n_variables = normalized.shape
    background = gaussian_null_background(
        padding_seed=padding_seed,
        dtype=normalized.dtype,
        device=normalized.device,
    )
    padded = background.clone()
    padded[:observed_length, :n_variables] = normalized
    assert_input_shape(padded)
    return PreparedEncoderInput(
        values=padded,
        normalized_observed=normalized,
        null_background=background,
        observed_length=observed_length,
        n_variables=n_variables,
        normalization=policy,
        padding_seed=padding_seed,
    )


class ResidualEncoderAdapter(nn.Module):
    """The sole 4,873-parameter trainable branch in the strict encoder path."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(ENCODER_FEATURE_DIM, elementwise_affine=True)
        self.down_projection = nn.Linear(
            ENCODER_FEATURE_DIM, ADAPTER_RANK, bias=True
        )
        self.activation = nn.GELU()
        self.up_projection = nn.Linear(
            ADAPTER_RANK, ENCODER_FEATURE_DIM, bias=True
        )
        self.gate = nn.Parameter(torch.zeros(()))
        assert_adapter_parameter_count(self)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != ENCODER_FEATURE_DIM:
            raise ValueError("Adapter input must have shape [B, T, 256]")
        branch = self.up_projection(
            self.activation(self.down_projection(self.layer_norm(tokens)))
        )
        return tokens + self.gate * branch


class StrictEncoderAdapter(nn.Module):
    """Frozen encoder embedding followed by the trainable adapter."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        enc_embedding = getattr(backbone, "enc_embedding", None)
        if not isinstance(enc_embedding, nn.Module):
            raise TypeError("encoder backbone must expose an enc_embedding module")
        self.backbone = backbone
        freeze_backbone(self.backbone)
        self.adapter = ResidualEncoderAdapter()
        reference = next(self.backbone.parameters(), None)
        if reference is not None and reference.is_floating_point():
            self.adapter.to(device=reference.device, dtype=reference.dtype)

    def train(self, mode: bool = True) -> StrictEncoderAdapter:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, padded_values: torch.Tensor) -> torch.Tensor:
        if padded_values.ndim != 3 or padded_values.shape[1:] != (
            MAX_SEQUENCE_LENGTH,
            MAX_VARIABLES,
        ):
            raise ValueError("Pre-token input must have shape [B, 500, 12]")
        tokens = self.backbone.enc_embedding(padded_values)
        expected = (
            padded_values.shape[0],
            MAX_SEQUENCE_LENGTH,
            ENCODER_FEATURE_DIM,
        )
        if tokens.shape != expected:
            raise ValueError(
                "encoder input embedding returned "
                f"{tuple(tokens.shape)}, expected {expected}"
            )
        return self.adapter(tokens)

    def encode_adapted(
        self, padded_values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run adapted tokens through the frozen encoder."""

        tokens = self(padded_values)
        encoded, _attentions = self.backbone.encoder(tokens)
        return tokens, encoded

    def _source_readout_receptive_radius(self) -> int:
        value_embedding = getattr(self.backbone.enc_embedding, "value_embedding", None)
        token_conv = getattr(value_embedding, "token_conv", None)
        if token_conv is None:
            return 0
        kernel_size = getattr(token_conv, "kernel_size", None)
        padding = getattr(token_conv, "padding", None)
        padding_mode = getattr(token_conv, "padding_mode", None)
        if not isinstance(kernel_size, tuple) or len(kernel_size) != 1:
            raise ValueError("encoder token embedding must expose a one-dimensional kernel")
        size = int(kernel_size[0])
        radius = size // 2
        if size % 2 != 1 or tuple(padding) != (radius,):
            raise ValueError("encoder token embedding requires a centered odd-width kernel")
        if padding_mode != "circular":
            raise ValueError("Unexpected encoder token-padding mode")
        return radius

    def source_readout(
        self,
        observed: torch.Tensor,
        *,
        padding_seed: int,
        normalization: EncoderNormalization | str = EncoderNormalization.PAPER_PER_VARIABLE,
    ) -> torch.Tensor:
        prepared = prepare_encoder_input(
            observed,
            padding_seed=padding_seed,
            normalization=normalization,
        )
        reference = self.adapter.gate
        background = prepared.null_background.to(
            device=reference.device, dtype=reference.dtype
        )
        normalized = prepared.normalized_observed.to(
            device=reference.device, dtype=reference.dtype
        )
        isolated = background.unsqueeze(0).repeat(prepared.n_variables, 1, 1)
        for source_index in range(prepared.n_variables):
            isolated[source_index, : prepared.observed_length, source_index] = (
                normalized[:, source_index]
            )

        null_output = self(background.unsqueeze(0))
        isolated_output = self(isolated)
        delta = isolated_output - null_output
        radius = self._source_readout_receptive_radius()
        warmup = 2 * radius
        readout = torch.zeros(
            (prepared.observed_length, prepared.n_variables),
            device=delta.device,
            dtype=delta.dtype,
        )
        if prepared.observed_length > warmup:
            token_start = radius
            token_stop = prepared.observed_length - radius
            aligned = (
                delta[:, token_start:token_stop]
                .square()
                .mean(dim=-1)
                .sqrt()
                .transpose(0, 1)
            )
            readout[warmup:] = aligned
        assert_source_readout_shape(
            readout,
            observed_length=prepared.observed_length,
            n_variables=prepared.n_variables,
        )
        return readout


def freeze_backbone(backbone: nn.Module) -> nn.Module:
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def assert_adapter_parameter_count(module: nn.Module) -> int:
    observed = trainable_parameter_count(module)
    if observed != ADAPTER_PARAMETER_COUNT:
        raise AssertionError(
            f"Strict encoder adapter has {observed} trainable parameters, "
            f"expected {ADAPTER_PARAMETER_COUNT}"
        )
    return observed


def assert_frozen_backbone(backbone: nn.Module) -> None:
    trainable = [
        name
        for name, parameter in backbone.named_parameters()
        if parameter.requires_grad
    ]
    if trainable:
        raise AssertionError(f"encoder backbone parameters are trainable: {trainable}")
    if backbone.training:
        raise AssertionError("encoder backbone must remain in eval mode")


def assert_input_shape(values: torch.Tensor) -> tuple[int, int]:
    expected = (MAX_SEQUENCE_LENGTH, MAX_VARIABLES)
    if values.shape != expected:
        raise AssertionError(
            f"Prepared encoder input has shape {tuple(values.shape)}, expected {expected}"
        )
    return expected


def assert_adapter_output_shape(adapter: nn.Module) -> tuple[int, int, int]:
    parameter = next(adapter.parameters())
    sample = torch.zeros(
        (2, 3, ENCODER_FEATURE_DIM),
        dtype=parameter.dtype,
        device=parameter.device,
    )
    with torch.no_grad():
        output = adapter(sample)
    expected = tuple(sample.shape)
    if output.shape != sample.shape:
        raise AssertionError(
            f"Adapter output has shape {tuple(output.shape)}, expected {expected}"
        )
    return expected


def assert_source_readout_shape(
    readout: torch.Tensor, *, observed_length: int, n_variables: int
) -> tuple[int, int]:
    expected = (observed_length, n_variables)
    if readout.shape != expected:
        raise AssertionError(
            f"Source readout has shape {tuple(readout.shape)}, expected {expected}"
        )
    return expected


def assert_no_target_specific_state(module: nn.Module) -> None:
    forbidden_fragments = (
        "target",
        "direction",
        "lag",
        "edge",
        "pair",
        "logit",
        "correlation",
    )
    offending = [
        name
        for name in module.state_dict()
        if any(fragment in name.lower() for fragment in forbidden_fragments)
    ]
    if offending:
        raise AssertionError(f"Adapter contains disallowed state: {offending}")


def assert_padding_seed_replay(padding_seed: int) -> None:
    first = gaussian_null_background(padding_seed=padding_seed)
    replay = gaussian_null_background(padding_seed=padding_seed)
    if not torch.equal(first, replay):
        raise AssertionError("Gaussian padding seed did not replay exactly")
    different = gaussian_null_background(padding_seed=padding_seed + 1)
    if torch.equal(first, different):
        raise AssertionError("Gaussian padding does not depend on its frozen seed")


def assert_encoder_invariants(
    module: StrictEncoderAdapter, *, padding_seed: int
) -> EncoderInvariantReport:
    count = assert_adapter_parameter_count(module)
    assert_frozen_backbone(module.backbone)
    output_shape = assert_adapter_output_shape(module.adapter)
    assert_no_target_specific_state(module.adapter)
    assert_padding_seed_replay(padding_seed)
    radius = module._source_readout_receptive_radius()
    return EncoderInvariantReport(
        trainable_parameter_count=count,
        backbone_frozen=True,
        backbone_eval=True,
        adapter_output_shape=output_shape,
        no_target_specific_state=True,
        padding_seed_replay=True,
        source_readout_receptive_radius=radius,
        source_readout_causal_warmup=2 * radius,
    )


__all__ = [
    "ADAPTER_PARAMETER_COUNT",
    "ADAPTER_RANK",
    "ENCODER_FEATURE_DIM",
    "MAX_SEQUENCE_LENGTH",
    "MAX_VARIABLES",
    "EncoderInvariantReport",
    "EncoderNormalization",
    "PreparedEncoderInput",
    "ResidualEncoderAdapter",
    "StrictEncoderAdapter",
    "assert_adapter_output_shape",
    "assert_adapter_parameter_count",
    "assert_frozen_backbone",
    "assert_input_shape",
    "assert_no_target_specific_state",
    "assert_padding_seed_replay",
    "assert_source_readout_shape",
    "assert_encoder_invariants",
    "freeze_backbone",
    "gaussian_null_background",
    "normalize_observed_prefix",
    "prepare_encoder_input",
    "trainable_parameter_count",
]
