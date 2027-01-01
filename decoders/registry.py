"""Central registry for pluggable bead decoding algorithms."""

from __future__ import annotations

from collections import OrderedDict

from decoders.base import DecoderSpec
from decoders.builtins import BUILTIN_DECODERS

DEFAULT_DECODER_ID = "heuristic_lr_v9"

_REGISTRY: OrderedDict[str, DecoderSpec] = OrderedDict()


def register_decoder(spec: DecoderSpec, *, overwrite: bool = False) -> None:
    if spec.id in _REGISTRY and not overwrite:
        raise ValueError(f"Decoder already registered: {spec.id}")
    _REGISTRY[spec.id] = spec


def get_decoder(decoder_id: str) -> DecoderSpec:
    try:
        return _REGISTRY[str(decoder_id)]
    except KeyError as exc:
        available = ", ".join(_REGISTRY.keys())
        raise ValueError(
            f"Unknown decoder '{decoder_id}'. Available decoders: {available}"
        ) from exc


def list_decoders() -> list[DecoderSpec]:
    return list(_REGISTRY.values())


for _builtin in BUILTIN_DECODERS:
    register_decoder(_builtin)
