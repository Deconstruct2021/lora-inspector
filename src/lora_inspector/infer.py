"""Guess network type, rank, blocks, and base family from tensor names and shapes.

These are inferences. They do not read ``__metadata__``. A trainer can name
tensors however it likes, so a weak or conflicting header stays ``unknown``
rather than being forced into SD1.x, SDXL, or Flux-style.

Base-family labels are only: SD1.x, SDXL, Flux-style, other, unknown.
``other`` means the names or widths match a known pattern that is none of
the first three (for example SD2.x context width 1024, or SD3-style
``joint_blocks``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from lora_inspector.header import TensorInfo

INFERRED = "inferred"

# Longest match wins. ``.alpha`` is last once lengths are sorted.
_ADAPTER_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        (
            ".lora_down.weight",
            ".lora_up.weight",
            ".lora_A.default.weight",
            ".lora_B.default.weight",
            ".lora_A.weight",
            ".lora_B.weight",
            ".lora.down.weight",
            ".lora.up.weight",
            ".lora_mid.weight",
            ".hada_w1_a.weight",
            ".hada_w1_b.weight",
            ".hada_w2_a.weight",
            ".hada_w2_b.weight",
            ".hada_w1_a",
            ".hada_w1_b",
            ".hada_w2_a",
            ".hada_w2_b",
            ".lokr_w1_a.weight",
            ".lokr_w1_b.weight",
            ".lokr_w2_a.weight",
            ".lokr_w2_b.weight",
            ".lokr_w1_a",
            ".lokr_w1_b",
            ".lokr_w2_a",
            ".lokr_w2_b",
            ".lokr_w1.weight",
            ".lokr_w2.weight",
            ".lokr_w1",
            ".lokr_w2",
            ".oft_diag",
            ".dora_scale.weight",
            ".dora_scale",
            ".alpha",
        ),
        key=len,
        reverse=True,
    )
)

_DOWN_SUFFIXES = {
    ".lora_down.weight",
    ".lora_A.weight",
    ".lora_A.default.weight",
    ".lora.down.weight",
}
_UP_SUFFIXES = {
    ".lora_up.weight",
    ".lora_B.weight",
    ".lora_B.default.weight",
    ".lora.up.weight",
}

_CHECKPOINT_MARKERS = (
    "diffusion_model",
    "input_blocks",
    "output_blocks",
    "middle_block",
    "down_blocks",
    "up_blocks",
    "mid_block",
    "first_stage_model",
    "cond_stage_model",
    "conditioner",
    "double_blocks",
    "single_blocks",
    "single_transformer_blocks",
)

_BLOCK_ORDER = ("DiT", "UNet", "text encoder", "VAE", "other")


@dataclass
class Inference:
    field: str
    value: str
    evidence: list[str] = field(default_factory=list)
    label: str = INFERRED

    def as_dict(self) -> dict[str, object]:
        return {
            "field": self.field,
            "label": self.label,
            "value": self.value,
            "evidence": list(self.evidence),
        }


@dataclass
class ModuleRank:
    name: str
    block: str
    kind: str
    rank: int | None
    detail: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "block": self.block,
            "kind": self.kind,
            "rank": self.rank,
            "detail": self.detail,
        }


@dataclass
class TensorRead:
    inferences: list[Inference]
    modules: list[ModuleRank]


def infer_tensors(tensors: list[TensorInfo]) -> TensorRead:
    grouped: dict[str, list[tuple[str, TensorInfo]]] = {}
    order: list[str] = []
    adapter_tensors = 0
    plain_tensors = 0
    plain_names: list[str] = []
    dora = 0
    alpha = 0
    for tensor in tensors:
        suffix = _suffix(tensor.name)
        if suffix is None and not _adapter_fragment(tensor.name):
            plain_tensors += 1
            plain_names.append(tensor.name)
            continue
        adapter_tensors += 1
        if suffix in {".dora_scale", ".dora_scale.weight"}:
            dora += 1
        if suffix == ".alpha":
            alpha += 1
        if suffix is None:
            # Recognized as an adapter by a fragment, but not a known suffix.
            # Keep it out of the plain-weight count. It does not form a module.
            continue
        module = tensor.name[: -len(suffix)]
        if module.endswith("."):
            module = module[:-1]
        if module not in grouped:
            order.append(module)
            grouped[module] = []
        grouped[module].append((suffix, tensor))

    modules = [_module_rank(name, grouped[name]) for name in order]
    modules = [module for module in modules if module.kind != "skip"]

    network = _network_inference(
        modules=modules,
        adapter_tensors=adapter_tensors,
        plain_tensors=plain_tensors,
        dora=dora,
        alpha=alpha,
        plain_names=plain_names,
    )
    family = _family_inference(tensors)
    blocks = _block_inference(tensors)
    rank = _rank_inference(modules)
    inferences = [network, family, blocks]
    if rank is not None:
        inferences.append(rank)
    return TensorRead(inferences=inferences, modules=modules)


def _suffix(name: str) -> str | None:
    for suffix in _ADAPTER_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    return None


def _adapter_fragment(name: str) -> bool:
    lowered = name.lower()
    return any(
        fragment in lowered
        for fragment in (
            "lora_down",
            "lora_up",
            "lora_a",
            "lora_b",
            "lora.down",
            "lora.up",
            "hada_w",
            "lokr_",
            "oft_diag",
            "dora_scale",
        )
    )


def _module_rank(name: str, parts: list[tuple[str, TensorInfo]]) -> ModuleRank:
    suffixes = {suffix for suffix, _tensor in parts}
    by_suffix = {suffix: tensor for suffix, tensor in parts}
    block = classify_block(name)
    found: list[tuple[str, int | None, str]] = []
    if suffixes & (_DOWN_SUFFIXES | _UP_SUFFIXES | {".lora_mid.weight"}):
        down = _first(by_suffix, _DOWN_SUFFIXES)
        up = _first(by_suffix, _UP_SUFFIXES)
        rank, detail = _lora_rank(down, up)
        if rank is None and down is None and up is None:
            detail = "lora_mid tensor only; rank was not inferred"
        found.append(("LoRA", rank, detail))
    if any(suffix.startswith(".hada_") for suffix in suffixes):
        rank, detail = _loha_rank(by_suffix)
        found.append(("LyCORIS/LoHa", rank, detail))
    if any(suffix.startswith(".lokr_") for suffix in suffixes):
        rank, detail = _lokr_rank(by_suffix)
        found.append(("LyCORIS/LoKr", rank, detail))
    if ".oft_diag" in suffixes:
        found.append(("LyCORIS/OFT", None, "oft_diag tensor; a LoRA-style rank was not inferred"))
    if not found:
        return ModuleRank(name=name, block=block, kind="skip", rank=None, detail="alpha or scale only")
    if len(found) > 1:
        detail = "; ".join(f"{kind}: {item_detail}" for kind, _rank, item_detail in found)
        return ModuleRank(name=name, block=block, kind="mixed", rank=None, detail=detail)
    kind, rank, detail = found[0]
    return ModuleRank(name=name, block=block, kind=kind, rank=rank, detail=detail)


def _first(by_suffix: dict[str, TensorInfo], names: set[str]) -> TensorInfo | None:
    for name in _ADAPTER_SUFFIXES:
        if name in names and name in by_suffix:
            return by_suffix[name]
    return None


def _lora_rank(down: TensorInfo | None, up: TensorInfo | None) -> tuple[int | None, str]:
    if down is not None and down.nbytes == 0:
        down = None
    if up is not None and up.nbytes == 0:
        up = None
    if down is None and up is None:
        return None, "down and up matrices are missing or empty"
    if down is not None and up is not None and len(down.shape) >= 1 and len(up.shape) >= 2:
        down_rank = down.shape[0]
        up_rank = up.shape[1]
        if down_rank == up_rank:
            return down_rank, (
                f"lora down shape {list(down.shape)} and up shape {list(up.shape)} "
                "agree (rank is down.shape[0] and up.shape[1])"
            )
        if len(down.shape) == 2 and len(up.shape) == 2 and down.shape[1] == up.shape[0]:
            return down.shape[1], (
                f"lora down shape {list(down.shape)} and up shape {list(up.shape)} "
                "agree on a transposed layout (rank is down.shape[1])"
            )
        return None, (
            f"lora down shape {list(down.shape)} and up shape {list(up.shape)} "
            "do not agree on a rank"
        )
    if down is not None and len(down.shape) >= 1:
        return down.shape[0], (
            f"rank from down shape {list(down.shape)} axis 0; matching up matrix absent"
        )
    if up is not None and len(up.shape) >= 2:
        return up.shape[1], (
            f"rank from up shape {list(up.shape)} axis 1; matching down matrix absent"
        )
    return None, "adapter matrix shape is too small to read a rank"


def _loha_rank(by_suffix: dict[str, TensorInfo]) -> tuple[int | None, str]:
    w1a = _first_present(by_suffix, (".hada_w1_a", ".hada_w1_a.weight"))
    w1b = _first_present(by_suffix, (".hada_w1_b", ".hada_w1_b.weight"))
    w2a = _first_present(by_suffix, (".hada_w2_a", ".hada_w2_a.weight"))
    if w1a is None or len(w1a.shape) < 1 or w1a.nbytes == 0:
        return None, "hada_w1_a is missing or empty, so LoHa rank was not inferred"
    rank = w1a.shape[0]
    disagreed = False
    if w1b is not None and len(w1b.shape) >= 2 and w1b.shape[1] != rank:
        disagreed = True
    if w2a is not None and len(w2a.shape) >= 1 and w2a.shape[0] != rank:
        disagreed = True
    shapes = [list(tensor.shape) for tensor in (w1a, w1b, w2a) if tensor is not None]
    if disagreed:
        return None, f"LoHa factor shapes do not agree: {shapes}"
    return rank, f"LoHa rank from hada_w1_a shape[0]; factor shapes {shapes}"


def _lokr_rank(by_suffix: dict[str, TensorInfo]) -> tuple[int | None, str]:
    factor = _first_present(by_suffix, (".lokr_w1_a", ".lokr_w1_a.weight"))
    if factor is not None and len(factor.shape) >= 1 and factor.nbytes > 0:
        return factor.shape[0], (
            f"LoKr factor rank from lokr_w1_a shape {list(factor.shape)} axis 0"
        )
    full = [
        tensor
        for suffix, tensor in by_suffix.items()
        if suffix in {".lokr_w1", ".lokr_w2", ".lokr_w1.weight", ".lokr_w2.weight"}
    ]
    shapes = [list(tensor.shape) for tensor in full]
    if shapes:
        return None, (
            "LoKr full factors are present and were not reduced to a single LoRA rank; "
            f"shapes {shapes}"
        )
    return None, "LoKr tensors did not include a readable factor shape"


def _first_present(
    by_suffix: dict[str, TensorInfo], names: tuple[str, ...]
) -> TensorInfo | None:
    for name in names:
        if name in by_suffix:
            return by_suffix[name]
    return None


def _network_inference(
    *,
    modules: list[ModuleRank],
    adapter_tensors: int,
    plain_tensors: int,
    dora: int,
    alpha: int,
    plain_names: list[str],
) -> Inference:
    counts = Counter(module.kind for module in modules)
    kinds = [kind for kind in ("LoRA", "LyCORIS/LoHa", "LyCORIS/LoKr", "LyCORIS/OFT") if counts[kind]]
    # Checkpoint markers are judged from non-adapter names only. LoRA keys
    # contain fragments like "down_blocks", and those are not full weights.
    checkpoint = _looks_like_checkpoint(plain_names) and plain_tensors > 0
    if counts["mixed"]:
        kinds = [*kinds, "mixed"]
    evidence = [
        f"{adapter_tensors} adapter-like tensors, {plain_tensors} other tensors, "
        f"{alpha} alpha tensors, {dora} dora_scale tensors"
    ]
    for kind in kinds:
        noun = "module" if counts[kind] == 1 else "modules"
        evidence.append(f"{counts[kind]} {kind} {noun}")
    if checkpoint:
        evidence.append("tensor names include a full-checkpoint prefix")
    elif plain_tensors and not kinds:
        evidence.append(
            "weights do not use LoRA, LoHa, or LoKr names, and do not match known checkpoint prefixes"
        )

    if len(kinds) == 1 and plain_tensors == 0:
        value = kinds[0]
    elif len(kinds) == 1 and plain_tensors > 0 and not checkpoint:
        # Stray tensors that are not a checkpoint structure. Still report the
        # adapter, and keep the stray count in the evidence above.
        value = kinds[0]
        evidence.append(
            "non-adapter tensors are present but do not match known checkpoint prefixes"
        )
    elif len(kinds) == 1 and checkpoint:
        value = "mixed"
    elif len(kinds) > 1:
        value = "mixed"
    elif checkpoint:
        value = "full checkpoint"
    else:
        value = "unknown"
    return Inference(field="network_type", value=value, evidence=evidence)


def _looks_like_checkpoint(names: list[str]) -> bool:
    for name in names:
        lowered = name.lower()
        if any(marker in lowered for marker in _CHECKPOINT_MARKERS):
            return True
    return False


def classify_block(name: str) -> str:
    lowered = name.lower()
    if any(
        marker in lowered
        for marker in (
            "double_blocks",
            "single_blocks",
            "single_transformer_blocks",
            "joint_blocks",
            "joint_attn",
        )
    ):
        return "DiT"
    if lowered.startswith("lora_te1_") or lowered.startswith("lora_te2_") or lowered.startswith("lora_te_"):
        return "text encoder"
    if any(
        marker in lowered
        for marker in (
            "text_encoder",
            "text_model",
            "cond_stage_model",
            "conditioner",
            "clip_l",
            "clip_g",
        )
    ):
        return "text encoder"
    if (
        lowered.startswith("lora_unet_")
        or lowered.startswith("unet.")
        or ".unet." in lowered
        or any(
            marker in lowered
            for marker in (
                "diffusion_model",
                "input_blocks",
                "output_blocks",
                "middle_block",
                "down_blocks",
                "up_blocks",
                "mid_block",
            )
        )
    ):
        return "UNet"
    if lowered.startswith("vae.") or ".vae." in lowered or "first_stage_model" in lowered:
        return "VAE"
    return "other"


def _block_inference(tensors: list[TensorInfo]) -> Inference:
    counts: Counter[str] = Counter(classify_block(tensor.name) for tensor in tensors)
    if not tensors:
        return Inference(
            field="blocks",
            value="unknown",
            evidence=["the header lists no tensors"],
        )
    present = [block for block in _BLOCK_ORDER if counts[block]]
    evidence = [f"{block}: {counts[block]} tensors" for block in present]
    if present == ["other"]:
        value = "other"
    else:
        value = ", ".join(present)
    return Inference(field="blocks", value=value, evidence=evidence)


def _rank_inference(modules: list[ModuleRank]) -> Inference | None:
    ranked = [module for module in modules if module.kind != "skip"]
    if not ranked:
        return None
    agreed = [module for module in ranked if module.rank is not None]
    disagreed = [module for module in ranked if module.rank is None]
    histogram: Counter[int] = Counter(module.rank for module in agreed if module.rank is not None)
    evidence: list[str] = []
    if histogram:
        parts = [f"rank {rank}: {count} modules" for rank, count in sorted(histogram.items())]
        evidence.append("; ".join(parts))
    if disagreed:
        evidence.append(f"{len(disagreed)} modules had no single rank")
        # One example keeps the evidence checkable without dumping every name.
        evidence.append(f"example: {disagreed[0].name}: {disagreed[0].detail}")
    if not agreed:
        return Inference(field="rank", value="unknown", evidence=evidence or ["no readable adapter rank"])
    if len(histogram) == 1:
        rank = next(iter(histogram))
        return Inference(field="rank", value=str(rank), evidence=evidence)
    return Inference(field="rank", value="mixed", evidence=evidence)


def _family_inference(tensors: list[TensorInfo]) -> Inference:
    names = [tensor.name.lower() for tensor in tensors]
    evidence: list[str] = []
    signals: set[str] = set()

    def has(*fragments: str) -> bool:
        return any(fragment in name for name in names for fragment in fragments)

    if has(
        "double_blocks",
        "single_blocks",
        "single_transformer_blocks",
        "img_attn",
        "txt_attn",
    ) or (has("img_in") and has("txt_in")):
        signals.add("Flux-style")
        evidence.append(
            "tensor names include Flux-style markers "
            "(double_blocks, single_blocks, single_transformer_blocks, img_attn, txt_attn, or img_in with txt_in)"
        )
    if has("joint_blocks", "joint_attn") or has("lora_te3_", "text_encoder_3"):
        signals.add("other")
        evidence.append(
            "tensor names include SD3-style markers (joint_blocks, joint_attn, or a third text encoder)"
        )

    widths = sorted(set(_context_widths(tensors)))
    if widths:
        evidence.append(
            "cross-attention key/value in-features: " + ", ".join(str(width) for width in widths)
        )
        if widths == [768]:
            signals.add("SD1.x")
        elif widths == [2048]:
            signals.add("SDXL")
        elif widths == [1024]:
            signals.add("other")
            evidence.append(
                "in-features 1024 match SD2.x rather than SD1.x (768), SDXL (2048), or Flux"
            )
        elif set(widths) <= {768, 2048} and 2048 in widths and "Flux-style" not in signals:
            # 2048 is the SDXL UNet context width. 768 may be another tensor
            # that also matched the cross-attention name rule.
            signals.add("SDXL")
            evidence.append(
                "both widths were seen; 2048 is treated as the SDXL cross-attention context width"
            )
        else:
            signals.add("other")
            if len(widths) > 1:
                evidence.append("more than one cross-attention width, and none of the single-width rules applied")
            else:
                evidence.append("cross-attention width is not 768, 1024, or 2048")

    # A second text encoder is how kohya names SDXL LoRAs (lora_te1 / lora_te2).
    # Flux files also carry CLIP and T5 keys, so this does not add SDXL when
    # Flux markers are already present.
    if has("lora_te1_", "lora_te2_", "text_encoder_2"):
        evidence.append(
            "tensor names include a second text encoder (lora_te1, lora_te2, or text_encoder_2)"
        )
        if "Flux-style" not in signals and "other" not in signals:
            signals.add("SDXL")

    if signals == {"SD1.x"}:
        value = "SD1.x"
    elif signals == {"SDXL"}:
        value = "SDXL"
    elif signals == {"Flux-style"}:
        value = "Flux-style"
    elif signals == {"other"}:
        value = "other"
    elif not signals:
        value = "unknown"
        if has("down_blocks", "input_blocks", "lora_unet_", "mid_block"):
            evidence.append(
                "UNet-style names are present, but there is no cross-attention width "
                "to separate SD1.x, SD2.x, and SDXL"
            )
        else:
            evidence.append(
                "tensor names and shapes do not match SD1.x, SDXL, or Flux-style patterns"
            )
    else:
        value = "unknown"
        evidence.append("signals disagree: " + ", ".join(sorted(signals)))
    return Inference(field="base_family", value=value, evidence=evidence)


def _context_widths(tensors: list[TensorInfo]) -> list[int]:
    widths: list[int] = []
    for tensor in tensors:
        lowered = tensor.name.lower()
        if not _is_cross_attn_kv(lowered):
            continue
        if _is_up_matrix(lowered):
            continue
        width = _in_features(tensor, lowered)
        if width is not None:
            widths.append(width)
    return widths


def _is_cross_attn_kv(lowered: str) -> bool:
    # attn2 is the cross-attention in SD UNet blocks. attn1 is self-attention
    # and its width is the channel count, not the text context width.
    return any(
        marker in lowered
        for marker in ("attn2.to_k", "attn2.to_v", "attn2_to_k", "attn2_to_v")
    )


def _is_up_matrix(lowered: str) -> bool:
    return any(
        lowered.endswith(suffix)
        for suffix in (
            ".lora_up.weight",
            ".lora_b.weight",
            ".lora_b.default.weight",
            ".lora.up.weight",
        )
    )


def _in_features(tensor: TensorInfo, lowered: str) -> int | None:
    if tensor.nbytes == 0 or not tensor.shape:
        return None
    # LoRA down / lora_A is [rank, in] or [rank, in, kernel, kernel].
    # A full weight is [out, in] or [out, in, kernel, kernel].
    # In both layouts the input axis is the last axis for 2D and axis 1 for 4D.
    down = any(marker in lowered for marker in ("lora_down", "lora_a", "lora.down"))
    if len(tensor.shape) == 2:
        return tensor.shape[-1]
    if len(tensor.shape) == 4 and (down or not _is_up_matrix(lowered)):
        return tensor.shape[1]
    return None
