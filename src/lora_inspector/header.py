"""Read a safetensors header without loading tensor bytes.

The on-disk layout is an 8-byte little-endian length, that many bytes of JSON,
then the tensor bytes. This module reads the length and the JSON only.
Callers that need the tensor bytes (the strip command, to copy them) must
read that region themselves.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import BinaryIO

from lora_inspector.errors import MalformedSafetensors, RefusedFormat

# A real trainer header, even with a large tag-frequency map, is far smaller
# than this. The cap is what stops a hostile length field from forcing a
# huge allocation.
MAX_HEADER_BYTES = 64 * 1024 * 1024
ABSOLUTE_MAX_HEADER_BYTES = 256 * 1024 * 1024
MAX_TENSORS = 200_000
MAX_METADATA_KEYS = 100_000
MAX_SHAPE_RANK = 8
MAX_DIM = 100_000_000

# Element sizes from the safetensors spec.
DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

AIRLOCK_URL = "https://github.com/Deconstruct2021/model-airlock"

PICKLE_MESSAGE = (
    "Refusing to read this file: it is a pickle checkpoint "
    "(.ckpt, .pt, or similar), not a safetensors header. "
    "lora-inspector does not unpickle model files. "
    f"See {AIRLOCK_URL} instead."
)

REFUSED_EXTENSIONS = {".ckpt", ".pt", ".pth", ".pkl", ".pickle"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    @property
    def nbytes(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]


@dataclass
class Header:
    header_size: int
    data_size: int
    indexed_bytes: int
    file_size: int
    metadata: dict[str, str]
    tensors: list[TensorInfo]
    warnings: list[str] = field(default_factory=list)


def extension_of(filename: str) -> str:
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    dot = base.rfind(".")
    if dot <= 0:
        return ""
    return base[dot:].lower()


def is_refused_extension(filename: str) -> bool:
    return extension_of(filename) in REFUSED_EXTENSIONS


def read_header(path: str, *, max_header_bytes: int = MAX_HEADER_BYTES) -> Header:
    """Read ``path``'s safetensors header.

    The file position after a successful read is the first tensor byte.
    Those bytes are not loaded.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        raise IsADirectoryError(path)
    if is_refused_extension(path):
        raise RefusedFormat(PICKLE_MESSAGE)
    file_size = os.path.getsize(path)
    with open(path, "rb") as handle:
        return read_header_from_stream(
            handle,
            file_size,
            filename=path,
            max_header_bytes=max_header_bytes,
        )


def read_header_from_stream(
    handle: BinaryIO,
    file_size: int,
    *,
    filename: str = "",
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> Header:
    if is_refused_extension(filename):
        raise RefusedFormat(PICKLE_MESSAGE)
    _check_limit(max_header_bytes)
    if file_size < 8:
        prefix = handle.read(8)
        _refuse_if_pickle_prefix(prefix)
        raise MalformedSafetensors(
            f"File is too small to contain a safetensors header ({file_size} bytes)."
        )

    prefix = handle.read(8)
    if len(prefix) < 8:
        _refuse_if_pickle_prefix(prefix)
        raise MalformedSafetensors("File ended before the 8-byte header length.")

    # Zip-packed PyTorch files start with this magic. Check it before treating
    # the bytes as a length, so the error points at a pickle loader instead of
    # complaining about a huge header.
    if prefix.startswith(b"PK\x03\x04"):
        raise RefusedFormat(PICKLE_MESSAGE)

    header_size = struct.unpack("<Q", prefix)[0]
    if header_size == 0:
        raise MalformedSafetensors("Header length is 0.")
    if header_size > max_header_bytes:
        if _looks_like_pickle_protocol(prefix):
            raise RefusedFormat(PICKLE_MESSAGE)
        raise MalformedSafetensors(
            f"Header length {header_size} exceeds the limit of {max_header_bytes} bytes."
        )
    remaining = file_size - 8
    if header_size > remaining:
        if _looks_like_pickle_protocol(prefix):
            raise RefusedFormat(PICKLE_MESSAGE)
        raise MalformedSafetensors(
            f"Header length {header_size} exceeds the remaining file size ({remaining} bytes)."
        )

    raw = handle.read(header_size)
    if len(raw) != header_size:
        raise MalformedSafetensors("Header is truncated.")
    # Tensor bytes begin here. Do not read them.
    data_size = file_size - 8 - header_size
    return _parse_header(
        raw,
        header_size=header_size,
        data_size=data_size,
        file_size=file_size,
        pickle_prefix=_looks_like_pickle_protocol(prefix),
    )


def _check_limit(max_header_bytes: int) -> None:
    if isinstance(max_header_bytes, bool) or not isinstance(max_header_bytes, int):
        raise MalformedSafetensors("max_header_bytes must be an integer.")
    if max_header_bytes < 2:
        raise MalformedSafetensors("max_header_bytes must be at least 2.")
    if max_header_bytes > ABSOLUTE_MAX_HEADER_BYTES:
        raise MalformedSafetensors(
            f"max_header_bytes cannot exceed {ABSOLUTE_MAX_HEADER_BYTES}."
        )


def _looks_like_pickle_protocol(prefix: bytes) -> bool:
    # Protocols 2 through 5 start with 0x80 and the protocol number. A genuine
    # safetensors length can also start with those bytes (for example a
    # 640-byte header), so this is only a refusal when the JSON does not parse
    # or the length is absurd.
    return len(prefix) >= 2 and prefix[0] == 0x80 and 2 <= prefix[1] <= 5


def _refuse_if_pickle_prefix(prefix: bytes) -> None:
    if prefix.startswith(b"PK\x03\x04") or _looks_like_pickle_protocol(prefix):
        raise RefusedFormat(PICKLE_MESSAGE)


def _parse_header(
    raw: bytes,
    *,
    header_size: int,
    data_size: int,
    file_size: int,
    pickle_prefix: bool,
) -> Header:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        if pickle_prefix or raw.startswith(b"PK"):
            raise RefusedFormat(PICKLE_MESSAGE) from exc
        raise MalformedSafetensors("Header is not valid UTF-8.") from exc
    try:
        payload = json.loads(text)
    except RecursionError as exc:
        raise MalformedSafetensors("Header JSON is nested too deeply.") from exc
    except json.JSONDecodeError as exc:
        if pickle_prefix or raw.startswith(b"PK"):
            raise RefusedFormat(PICKLE_MESSAGE) from exc
        raise MalformedSafetensors(f"Header is not valid JSON ({exc.msg}).") from exc
    if not isinstance(payload, dict):
        raise MalformedSafetensors("Header JSON must be an object.")

    metadata = _parse_metadata(payload.get("__metadata__", {}))
    tensors: list[TensorInfo] = []
    for name, info in payload.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or name == "":
            raise MalformedSafetensors("A tensor name is empty or not a string.")
        tensors.append(_parse_tensor(name, info, data_size))
        if len(tensors) > MAX_TENSORS:
            raise MalformedSafetensors(
                f"Header lists more than {MAX_TENSORS} tensors."
            )
    indexed = 0
    for tensor in tensors:
        indexed += tensor.nbytes
    warnings = _overlap_warnings(tensors)
    if indexed > data_size and data_size >= 0:
        warnings.append(
            "Bytes indexed by tensors exceed the data region because ranges overlap."
        )
    return Header(
        header_size=header_size,
        data_size=data_size,
        indexed_bytes=indexed,
        file_size=file_size,
        metadata=metadata,
        tensors=tensors,
        warnings=warnings,
    )


def _parse_metadata(raw: object) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise MalformedSafetensors("__metadata__ must be an object.")
    if len(raw) > MAX_METADATA_KEYS:
        raise MalformedSafetensors(
            f"__metadata__ has more than {MAX_METADATA_KEYS} keys."
        )
    metadata: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or key == "":
            raise MalformedSafetensors("__metadata__ keys must be non-empty strings.")
        if key == "__metadata__":
            raise MalformedSafetensors("__metadata__ cannot contain itself.")
        # The spec requires every metadata value to be a string. Numbers and
        # objects here mean the header is not safetensors metadata.
        if not isinstance(value, str):
            raise MalformedSafetensors(
                f"Metadata {key!r} is not a string. safetensors requires string values."
            )
        metadata[key] = value
    return metadata


def _parse_tensor(name: str, info: object, data_size: int) -> TensorInfo:
    if not isinstance(info, dict):
        raise MalformedSafetensors(f"Tensor {name!r} must be a JSON object.")
    dtype = info.get("dtype")
    shape = info.get("shape")
    offsets = info.get("data_offsets")
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise MalformedSafetensors(f"Tensor {name!r} has an unknown dtype {dtype!r}.")
    if not isinstance(shape, list) or len(shape) > MAX_SHAPE_RANK:
        raise MalformedSafetensors(f"Tensor {name!r} has an invalid shape.")
    dims: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 or dim > MAX_DIM:
            raise MalformedSafetensors(
                f"Tensor {name!r} has a shape dimension outside 0..{MAX_DIM}."
            )
        dims.append(dim)
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or isinstance(offsets[0], bool)
        or isinstance(offsets[1], bool)
        or not isinstance(offsets[0], int)
        or not isinstance(offsets[1], int)
    ):
        raise MalformedSafetensors(f"Tensor {name!r} has invalid data_offsets.")
    start, end = offsets
    if start < 0 or end < start or end > data_size:
        raise MalformedSafetensors(
            f"Tensor {name!r} data_offsets [{start}, {end}] are outside the data region (0..{data_size})."
        )
    expected = _expected_nbytes(tuple(dims), DTYPE_SIZES[dtype], name)
    actual = end - start
    if expected != actual:
        raise MalformedSafetensors(
            f"Tensor {name!r} spans {actual} bytes but dtype {dtype} and shape {dims} require {expected}."
        )
    return TensorInfo(name=name, dtype=dtype, shape=tuple(dims), data_offsets=(start, end))


def _expected_nbytes(shape: tuple[int, ...], element_size: int, name: str) -> int:
    # A scalar is shape [] and one element.
    elements = 1
    for dim in shape:
        if dim != 0 and elements > (2**62) // dim:
            raise MalformedSafetensors(f"Tensor {name!r} shape is too large.")
        elements *= dim
    return elements * element_size


def _overlap_warnings(tensors: list[TensorInfo]) -> list[str]:
    ranges = sorted(
        (
            (tensor.data_offsets[0], tensor.data_offsets[1], tensor.name)
            for tensor in tensors
            if tensor.nbytes > 0
        ),
        key=lambda item: (item[0], item[1]),
    )
    warnings: list[str] = []
    last_end = -1
    last_name = ""
    for start, end, name in ranges:
        if start < last_end:
            warnings.append(f"Tensor data ranges overlap ({last_name} and {name}).")
            if len(warnings) >= 20:
                warnings.append("Further overlapping ranges were not listed.")
                break
        if end > last_end:
            last_end = end
            last_name = name
    return warnings
