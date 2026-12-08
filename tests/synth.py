"""Build tiny synthetic safetensors files for tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from lora_inspector.analyze import analyze_file
from lora_inspector.header import DTYPE_SIZES, MAX_HEADER_BYTES


def nbytes(dtype: str, shape: list[int]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count * DTYPE_SIZES[dtype]


def tensor_bytes(dtype: str, shape: list[int], data: bytes | None = None) -> bytes:
    size = nbytes(dtype, shape)
    if data is None:
        return bytes((index * 17 + 3) & 0xFF for index in range(size))
    if len(data) != size:
        raise ValueError(f"expected {size} bytes, got {len(data)}")
    return data


def write_safetensors(path, tensors, metadata=None, *, header_size=None) -> Path:
    """``tensors`` is a list of ``(name, dtype, shape)`` or ``(name, dtype, shape, data)``."""

    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for item in tensors:
        if len(item) == 3:
            name, dtype, shape = item
            data = None
        else:
            name, dtype, shape, data = item
        raw = tensor_bytes(dtype, list(shape), data)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    if metadata is not None:
        header["__metadata__"] = metadata
    return write_header(path, header, b"".join(blobs), header_size=header_size)


def write_header(path, header_obj, data: bytes, *, header_size=None, pad: bool = True) -> Path:
    raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    if header_size is None:
        if pad:
            raw += b" " * ((8 - (len(raw) % 8)) % 8)
    else:
        if len(raw) > header_size:
            raise ValueError(f"header needs {len(raw)} bytes, limit is {header_size}")
        raw += b" " * (header_size - len(raw))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return destination


def write_raw(path, blob: bytes) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(blob)
    return destination


def lora_pair(module, rank, in_features, out_features, *, down="lora_down", up="lora_up", dtype="F16"):
    return [
        (f"{module}.{down}.weight", dtype, [rank, in_features]),
        (f"{module}.{up}.weight", dtype, [out_features, rank]),
    ]


def load_report(directory, name, tensors, metadata=None, *, redact=False, header_size=None):
    path = write_safetensors(Path(directory) / name, tensors, metadata, header_size=header_size)
    report = analyze_file(str(path), redact=redact, max_header_bytes=MAX_HEADER_BYTES)
    return path, report


def inferred_map(report):
    return {item["field"]: item for item in report["inferred"]}


def stated_map(report):
    return {field["key"]: field for field in report["stated_in_metadata"]}
