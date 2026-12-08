"""Write a copy whose metadata has local paths removed.

Tensor bytes are copied unchanged. They are compared with the input before
the copy is kept. The input file is never replaced.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

from lora_inspector import __version__
from lora_inspector.errors import LoraInspectorError
from lora_inspector.header import TensorInfo, read_header
from lora_inspector.privacy import redact_paths, scan_metadata

_CHUNK = 1024 * 1024


def strip_file(src: str, dst: str, *, max_header_bytes: int) -> dict[str, object]:
    source = Path(src)
    target = Path(dst)
    if not source.exists():
        raise FileNotFoundError(src)
    if not source.is_file():
        raise LoraInspectorError(f"Not a file: {src}")
    if target.suffix.lower() != ".safetensors":
        raise LoraInspectorError("Output must use a .safetensors name.")
    if _same_path(source, target):
        raise LoraInspectorError("Refusing to overwrite the input file.")
    if target.exists():
        raise LoraInspectorError(f"Output already exists: {target}")
    if not target.parent.exists():
        raise LoraInspectorError(f"Output directory does not exist: {target.parent}")

    header = read_header(str(source), max_header_bytes=max_header_bytes)
    scan = scan_metadata(header.metadata)
    data_start = 8 + header.header_size
    digest = _hash_region(source, data_start, header.data_size)
    payload = build_header_bytes(header.tensors, scan.metadata)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".partial",
        dir=target.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(struct.pack("<Q", len(payload)))
            handle.write(payload)
            _copy_region(source, handle, data_start, header.data_size)
        checked = read_header(str(tmp_path), max_header_bytes=max_header_bytes)
        if checked.data_size != header.data_size or not _regions_equal(
            source,
            data_start,
            tmp_path,
            8 + checked.header_size,
            header.data_size,
        ):
            raise LoraInspectorError(
                "Refusing to keep the output: tensor bytes did not match the input."
            )
        if _hash_region(tmp_path, 8 + checked.header_size, checked.data_size) != digest:
            raise LoraInspectorError(
                "Refusing to keep the output: tensor hash did not match the input."
            )
        if not _same_tensors(header.tensors, checked.tensors):
            raise LoraInspectorError(
                "Refusing to keep the output: tensor headers did not match the input."
            )
        if checked.metadata != scan.metadata:
            raise LoraInspectorError(
                "Refusing to keep the output: cleaned metadata did not round-trip."
            )
        if target.exists():
            raise LoraInspectorError(f"Output already exists: {target}")
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    changed = [redact_paths(key)[0] for key in scan.changed_keys]
    findings = [
        {"key": redact_paths(item.key)[0], "kind": item.kind, "count": item.count}
        for item in scan.findings
    ]
    return {
        "tool": "lora-inspector",
        "version": __version__,
        "input": str(source),
        "output": str(target),
        "input_file_size_bytes": source.stat().st_size,
        "output_file_size_bytes": target.stat().st_size,
        "tensor_data_bytes": header.data_size,
        "tensor_data_sha256": digest,
        "verified": True,
        "metadata_keys_changed": changed,
        "privacy": {"findings": findings},
        "warnings": [*header.warnings, *scan.warnings],
    }


def build_header_bytes(tensors: list[TensorInfo], metadata: dict[str, str]) -> bytes:
    """Serialize a header. ``data_offsets`` stay relative to the data region."""

    payload: dict[str, object] = {}
    for tensor in tensors:
        payload[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "data_offsets": [tensor.data_offsets[0], tensor.data_offsets[1]],
        }
    if metadata:
        payload["__metadata__"] = metadata
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    padding = (8 - (len(raw) % 8)) % 8
    return raw + b" " * padding


def _copy_region(src: Path, handle: object, start: int, length: int) -> None:
    remaining = length
    with src.open("rb") as incoming:
        incoming.seek(start)
        while remaining:
            chunk = incoming.read(min(_CHUNK, remaining))
            if len(chunk) == 0:
                raise LoraInspectorError("Input ended before the tensor data did.")
            handle.write(chunk)  # type: ignore[attr-defined]
            remaining -= len(chunk)


def _hash_region(path: Path, start: int, length: int) -> str:
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining:
            chunk = handle.read(min(_CHUNK, remaining))
            if len(chunk) == 0:
                raise LoraInspectorError("Input ended before the tensor data did.")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def _regions_equal(left: Path, left_start: int, right: Path, right_start: int, length: int) -> bool:
    remaining = length
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        left_handle.seek(left_start)
        right_handle.seek(right_start)
        while remaining:
            size = min(_CHUNK, remaining)
            left_chunk = left_handle.read(size)
            right_chunk = right_handle.read(size)
            if left_chunk != right_chunk or len(left_chunk) != size:
                return False
            remaining -= size
    return True


def _same_tensors(left: list[TensorInfo], right: list[TensorInfo]) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if (a.name, a.dtype, a.shape, a.data_offsets) != (
            b.name,
            b.dtype,
            b.shape,
            b.data_offsets,
        ):
            return False
    return True


def _same_path(left: Path, right: Path) -> bool:
    try:
        if left.exists() and right.exists():
            return left.samefile(right)
    except OSError:
        pass
    return left.resolve() == right.resolve()
