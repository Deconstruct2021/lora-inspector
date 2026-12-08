"""Header bounds, refusal of pickle files, and not reading tensor bytes."""

from __future__ import annotations

import io
import struct

import pytest

from lora_inspector.errors import MalformedSafetensors, RefusedFormat
from lora_inspector.header import (
    ABSOLUTE_MAX_HEADER_BYTES,
    AIRLOCK_URL,
    MAX_DIM,
    MAX_HEADER_BYTES,
    read_header,
    read_header_from_stream,
)
from synth import load_report, write_header, write_raw, write_safetensors


class Watch(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.sizes: list[int] = []

    def read(self, n=-1):
        self.sizes.append(n)
        if isinstance(n, int) and n > 1024 * 1024:
            raise AssertionError(f"tried to read {n} bytes")
        return super().read(n)


def test_reads_header_only_and_reports_sizes(tmp_path):
    sentinel = b"TENSORBYTES"
    path, report = load_report(
        tmp_path,
        "sample.safetensors",
        [("marker", "U8", [len(sentinel)], sentinel)],
        {"ss_network_dim": "4"},
    )
    blob = path.read_bytes()
    assert report["tensor_bytes_loaded"] is False
    assert report["file_size_bytes"] == len(blob)
    assert report["tensor_data_bytes"] == len(blob) - 8 - report["header_size_bytes"]
    assert report["indexed_tensor_bytes"] == len(sentinel)
    assert "TENSORBYTES" not in str(report)
    assert stated_value(report, "ss_network_dim") == "4"

    watched = Watch(blob)
    header = read_header_from_stream(
        watched,
        len(blob),
        filename=str(path),
        max_header_bytes=MAX_HEADER_BYTES,
    )
    assert watched.tell() == 8 + header.header_size
    assert max(size for size in watched.sizes if isinstance(size, int)) <= header.header_size


def test_header_padded_to_640_is_not_mistaken_for_pickle(tmp_path):
    path = write_safetensors(
        tmp_path / "padded.safetensors",
        [("w", "U8", [4])],
        {"ss_network_dim": "4"},
        header_size=640,
    )
    prefix = path.read_bytes()[:2]
    assert prefix == b"\x80\x02"
    header = read_header(str(path))
    assert header.metadata["ss_network_dim"] == "4"
    assert header.header_size == 640
    assert len(header.tensors) == 1


def test_huge_length_does_not_allocate(tmp_path):
    blob = struct.pack("<Q", 2**62) + b"unused!!"
    path = write_raw(tmp_path / "huge.safetensors", blob)
    watched = Watch(blob)
    with pytest.raises(MalformedSafetensors, match="exceeds the limit") as caught:
        read_header_from_stream(watched, len(blob), filename=str(path))
    assert AIRLOCK_URL not in str(caught.value)
    assert watched.sizes == [8]


def test_pickle_protocol_with_absurd_length_is_refused(tmp_path):
    blob = bytearray(16)
    blob[0] = 0x80
    blob[1] = 0x04
    blob[7] = 0x01
    path = write_raw(tmp_path / "renamed.safetensors", bytes(blob))
    watched = Watch(bytes(blob))
    with pytest.raises(RefusedFormat, match="model-airlock") as caught:
        read_header_from_stream(watched, len(blob), filename=str(path))
    assert AIRLOCK_URL in str(caught.value)
    assert watched.sizes == [8]


def test_zip_magic_is_refused(tmp_path):
    path = write_raw(tmp_path / "packed.safetensors", b"PK\x03\x04" + b"\x00" * 24)
    with pytest.raises(RefusedFormat, match=AIRLOCK_URL):
        read_header(str(path))


@pytest.mark.parametrize("suffix", [".pt", ".PT", ".ckpt", ".pth", ".pkl", ".pickle"])
def test_pickle_extension_is_refused_without_parsing(tmp_path, suffix):
    path = write_raw(tmp_path / f"weights{suffix}", b"hello")
    with pytest.raises(RefusedFormat, match=AIRLOCK_URL):
        read_header(str(path))


def test_truncated_header_is_malformed_not_a_pickle_referral(tmp_path):
    path = write_raw(tmp_path / "short.safetensors", struct.pack("<Q", 100) + b"{}")
    with pytest.raises(MalformedSafetensors, match="remaining file size") as caught:
        read_header(str(path))
    assert AIRLOCK_URL not in str(caught.value)


def test_zero_header_length(tmp_path):
    path = write_raw(tmp_path / "zero.safetensors", struct.pack("<Q", 0))
    with pytest.raises(MalformedSafetensors, match="Header length is 0"):
        read_header(str(path))


def test_header_must_be_an_object(tmp_path):
    path = write_raw(tmp_path / "array.safetensors", struct.pack("<Q", 2) + b"[]")
    with pytest.raises(MalformedSafetensors, match="must be an object"):
        read_header(str(path))


def test_header_must_be_utf8(tmp_path):
    path = write_raw(tmp_path / "bad-utf8.safetensors", struct.pack("<Q", 2) + b"\xff\xff")
    with pytest.raises(MalformedSafetensors, match="UTF-8"):
        read_header(str(path))


def test_metadata_values_must_be_strings(tmp_path):
    path = write_header(tmp_path / "num.safetensors", {"__metadata__": {"ss_network_dim": 4}}, b"")
    with pytest.raises(MalformedSafetensors, match="not a string"):
        read_header(str(path))


def test_offsets_outside_the_data_region(tmp_path):
    header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    path = write_header(tmp_path / "oob.safetensors", header, b"xxxx")
    with pytest.raises(MalformedSafetensors, match="outside the data region"):
        read_header(str(path))


def test_offsets_reversed(tmp_path):
    header = {"w": {"dtype": "U8", "shape": [1], "data_offsets": [4, 2]}}
    path = write_header(tmp_path / "rev.safetensors", header, b"xxxx")
    with pytest.raises(MalformedSafetensors, match="data_offsets"):
        read_header(str(path))


def test_byte_length_must_match_shape(tmp_path):
    header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}
    path = write_header(tmp_path / "mismatch.safetensors", header, b"xxxx")
    with pytest.raises(MalformedSafetensors, match="require"):
        read_header(str(path))


def test_unknown_dtype(tmp_path):
    header = {"w": {"dtype": "F128", "shape": [1], "data_offsets": [0, 0]}}
    path = write_header(tmp_path / "dtype.safetensors", header, b"")
    with pytest.raises(MalformedSafetensors, match="unknown dtype"):
        read_header(str(path))


def test_dimension_cap(tmp_path):
    header = {"w": {"dtype": "U8", "shape": [MAX_DIM + 1], "data_offsets": [0, 0]}}
    path = write_header(tmp_path / "dim.safetensors", header, b"")
    with pytest.raises(MalformedSafetensors, match="shape dimension"):
        read_header(str(path))


def test_overlap_is_a_warning(tmp_path):
    header = {
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }
    path = write_header(tmp_path / "overlap.safetensors", header, b"0123456789ab")
    parsed = read_header(str(path))
    assert any("overlap" in warning for warning in parsed.warnings)
    assert parsed.indexed_bytes > parsed.data_size
    assert any("exceed" in warning for warning in parsed.warnings)


def test_absolute_header_cap(tmp_path):
    path = write_safetensors(tmp_path / "ok.safetensors", [("w", "U8", [1])])
    with pytest.raises(MalformedSafetensors, match="cannot exceed"):
        read_header(str(path), max_header_bytes=ABSOLUTE_MAX_HEADER_BYTES + 1)


def test_small_file(tmp_path):
    path = write_raw(tmp_path / "tiny.safetensors", b"short")
    with pytest.raises(MalformedSafetensors, match="too small"):
        read_header(str(path))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_header(str(tmp_path / "missing.safetensors"))


def stated_value(report, key):
    for field in report["stated_in_metadata"]:
        if field["key"] == key:
            return field["value"]
    raise AssertionError(key)
