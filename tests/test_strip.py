"""strip copies tensor bytes and does not overwrite the input."""

from __future__ import annotations

import hashlib
import json

import pytest

from lora_inspector.errors import LoraInspectorError
from lora_inspector.header import read_header
from lora_inspector.strip import strip_file
from synth import lora_pair, write_safetensors


def _region(path):
    header = read_header(str(path))
    blob = path.read_bytes()
    start = 8 + header.header_size
    return header, blob[start:]


def test_strip_replaces_paths_and_keeps_tensor_bytes(tmp_path):
    source = write_safetensors(
        tmp_path / "sample.safetensors",
        [*lora_pair("lora_unet_down_blocks_0", 4, 8, 8), ("marker", "U8", [11], b"TENSORBYTES")],
        {
            "ss_dataset_dirs": json.dumps({"/home/example/dataset": {"n_repeats": 2}}),
            "ss_network_dim": "4",
            "ss_training_comment": "trained on /home/example/dataset",
        },
    )
    before = source.read_bytes()
    destination = tmp_path / "cleaned.safetensors"
    summary = strip_file(str(source), str(destination), max_header_bytes=8_000_000)
    assert summary["verified"] is True
    assert source.read_bytes() == before
    assert "ss_dataset_dirs" in summary["metadata_keys_changed"]
    assert "/home/example" not in json.dumps(summary)
    assert "example" not in json.dumps(summary["metadata_keys_changed"])

    original_header, original_data = _region(source)
    cleaned_header, cleaned_data = _region(destination)
    assert original_data == cleaned_data
    assert b"TENSORBYTES" in original_data
    assert cleaned_header.tensors[0].data_offsets == original_header.tensors[0].data_offsets
    assert cleaned_header.metadata["ss_network_dim"] == "4"
    assert "/home/example" not in json.dumps(cleaned_header.metadata)
    assert "n_repeats" in cleaned_header.metadata["ss_dataset_dirs"]
    assert "[redacted-path]" in cleaned_header.metadata["ss_dataset_dirs"]
    digest = hashlib.sha256(original_data).hexdigest()
    assert summary["tensor_data_sha256"] == digest
    assert not list(tmp_path.glob("*.partial"))

    again = tmp_path / "again.safetensors"
    second = strip_file(str(destination), str(again), max_header_bytes=8_000_000)
    assert second["metadata_keys_changed"] == []
    _header, again_data = _region(again)
    assert again_data == original_data


def test_strip_refuses_to_replace_input_or_existing_output(tmp_path):
    source = write_safetensors(
        tmp_path / "sample.safetensors",
        [("w", "U8", [4], b"keep")],
        {"ss_network_dim": "1"},
    )
    before = source.read_bytes()
    with pytest.raises(LoraInspectorError, match="overwrite the input"):
        strip_file(str(source), str(source), max_header_bytes=8_000_000)
    assert source.read_bytes() == before

    existing = tmp_path / "out.safetensors"
    existing.write_bytes(b"keep-me")
    with pytest.raises(LoraInspectorError, match="already exists"):
        strip_file(str(source), str(existing), max_header_bytes=8_000_000)
    assert existing.read_bytes() == b"keep-me"

    with pytest.raises(LoraInspectorError, match=".safetensors"):
        strip_file(str(source), str(tmp_path / "out.bin"), max_header_bytes=8_000_000)
    assert not (tmp_path / "out.bin").exists()
