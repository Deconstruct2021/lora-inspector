"""Command line behaviour."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from lora_inspector import __version__
from lora_inspector.cli import main
from lora_inspector.header import AIRLOCK_URL, MAX_HEADER_BYTES
from lora_inspector.render import MODULE_DISPLAY_LIMIT, render_json, render_text
from synth import load_report, lora_pair, write_raw, write_safetensors


ROOT = Path(__file__).resolve().parents[1]


def test_text_json_and_markdown(tmp_path, capsys):
    path, _report = load_report(
        tmp_path,
        "sample.safetensors",
        lora_pair(
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k",
            4,
            768,
            8,
        ),
        {
            "modelspec.title": "Synthetic square",
            "ss_tag_frequency": json.dumps({"ds": {"blue_square": 3}}),
            "ss_dataset_dirs": json.dumps({"/home/example/dataset": {"n_repeats": 1}}),
        },
    )
    assert main([str(path)]) == 0
    text = capsys.readouterr().out
    assert "lora-inspector" in text
    assert "tensor weights: not loaded" in text
    assert "stated in metadata:" in text
    assert "inferred network_type: LoRA" in text
    assert "inferred base_family: SD1.x" in text
    assert "likely trigger words (guess):" in text
    assert "label: guess" in text
    assert "blue_square: 3" in text
    assert "/home/example/dataset" in text
    assert "local path" in text

    assert main(["--json", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "lora-inspector"
    assert payload["version"] == __version__
    assert payload["files"][0]["inferred"][0]["label"] == "inferred"
    assert payload["errors"] == []

    assert main(["--markdown", str(path)]) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith("# Synthetic square")
    assert "**inferred:**" in markdown
    assert "Likely trigger words (guess)" in markdown
    assert "not redacted" in markdown

    assert main(["--redact", "--json", str(path)]) == 0
    redacted = capsys.readouterr().out
    assert "/home/example" not in redacted
    assert "[redacted-path]" in redacted

    assert main(["--json", "--markdown", str(path)]) == 2
    captured = capsys.readouterr()
    assert "not both" in captured.err


def test_batch_folder_recursive_and_pickle(tmp_path, capsys):
    folder = tmp_path / "models"
    nested = folder / "nested"
    nested.mkdir(parents=True)
    write_safetensors(folder / "a.safetensors", [("w", "U8", [1])])
    write_safetensors(nested / "b.safetensors", [("w", "U8", [1])])
    (folder / "notes.txt").write_text("ignore", encoding="utf-8")
    write_raw(folder / "bad.pt", b"not a header")

    assert main([str(folder)]) == 1
    text = capsys.readouterr().out
    assert "a.safetensors" in text
    assert "b.safetensors" not in text
    assert "notes.txt" not in text
    assert AIRLOCK_URL in text
    assert "bad.pt" in text

    assert main(["--json", "--recursive", str(folder)]) == 1
    payload = json.loads(capsys.readouterr().out)
    names = {Path(item["file"]).name for item in payload["files"]}
    assert names == {"a.safetensors", "b.safetensors"}
    refused = payload["errors"]
    assert len(refused) == 1
    assert refused[0]["refused_pickle"] is True
    assert AIRLOCK_URL in refused[0]["message"]

    assert main(["-r", "--json", str(nested)]) == 0
    assert Path(json.loads(capsys.readouterr().out)["files"][0]["file"]).name == "b.safetensors"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(empty)]) == 1
    assert "No .safetensors" in capsys.readouterr().out

    missing = tmp_path / "missing.safetensors"
    assert main([str(missing)]) == 1
    assert "File not found" in capsys.readouterr().out


def test_card_and_strip_commands(tmp_path, capsys):
    path = write_safetensors(
        tmp_path / "sample.safetensors",
        [("w", "U8", [4], b"data")],
        {
            "modelspec.title": "Synthetic square",
            "modelspec.license": "MIT",
            "ss_dataset_dirs": "/home/example/dataset",
        },
    )
    card = tmp_path / "card.md"
    assert main(["card", str(path), "-o", str(card), "--redact"]) == 0
    text = card.read_text(encoding="utf-8")
    assert "Synthetic square" in text
    assert "modelspec.license: MIT" in text
    assert "Stated in metadata" in text
    assert "**inferred:**" in text
    assert "/home/example" not in text
    assert "[redacted-path]" in text
    assert "wrote:" in capsys.readouterr().out

    assert main(["card", str(path), "-o", str(card)]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err
    assert "/home/example" not in card.read_text(encoding="utf-8")

    assert main(["strip", str(path)]) == 0
    stripped = tmp_path / "sample.stripped.safetensors"
    assert stripped.is_file()
    summary = capsys.readouterr().out
    assert "verified: yes" in summary
    assert "sha256" in summary
    assert "/home/example" not in summary
    assert path.read_bytes() != stripped.read_bytes()
    from lora_inspector.header import read_header

    assert "/home/example" not in json.dumps(read_header(str(stripped)).metadata)
    assert b"data" in stripped.read_bytes()

    assert main(["strip", str(path), "-o", str(path)]) == 1
    assert "overwrite the input" in capsys.readouterr().err

    other = tmp_path / "cards"
    other.mkdir()
    first = write_safetensors(tmp_path / "one.safetensors", [("w", "U8", [1])])
    second = write_safetensors(tmp_path / "two.safetensors", [("w", "U8", [1])])
    assert main(["card", str(first), str(second), "-o", str(other)]) == 0
    assert (other / "one.md").is_file()
    assert (other / "two.md").is_file()

    same_a = tmp_path / "a"
    same_b = tmp_path / "b"
    same_a.mkdir()
    same_b.mkdir()
    write_safetensors(same_a / "net.safetensors", [("w", "U8", [1])])
    write_safetensors(same_b / "net.safetensors", [("w", "U8", [1])])
    clash = tmp_path / "clash"
    clash.mkdir()
    assert main(["card", str(same_a), str(same_b), "-o", str(clash)]) == 1
    assert "Two cards" in capsys.readouterr().err
    assert list(clash.iterdir()) == []


def test_limits_help_and_module(capsys):
    assert main([]) == 0
    assert "lora-inspector" in capsys.readouterr().out

    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert __version__ in capsys.readouterr().out

    assert main(["--max-header-bytes", "1", "anything.safetensors"]) == 2
    assert "max-header-bytes" in capsys.readouterr().err
    assert main(["--max-header-bytes", str(MAX_HEADER_BYTES + 10**12), "x.safetensors"]) == 2

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "lora_inspector", "--version"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout

    script_dirs = [Path(sysconfig.get_path("scripts"))]
    user_scheme = "nt_user" if os.name == "nt" else "posix_user"
    try:
        script_dirs.append(Path(sysconfig.get_path("scripts", user_scheme)))
    except (KeyError, ValueError):
        pass
    candidates = []
    for directory in script_dirs:
        candidates.append(directory / "lora-inspector")
        candidates.append(directory / "lora-inspector.exe")
    exe = next((item for item in candidates if item.exists()), None)
    if exe is None:
        pytest.skip("console script is not installed in this environment")
    result = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    assert result.returncode == 0
    assert __version__ in result.stdout


def test_module_list_is_capped_in_text_not_json():
    modules = [
        {
            "name": f"mod-{index:02d}",
            "block": "UNet",
            "kind": "LoRA",
            "rank": 1,
            "detail": "synthetic",
        }
        for index in range(MODULE_DISPLAY_LIMIT + 5)
    ]
    result = {
        "tool": "lora-inspector",
        "version": __version__,
        "redacted": False,
        "files": [
            {
                "file": "many.safetensors",
                "file_size_bytes": 1,
                "header_size_bytes": 1,
                "tensor_data_bytes": 0,
                "indexed_tensor_bytes": 0,
                "tensor_count": len(modules),
                "dtypes": [],
                "stated_in_metadata": [],
                "inferred": [],
                "modules": modules,
                "likely_trigger_words": None,
                "privacy": {"redacted": False, "findings": []},
                "warnings": [],
            }
        ],
        "errors": [],
    }
    text = render_text(result)
    assert "mod-00" in text
    assert f"mod-{MODULE_DISPLAY_LIMIT:02d}" not in text
    assert "omitted from text output" in text
    payload = json.loads(render_json(result))
    assert len(payload["files"][0]["modules"]) == MODULE_DISPLAY_LIMIT + 5
