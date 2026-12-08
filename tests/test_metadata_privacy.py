"""Tag guesses and local-path redaction."""

from __future__ import annotations

import json

from lora_inspector.privacy import REDACTED_PATH, redact_paths, scan_metadata
from lora_inspector.stated import VALUE_CHAR_LIMIT
from synth import load_report, stated_map


def test_tag_frequency_is_a_guess_and_sums_datasets(tmp_path):
    frequency = {
        "10_images": {"blue_square": 5, "hat": 2},
        "1_other": {"blue_square": 3, "zebra": 2, "skip_me": True},
    }
    _path, report = load_report(
        tmp_path,
        "tags.safetensors",
        [],
        {
            "ss_tag_frequency": json.dumps(frequency),
            "modelspec.trigger_phrase": "blue square",
        },
    )
    guess = report["likely_trigger_words"]
    assert guess["label"] == "guess"
    assert guess["source"] == "ss_tag_frequency"
    assert [(item["tag"], item["count"]) for item in guess["tags"]] == [
        ("blue_square", 8),
        ("hat", 2),
        ("zebra", 2),
    ]
    assert guess["unique_tags"] == 3
    assert "not a confirmed trigger phrase" in guess["note"]
    assert "stated trigger phrase" in guess["note"]
    assert any("not non-negative" in warning for warning in report["warnings"])
    assert stated_map(report)["modelspec.trigger_phrase"]["value"] == "blue square"
    assert "/home/" not in json.dumps(guess)


def test_tag_frequency_top_20_and_double_encoded_and_invalid(tmp_path):
    tags = {f"tag{index:02d}": index + 1 for index in range(25)}
    _path, report = load_report(
        tmp_path,
        "many.safetensors",
        [],
        {"ss_tag_frequency": json.dumps({"ds": tags})},
    )
    guess = report["likely_trigger_words"]
    assert guess["unique_tags"] == 25
    assert guess["shown"] == 20
    assert guess["tags"][0] == {"tag": "tag24", "count": 25}
    assert "tag00" not in {item["tag"] for item in guess["tags"]}

    encoded = json.dumps(json.dumps({"ds": {"blue_square": 4}}))
    _path, report = load_report(
        tmp_path,
        "double.safetensors",
        [],
        {"ss_tag_frequency": encoded},
    )
    assert report["likely_trigger_words"]["tags"] == [{"tag": "blue_square", "count": 4}]

    _path, report = load_report(
        tmp_path,
        "bad.safetensors",
        [],
        {"ss_tag_frequency": "not-json"},
    )
    assert report["likely_trigger_words"] is None
    assert any("not valid JSON" in warning for warning in report["warnings"])
    assert stated_map(report)["ss_tag_frequency"]["value"] == "not-json"

    _path, report = load_report(
        tmp_path,
        "empty.safetensors",
        [],
        {"ss_tag_frequency": "{}"},
    )
    assert report["likely_trigger_words"]["tags"] == []
    assert report["likely_trigger_words"]["unique_tags"] == 0


def test_long_metadata_is_counted_not_copied(tmp_path):
    _path, report = load_report(
        tmp_path,
        "long.safetensors",
        [],
        {
            "ss_training_comment": "x" * (VALUE_CHAR_LIMIT + 1),
            "modelspec.thumbnail": "y" * (VALUE_CHAR_LIMIT + 5),
            "modelspec.title": "Short title",
        },
    )
    stated = stated_map(report)
    assert "value" not in stated["ss_training_comment"]
    assert stated["ss_training_comment"]["characters"] == VALUE_CHAR_LIMIT + 1
    assert "value" not in stated["modelspec.thumbnail"]
    assert stated["modelspec.title"]["value"] == "Short title"
    blob = json.dumps(report)
    assert "xxxx" not in blob
    assert "yyyy" not in blob


def test_paths_and_usernames_are_flagged_and_redacted(tmp_path):
    dataset = json.dumps({"/home/example/dataset": {"n_repeats": 2, "img_count": 3}})
    windows = "C:\\Users\\example\\dataset"
    slashy = "C:/Users/example/dataset"
    metadata = {
        "ss_dataset_dirs": dataset,
        "ss_training_comment": f"see {windows} and {slashy} and ~/dataset/images",
        "modelspec.implementation": "https://example.com/models/card",
        "ss_tag_frequency": json.dumps({"/home/example/dataset": {"blue_square": 3}}),
    }
    _path, shown = load_report(tmp_path, "paths.safetensors", [], metadata)
    assert "/home/example/dataset" in stated_map(shown)["ss_dataset_dirs"]["value"]
    kinds = {(item["key"], item["kind"]) for item in shown["privacy"]["findings"]}
    assert ("ss_dataset_dirs", "local_path") in kinds
    assert ("ss_dataset_dirs", "username") in kinds
    assert ("ss_training_comment", "local_path") in kinds
    assert ("modelspec.implementation", "local_path") not in kinds
    tags = [item["tag"] for item in shown["likely_trigger_words"]["tags"]]
    assert tags == ["blue_square"]
    assert "/home/example/dataset" not in tags

    _path, hidden = load_report(tmp_path, "paths-redacted.safetensors", [], metadata, redact=True)
    blob = json.dumps(hidden)
    assert "/home/example" not in blob
    assert "C:\\Users\\example" not in blob
    assert "C:/Users/example" not in blob
    assert "~/dataset/images" not in blob
    assert REDACTED_PATH in blob
    assert "https://example.com/models/card" in blob
    assert hidden["privacy"]["redacted"] is True
    assert hidden["likely_trigger_words"]["tags"] == [{"tag": "blue_square", "count": 3}]


def test_scan_counts_separate_paths_once_per_username_segment():
    text = r"\\server\share\models and /opt/data/sets"
    cleaned, count = redact_paths(text)
    assert count == 2
    assert "server" not in cleaned
    scan = scan_metadata({"note": "/home/example/a /home/example/b"})
    username = [item for item in scan.findings if item.kind == "username"]
    assert username[0].count == 2
    assert scan.metadata["note"].count(REDACTED_PATH) == 2
    assert "example" not in scan.metadata["note"]


def test_unicode_metadata_round_trips(tmp_path):
    _path, report = load_report(
        tmp_path,
        "unicode.safetensors",
        [],
        {"ss_training_comment": "café tile"},
    )
    assert stated_map(report)["ss_training_comment"]["value"] == "café tile"
