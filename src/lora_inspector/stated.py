"""Read trainer metadata that is actually present.

Nothing in this module invents a value for a missing key. Tag frequency is
summarized into a ranked list and labelled as a guess: the most common
caption tags are often the concept, and they are often generic words. They
are not a trigger phrase unless a metadata key says so.
"""

from __future__ import annotations

import json
from typing import Any

# Shown first, in this order, when the key exists. Every other key is still
# reported afterwards, in the order it appears in the file.
HIGHLIGHTED_KEYS: tuple[str, ...] = (
    "ss_base_model_version",
    "ss_sd_model_name",
    "ss_sd_model_hash",
    "ss_new_sd_model_hash",
    "ss_vae_name",
    "ss_network_module",
    "ss_network_dim",
    "ss_network_alpha",
    "ss_network_args",
    "ss_resolution",
    "ss_epoch",
    "ss_num_epochs",
    "ss_steps",
    "ss_max_train_steps",
    "ss_num_train_images",
    "ss_num_reg_images",
    "ss_clip_skip",
    "ss_dataset_dirs",
    "ss_tag_frequency",
    "ss_training_comment",
    "ss_session_id",
    "ss_optimizer",
    "ss_learning_rate",
    "ss_text_encoder_lr",
    "ss_unet_lr",
    "ss_lr_scheduler",
    "ss_seed",
    "ss_mixed_precision",
    "modelspec.sai_model_spec",
    "modelspec.architecture",
    "modelspec.implementation",
    "modelspec.title",
    "modelspec.description",
    "modelspec.author",
    "modelspec.date",
    "modelspec.license",
    "modelspec.licence",
    "modelspec.tags",
    "modelspec.prediction_type",
    "modelspec.resolution",
    "modelspec.trigger_phrase",
    "modelspec.triggers",
    "modelspec.thumbnail",
)

STATED_LABEL = "stated in metadata"
GUESS_LABEL = "guess"
TAG_FREQUENCY_KEY = "ss_tag_frequency"
TRIGGER_KEYS = ("modelspec.trigger_phrase", "modelspec.triggers")

# Long values are counted and not copied into the report. The header reader
# already refused anything past its own size limit.
VALUE_CHAR_LIMIT = 2_000
TAG_FREQUENCY_CHAR_LIMIT = 32_000_000
TOP_TAGS = 20

TAG_NOTE = (
    "Highest-count caption tags across the datasets in ss_tag_frequency. "
    "This is a guess, not a confirmed trigger phrase."
)


def ordered_keys(metadata: dict[str, str]) -> list[str]:
    highlighted = [key for key in HIGHLIGHTED_KEYS if key in metadata]
    rest = [key for key in metadata if key not in HIGHLIGHTED_KEYS]
    return highlighted + rest


def stated_fields(metadata: dict[str, str]) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for key in ordered_keys(metadata):
        value = metadata[key]
        if len(value) > VALUE_CHAR_LIMIT:
            note = "Value omitted because it is long."
            if key == TAG_FREQUENCY_KEY:
                note = (
                    "Present. Counts are summarized under likely_trigger_words. "
                    "The raw JSON is not copied into the report."
                )
            elif key == "modelspec.thumbnail":
                note = "Thumbnail value omitted. Only its length is reported."
            fields.append(
                {
                    "key": key,
                    "label": STATED_LABEL,
                    "present": True,
                    "characters": len(value),
                    "note": note,
                }
            )
            continue
        fields.append({"key": key, "label": STATED_LABEL, "value": value})
    return fields


def trigger_phrase_stated(metadata: dict[str, str]) -> bool:
    return any(key in metadata for key in TRIGGER_KEYS)


def tag_guesses(metadata: dict[str, str]) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ``(guess, warnings)``.

    ``guess`` is ``None`` when ``ss_tag_frequency`` is absent or cannot be
    parsed. An empty map still returns a guess with zero tags, because the
    key was present and readable.
    """

    if TAG_FREQUENCY_KEY not in metadata:
        return None, []
    raw = metadata[TAG_FREQUENCY_KEY]
    if len(raw) > TAG_FREQUENCY_CHAR_LIMIT:
        return None, [
            "ss_tag_frequency is present but too large to summarize, so no trigger guess was made."
        ]
    try:
        parsed = json.loads(raw)
    except RecursionError:
        return None, ["ss_tag_frequency JSON is nested too deeply, so no trigger guess was made."]
    except json.JSONDecodeError:
        return None, ["ss_tag_frequency is not valid JSON, so no trigger guess was made."]
    # Some files store a JSON string that itself contains the JSON object.
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except (json.JSONDecodeError, RecursionError):
            return None, [
                "ss_tag_frequency is not a JSON object, so no trigger guess was made."
            ]
    if not isinstance(parsed, dict):
        return None, [
            "ss_tag_frequency is not a JSON object, so no trigger guess was made."
        ]

    warnings: list[str] = []
    totals: dict[str, int] = {}
    datasets = 0
    skipped_dataset = False
    skipped_count = False
    for dataset, tags in parsed.items():
        if not isinstance(dataset, str) or not isinstance(tags, dict):
            skipped_dataset = True
            continue
        datasets += 1
        for tag, count in tags.items():
            if not isinstance(tag, str):
                skipped_count = True
                continue
            parsed_count = _as_count(count)
            if parsed_count is None:
                skipped_count = True
                continue
            totals[tag] = totals.get(tag, 0) + parsed_count
    if skipped_dataset:
        warnings.append(
            "ss_tag_frequency has entries that are not dataset-to-tag maps; those entries were skipped."
        )
    if skipped_count:
        warnings.append(
            "ss_tag_frequency has tag counts that are not non-negative numbers; those tags were skipped."
        )

    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    shown = ranked[:TOP_TAGS]
    guess: dict[str, Any] = {
        "label": GUESS_LABEL,
        "source": TAG_FREQUENCY_KEY,
        "note": TAG_NOTE,
        "unique_tags": len(totals),
        "shown": len(shown),
        "datasets": datasets,
        "tags": [{"tag": tag, "count": count} for tag, count in shown],
    }
    return guess, warnings


def _as_count(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        if value < 0:
            return None
        return value
    if isinstance(value, float) and value.is_integer() and 0 <= value < 2**63:
        return int(value)
    return None
