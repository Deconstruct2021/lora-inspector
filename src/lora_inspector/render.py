"""Render a report as text, Markdown, or JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lora_inspector import __version__

MODULE_DISPLAY_LIMIT = 40


def render_json(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False) + "\n"


def render_text(result: dict[str, Any]) -> str:
    lines = [
        f"lora-inspector {result.get('version', __version__)}",
        "tensor weights: not loaded",
        f"redacted: {'yes' if result.get('redacted') else 'no'}",
        "",
    ]
    for report in result.get("files", []):
        lines.extend(_text_file(report))
        lines.append("")
    for error in result.get("errors", []):
        lines.append(f"file: {error['file']}")
        label = "refused" if error.get("refused_pickle") else "error"
        lines.append(f"{label}: {error['message']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown(result: dict[str, Any]) -> str:
    chunks = []
    files = result.get("files", [])
    if not files and not result.get("errors"):
        chunks.append(f"# lora-inspector {result.get('version', __version__)}\n\nNo files.\n")
    for report in files:
        chunks.append(_markdown_file(report, redacted=bool(result.get("redacted"))))
    if result.get("errors"):
        lines = ["# Errors", ""]
        for error in result["errors"]:
            lines.append(f"- `{_inline(str(error['file']))}`: {error['message']}")
        chunks.append("\n".join(lines) + "\n")
    return "\n\n---\n\n".join(chunks).rstrip() + "\n"


def render_strip(summary: dict[str, Any]) -> str:
    lines = [
        "lora-inspector strip",
        f"output: {summary['output']}",
        f"tensor data bytes: {summary['tensor_data_bytes']}",
        f"tensor data sha256: {summary['tensor_data_sha256']}",
        f"verified: {'yes' if summary['verified'] else 'no'}",
        "metadata keys changed: "
        + (", ".join(summary["metadata_keys_changed"]) if summary["metadata_keys_changed"] else "none"),
    ]
    findings = summary.get("privacy", {}).get("findings", [])
    if findings:
        lines.append("privacy:")
        for finding in findings:
            lines.append(
                f"  {finding['key']}: {_kind_label(finding['kind'])} ({finding['count']})"
            )
    else:
        lines.append("privacy: none found")
    if summary.get("warnings"):
        lines.append("warnings:")
        for warning in summary["warnings"]:
            lines.append(f"  {warning}")
    lines.append("The input file was not modified.")
    return "\n".join(lines) + "\n"


def _text_file(report: dict[str, Any]) -> list[str]:
    lines = [
        f"file: {report['file']}",
        f"file size: {report['file_size_bytes']} bytes",
        f"header: {report['header_size_bytes']} bytes",
        f"tensor data: {report['tensor_data_bytes']} bytes (not loaded)",
        f"bytes indexed by tensors: {report['indexed_tensor_bytes']}",
        f"tensors: {report['tensor_count']}",
        "dtypes: " + (", ".join(report["dtypes"]) if report["dtypes"] else "none"),
        "stated in metadata:",
    ]
    stated = report["stated_in_metadata"]
    if not stated:
        lines.append("  none")
    for field in stated:
        lines.append(f"  {_format_stated(field)}")
    lines.append("inferences:")
    if not report["inferred"]:
        lines.append("  none")
    for item in report["inferred"]:
        lines.append(f"  inferred {item['field']}: {item['value']}")
        for evidence in item["evidence"]:
            lines.append(f"    evidence: {evidence}")
    modules = report["modules"]
    if modules:
        lines.append("modules:")
        shown = modules[:MODULE_DISPLAY_LIMIT]
        for module in shown:
            rank = module["rank"] if module["rank"] is not None else "not inferred"
            lines.append(
                f"  {module['name']}: rank {rank}, {module['block']}, {module['kind']}"
            )
        extra = len(modules) - len(shown)
        if extra:
            lines.append(
                f"  {extra} more modules omitted from text output; --json lists every module."
            )
    guess = report.get("likely_trigger_words")
    if guess is not None:
        lines.append("likely trigger words (guess):")
        lines.append(f"  label: {guess['label']}")
        lines.append(f"  source: {guess['source']}")
        if guess["tags"]:
            for tag in guess["tags"]:
                lines.append(f"  {tag['tag']}: {tag['count']}")
        else:
            lines.append("  none")
        lines.append(
            f"  unique tags: {guess['unique_tags']}, shown: {guess['shown']}, datasets: {guess['datasets']}"
        )
        lines.append(f"  note: {guess['note']}")
    lines.extend(_privacy_lines(report))
    lines.append("warnings:")
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"  {warning}")
    else:
        lines.append("  none")
    return lines


def _markdown_file(report: dict[str, Any], *, redacted: bool) -> str:
    title = _title(report)
    lines = [
        f"# {title}",
        "",
        f"Generated by lora-inspector {__version__} from the safetensors header only. "
        "Tensor weights were not loaded. "
        '"Stated in metadata" was written in the file. '
        '"Inferred" is a guess from tensor names and shapes, and the evidence is the reason for that guess. '
        "Missing information is omitted.",
        "",
        "## File",
        "",
        f"- Path: `{_inline(str(report['file']))}`",
        f"- Size: {report['file_size_bytes']} bytes",
        f"- Header: {report['header_size_bytes']} bytes",
        f"- Tensor data: {report['tensor_data_bytes']} bytes (not loaded)",
        f"- Bytes indexed by tensors: {report['indexed_tensor_bytes']}",
        f"- Tensors: {report['tensor_count']}",
        "- Dtypes: " + (", ".join(report["dtypes"]) if report["dtypes"] else "none"),
        "",
        "## Stated in metadata",
        "",
    ]
    if not report["stated_in_metadata"]:
        lines.append("None recorded.")
    for field in report["stated_in_metadata"]:
        lines.append(f"- {_format_stated(field)}")
    lines.extend(["", "## Inferred", ""])
    if not report["inferred"]:
        lines.append("None.")
    for item in report["inferred"]:
        lines.append(f"### {item['field']}")
        lines.append("")
        lines.append(f"**inferred:** {item['value']}")
        lines.append("")
        lines.append("Evidence:")
        lines.append("")
        for evidence in item["evidence"]:
            lines.append(f"- {evidence}")
        lines.append("")
    modules = report["modules"]
    if modules:
        lines.append("## Modules")
        lines.append("")
        for module in modules[:MODULE_DISPLAY_LIMIT]:
            rank = module["rank"] if module["rank"] is not None else "not inferred"
            lines.append(
                f"- `{_inline(str(module['name']))}`: rank {rank}, {module['block']}, {module['kind']}. {module['detail']}"
            )
        extra = len(modules) - MODULE_DISPLAY_LIMIT
        if extra > 0:
            lines.append("")
            lines.append(
                f"{extra} more modules are omitted here. `--json` lists every module."
            )
        lines.append("")
    guess = report.get("likely_trigger_words")
    if guess is not None:
        lines.extend(
            [
                "## Likely trigger words (guess)",
                "",
                guess["note"],
                "",
                f"Source: `{guess['source']}`. Unique tags: {guess['unique_tags']}. "
                f"Shown: {guess['shown']}. Datasets: {guess['datasets']}.",
                "",
            ]
        )
        if guess["tags"]:
            lines.extend(["| tag | count |", "| --- | ---: |"])
            for tag in guess["tags"]:
                lines.append(f"| {_cell(str(tag['tag']))} | {tag['count']} |")
            lines.append("")
        else:
            lines.append("No tags.")
            lines.append("")
    lines.extend(_markdown_privacy(report, redacted=redacted))
    lines.extend(["## Warnings", ""])
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _markdown_privacy(report: dict[str, Any], *, redacted: bool) -> list[str]:
    findings = report["privacy"]["findings"]
    lines = ["## Privacy", ""]
    if findings and redacted:
        lines.append(
            "Metadata values in this card were redacted. Path text was replaced with `[redacted-path]`."
        )
    elif findings:
        lines.append(
            "Local paths or home-directory usernames are present in the metadata. "
            "This card was not redacted. Do not share it if those paths identify someone. "
            "Run again with `--redact`, or use `lora-inspector strip`, before publishing a copy."
        )
    else:
        lines.append("No local paths or home-directory usernames were found in the metadata.")
    lines.append("")
    if findings:
        for finding in findings:
            lines.append(
                f"- `{_inline(str(finding['key']))}`: {_kind_label(finding['kind'])} ({finding['count']})"
            )
        lines.append("")
    return lines


def _privacy_lines(report: dict[str, Any]) -> list[str]:
    findings = report["privacy"]["findings"]
    lines = ["privacy:"]
    lines.append(f"  redacted: {'yes' if report['privacy']['redacted'] else 'no'}")
    if not findings:
        lines.append("  none found")
        return lines
    if report["privacy"]["redacted"]:
        lines.append("  metadata values in this report were redacted")
    else:
        lines.append(
            "  local paths are shown in the stated metadata above; this report was not redacted"
        )
    for finding in findings:
        lines.append(
            f"  {finding['key']}: {_kind_label(finding['kind'])} ({finding['count']})"
        )
    return lines


def _format_stated(field: dict[str, Any]) -> str:
    key = field["key"]
    if "value" in field:
        return f"{key}: {_one_line(str(field['value']))}"
    return f"{key}: present ({field['characters']} characters). {field.get('note', '')}".rstrip()


def _title(report: dict[str, Any]) -> str:
    for field in report["stated_in_metadata"]:
        if field["key"] == "modelspec.title" and "value" in field:
            return _one_line(str(field["value"]))
    return Path(str(report["file"])).stem


def _kind_label(kind: str) -> str:
    if kind == "local_path":
        return "local path"
    if kind == "username":
        return "username in a local path"
    return kind


def _one_line(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ")


def _inline(value: str) -> str:
    return _one_line(value).replace("`", "'")


def _cell(value: str) -> str:
    return _one_line(value).replace("|", "\\|")
