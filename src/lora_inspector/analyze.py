"""Build a report from a safetensors header.

The report keeps three kinds of claim apart:

- stated in metadata: strings found in ``__metadata__``
- inferred: guesses from tensor names and shapes, each with evidence
- guess: high-count caption tags from ``ss_tag_frequency``
"""

from __future__ import annotations

from pathlib import Path

from lora_inspector import __version__
from lora_inspector.errors import LoraInspectorError, MalformedSafetensors, RefusedFormat
from lora_inspector.header import extension_of, read_header
from lora_inspector.infer import infer_tensors
from lora_inspector.privacy import redact_paths, scan_metadata
from lora_inspector.stated import stated_fields, tag_guesses, trigger_phrase_stated

SCAN_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".pkl", ".pickle"}


def analyze_paths(
    paths: list[str],
    *,
    recursive: bool = False,
    redact: bool = False,
    max_header_bytes: int,
) -> dict[str, object]:
    files, errors = collect_files(paths, recursive=recursive)
    reports: list[dict[str, object]] = []
    for file in files:
        try:
            reports.append(
                analyze_file(file, redact=redact, max_header_bytes=max_header_bytes)
            )
        except RefusedFormat as exc:
            errors.append({"file": file, "message": str(exc), "refused_pickle": True})
        except (MalformedSafetensors, LoraInspectorError, OSError) as exc:
            errors.append(
                {
                    "file": file,
                    "message": _os_message(exc),
                    "refused_pickle": False,
                }
            )
    return {
        "tool": "lora-inspector",
        "version": __version__,
        "redacted": redact,
        "files": reports,
        "errors": errors,
    }


def analyze_file(path: str, *, redact: bool, max_header_bytes: int) -> dict[str, object]:
    header = read_header(path, max_header_bytes=max_header_bytes)
    scan = scan_metadata(header.metadata)
    shown = scan.metadata if redact else dict(header.metadata)
    fields = stated_fields(shown)
    guess, tag_warnings = tag_guesses(shown)
    if guess is not None and trigger_phrase_stated(shown):
        guess = dict(guess)
        guess["note"] = (
            str(guess["note"])
            + " A stated trigger phrase is listed under stated in metadata and is not this list."
        )
    read = infer_tensors(header.tensors)
    warnings = [*header.warnings, *scan.warnings, *tag_warnings]
    dtypes = sorted({tensor.dtype for tensor in header.tensors})
    return {
        "file": path,
        "file_size_bytes": header.file_size,
        "header_size_bytes": header.header_size,
        "tensor_data_bytes": header.data_size,
        "indexed_tensor_bytes": header.indexed_bytes,
        "tensor_bytes_loaded": False,
        "tensor_count": len(header.tensors),
        "dtypes": dtypes,
        "stated_in_metadata": fields,
        "inferred": [item.as_dict() for item in read.inferences],
        "modules": [module.as_dict() for module in read.modules],
        "likely_trigger_words": guess,
        "privacy": {
            "redacted": redact,
            "findings": [_public_finding(finding.key, finding.kind, finding.count, redact) for finding in scan.findings],
        },
        "warnings": warnings,
    }


def collect_files(paths: list[str], *, recursive: bool) -> tuple[list[str], list[dict[str, object]]]:
    files: list[str] = []
    errors: list[dict[str, object]] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            errors.append(
                {
                    "file": raw,
                    "message": f"File not found: {raw}",
                    "refused_pickle": False,
                }
            )
            continue
        if path.is_dir():
            found = _scan_dir(path, recursive=recursive)
            if not found:
                errors.append(
                    {
                        "file": raw,
                        "message": (
                            f"No .safetensors or pickle checkpoints in {raw}. "
                            "Pass --recursive to include subfolders."
                            if not recursive
                            else f"No .safetensors or pickle checkpoints in {raw}."
                        ),
                        "refused_pickle": False,
                    }
                )
            else:
                files.extend(found)
            continue
        files.append(str(path))
    return files, errors


def _scan_dir(folder: Path, *, recursive: bool) -> list[str]:
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    found = [
        item
        for item in candidates
        if item.is_file() and extension_of(item.name) in SCAN_SUFFIXES
    ]
    found.sort(key=lambda item: str(item).lower())
    return [str(item) for item in found]


def _public_finding(key: str, kind: str, count: int, redact: bool) -> dict[str, object]:
    shown = key
    if redact:
        shown, _paths = redact_paths(key)
    return {"key": shown, "kind": kind, "count": count}


def _os_message(exc: BaseException) -> str:
    if isinstance(exc, OSError) and not isinstance(exc, MalformedSafetensors):
        return f"{exc.__class__.__name__}: {exc}"
    return str(exc)
