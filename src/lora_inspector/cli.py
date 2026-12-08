"""Command line interface for lora-inspector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lora_inspector import __version__
from lora_inspector.analyze import analyze_paths
from lora_inspector.errors import LoraInspectorError, MalformedSafetensors, RefusedFormat
from lora_inspector.header import ABSOLUTE_MAX_HEADER_BYTES, MAX_HEADER_BYTES
from lora_inspector.render import render_json, render_markdown, render_strip, render_text
from lora_inspector.strip import strip_file

_COMMANDS = {"inspect", "card", "strip"}


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(_normalize(argv))
    if args.command == "card":
        return _cmd_card(args)
    if args.command == "strip":
        return _cmd_strip(args)
    return _cmd_inspect(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-inspector",
        usage=(
            "%(prog)s [--json | --markdown] [--redact] [-r] PATH [PATH ...]\n"
            "       %(prog)s card [--redact] [-o OUTPUT] PATH [PATH ...]\n"
            "       %(prog)s strip [-o OUTPUT] PATH"
        ),
        description=(
            "Inspect a LoRA or checkpoint .safetensors file from its header. "
            "Tensor weights are not loaded."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  lora-inspector model.safetensors\n"
            "  lora-inspector --json --redact folder/\n"
            "  lora-inspector card model.safetensors -o model.md\n"
            "  lora-inspector strip model.safetensors\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"lora-inspector {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Report what a file or folder is")
    _add_inputs(inspect)
    _add_max(inspect)
    inspect.add_argument("--json", action="store_true", help="Print JSON")
    inspect.add_argument("--markdown", action="store_true", help="Print Markdown")
    inspect.add_argument(
        "--redact",
        action="store_true",
        help="Replace local paths in the report with [redacted-path]",
    )
    inspect.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Include subfolders when a path is a directory",
    )

    card = sub.add_parser("card", help="Write a Markdown model card")
    _add_inputs(card)
    _add_max(card)
    card.add_argument("--output", "-o", help="File or existing directory to write")
    card.add_argument(
        "--redact",
        action="store_true",
        help="Replace local paths in the card with [redacted-path]",
    )
    card.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Include subfolders when a path is a directory",
    )

    strip = sub.add_parser(
        "strip",
        help="Write a copy with local paths removed from metadata",
    )
    strip.add_argument("path", help="Input .safetensors file")
    strip.add_argument(
        "--output",
        "-o",
        help="Output .safetensors path (default: <name>.stripped.safetensors)",
    )
    strip.add_argument("--json", action="store_true", help="Print the summary as JSON")
    _add_max(strip)
    return parser


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", nargs="+", help="File or folder")


def _add_max(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-header-bytes",
        type=int,
        default=MAX_HEADER_BYTES,
        help=f"Refuse headers larger than this many bytes (default {MAX_HEADER_BYTES})",
    )


def _cmd_inspect(args: argparse.Namespace) -> int:
    problem = _check_max(args.max_header_bytes)
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    if args.json and args.markdown:
        print("Use either --json or --markdown, not both.", file=sys.stderr)
        return 2
    result = analyze_paths(
        args.paths,
        recursive=args.recursive,
        redact=args.redact,
        max_header_bytes=args.max_header_bytes,
    )
    if args.json:
        sys.stdout.write(render_json(result))
    elif args.markdown:
        sys.stdout.write(render_markdown(result))
    else:
        sys.stdout.write(render_text(result))
    return 1 if result["errors"] else 0


def _cmd_card(args: argparse.Namespace) -> int:
    problem = _check_max(args.max_header_bytes)
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    result = analyze_paths(
        args.paths,
        recursive=args.recursive,
        redact=args.redact,
        max_header_bytes=args.max_header_bytes,
    )
    if args.output is None:
        sys.stdout.write(render_markdown(result))
        return 1 if result["errors"] else 0
    files = [str(report["file"]) for report in result["files"]]
    try:
        plans = _plan_cards(files, args.output)
    except LoraInspectorError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not files:
        for error in result["errors"]:
            print(f"{error['file']}: {error['message']}", file=sys.stderr)
        return 1
    for report in result["files"]:
        destination = plans[str(report["file"])]
        text = render_markdown(
            {
                "tool": result["tool"],
                "version": result["version"],
                "redacted": result["redacted"],
                "files": [report],
                "errors": [],
            }
        )
        destination.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote: {destination}")
    for error in result["errors"]:
        print(f"{error['file']}: {error['message']}", file=sys.stderr)
    return 1 if result["errors"] else 0


def _cmd_strip(args: argparse.Namespace) -> int:
    problem = _check_max(args.max_header_bytes)
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    target = args.output
    if target is None:
        source = Path(args.path)
        target = str(source.with_name(source.stem + ".stripped.safetensors"))
    try:
        summary = strip_file(args.path, target, max_header_bytes=args.max_header_bytes)
    except RefusedFormat as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (LoraInspectorError, MalformedSafetensors, OSError) as exc:
        print(_failure_message(exc), file=sys.stderr)
        return 1
    if args.json:
        sys.stdout.write(render_json(summary))
    else:
        sys.stdout.write(render_strip(summary))
    return 0


def _plan_cards(files: list[str], output: str) -> dict[str, Path]:
    path = Path(output)
    multiple = len(files) != 1
    if multiple and not path.is_dir():
        raise LoraInspectorError(
            "When writing more than one card, --output must be an existing directory."
        )
    plans: dict[str, Path] = {}
    seen: set[Path] = set()
    for file in files:
        destination = path / f"{Path(file).stem}.md" if path.is_dir() else path
        resolved = destination.resolve()
        if resolved in seen:
            raise LoraInspectorError(f"Two cards would be written to {destination}.")
        seen.add(resolved)
        if destination.exists():
            raise LoraInspectorError(f"Output already exists: {destination}")
        if not destination.parent.is_dir():
            raise LoraInspectorError(f"Output directory does not exist: {destination.parent}")
        if _same_path(Path(file), destination):
            raise LoraInspectorError("Refusing to overwrite the input file.")
        plans[file] = destination
    return plans


def _check_max(value: int) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return "max-header-bytes must be an integer."
    if value < 2 or value > ABSOLUTE_MAX_HEADER_BYTES:
        return (
            "max-header-bytes must be between 2 and "
            f"{ABSOLUTE_MAX_HEADER_BYTES}."
        )
    return None


def _normalize(argv: list[str]) -> list[str]:
    if argv and argv[0] not in _COMMANDS and argv[0] not in {"-h", "--help", "--version"}:
        return ["inspect", *argv]
    return argv


def _same_path(left: Path, right: Path) -> bool:
    try:
        if left.exists() and right.exists():
            return left.samefile(right)
    except OSError:
        pass
    return left.resolve() == right.resolve()


def _failure_message(exc: BaseException) -> str:
    if isinstance(exc, OSError) and not isinstance(exc, LoraInspectorError):
        return f"{exc.__class__.__name__}: {exc}"
    return str(exc)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass
