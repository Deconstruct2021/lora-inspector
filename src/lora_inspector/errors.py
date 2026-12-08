"""Errors raised while reading a file."""

from __future__ import annotations


class LoraInspectorError(Exception):
    """Base error for expected failures."""


class RefusedFormat(LoraInspectorError):
    """The file is a pickle checkpoint or another format this tool will not read."""


class MalformedSafetensors(LoraInspectorError):
    """The bytes are not a safetensors header this tool can trust."""
