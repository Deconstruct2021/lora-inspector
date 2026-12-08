# Contributing

This is a small header reader. Changes should keep it that way.

## Setup

Python 3.10 or newer.

```
python -m pip install -e ".[dev]"
python -m pytest
```

Tests build tiny synthetic safetensors files in a temporary directory. Do not commit real weights, real dataset exports, or captured headers from real training runs.

## What to keep true

- Runtime dependencies stay empty. The `[dev]` extra is for pytest. Do not import a network library, `pickle`, or a tensor framework.
- `inspect` must not read past the header. `strip` may read the tensor region only to copy it and check the copy.
- Do not overwrite the input file.
- Do not invent metadata. If a key is missing, leave it out.
- Keep stated metadata, inferences, and tag guesses in separate fields. Inferences come from tensor names and shapes, and they include the evidence used.
- Fixtures, docs, and commit messages stay synthetic. Do not add personal paths, usernames, machine names, or private details. When a test needs a path, use a placeholder such as `/home/example/dataset`.
- New heuristics should fail closed. Use `unknown` when the evidence is weak, and describe that evidence in the report.

## Tests

GitHub Actions runs `python -m pytest` on Ubuntu, Windows, and macOS, on Python 3.10 and 3.12.

## Licence

Contributions are under the MIT licence. Copyright (c) 2026 Deconstruct.
