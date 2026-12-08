# lora-inspector

lora-inspector tells you what a LoRA or checkpoint `.safetensors` file is by reading the header only. It does not load tensor weights. It does not use the network.

It reports three kinds of claim, and it keeps them apart:

- **stated in metadata** — strings found in the file's `__metadata__`
- **inferred** — a guess from tensor names and shapes, with the evidence for that guess
- **guess** — the most common caption tags in `ss_tag_frequency`, which may be a trigger word and may just be a common tag

If a field is not in the file, it is left out. An inference is not copied from metadata. Metadata is not treated as proof of the guess.

## Install

Python 3.10 or newer. There are no runtime dependencies.

```
pip install .
```

From a checkout, with tests:

```
pip install -e ".[dev]"
python -m pytest
```

The command is `lora-inspector`. `python -m lora_inspector` does the same thing.

## Commands

`inspect` is the default. These are the same:

```
lora-inspector model.safetensors
lora-inspector inspect model.safetensors
```

Other forms:

```
lora-inspector --json model.safetensors
lora-inspector --markdown model.safetensors
lora-inspector --redact model.safetensors
lora-inspector folder/
lora-inspector --recursive folder/
lora-inspector card model.safetensors -o model.md
lora-inspector strip model.safetensors
lora-inspector strip model.safetensors -o cleaned.safetensors
```

`--json` and `--markdown` cannot be combined. Text is the default.

A folder is scanned one level deep. `--recursive` includes subfolders. Files that are not `.safetensors` are ignored, except `.ckpt`, `.pt`, `.pth`, `.pkl`, and `.pickle`, which are refused and reported. If you pass a file path directly, that file is opened even when the folder scanner would have skipped it.

## How to read the output

Text looks like this (the file here is synthetic):

```
stated in metadata:
  ss_network_dim: 16
  ss_network_alpha: 8

inferences:
  inferred network_type: LoRA
    evidence: 4 adapter-like tensors, 0 other tensors, 0 alpha tensors, 0 dora_scale tensors
  inferred base_family: SD1.x
    evidence: cross-attention key/value in-features: 768

likely trigger words (guess):
  label: guess
  blue_square: 12
```

JSON is one object with `files` and `errors`. Each stated field has `"label": "stated in metadata"`. Each inference has `"label": "inferred"`, a `value`, and an `evidence` list. Tag guesses have `"label": "guess"`. `tensor_bytes_loaded` is false for an inspect report.

`card` writes the same information as Markdown, with a short note on how to read it. One file and `-o some.md` writes that file. A directory, or more than one file, needs `-o` to be an existing directory; each card is named `<stem>.md`. Existing files are not overwritten. Without `-o`, the Markdown goes to stdout.

## Metadata

Every `__metadata__` key is shown. Keys commonly written by kohya-style trainers, and keys from the SAI ModelSpec, are listed first when they exist. The names are kept as they appear in the file. In particular these are not merged, because they are different fields:

- `ss_epoch` and `ss_num_epochs`
- `ss_steps` and `ss_max_train_steps`
- `modelspec.license` and `modelspec.licence`

The usual keys are:

- `ss_base_model_version`, `ss_sd_model_name`
- `ss_network_module`, `ss_network_dim`, `ss_network_alpha`, `ss_network_args`
- `ss_resolution`, `ss_epoch`, `ss_num_epochs`, `ss_steps`, `ss_max_train_steps`
- `ss_tag_frequency`, `ss_dataset_dirs`
- `modelspec.title`, `modelspec.architecture`, `modelspec.license`, `modelspec.licence`
- `modelspec.trigger_phrase`, `modelspec.triggers`

`ss_network_args` is shown as the string stored in the file. Nested fields inside it are not promoted to their own keys.

`ss_tag_frequency` is parsed when it is JSON (or a JSON string that contains JSON). Counts are summed across datasets. The report keeps the highest 20 tags. A short value is also shown as stated metadata. A value longer than 2,000 characters is omitted and only its length is kept. `modelspec.thumbnail` is treated the same way when it is long, which covers the usual data URI.

`ss_epoch` is not turned into `ss_num_epochs`, and a missing key is not filled in from a filename or from a tensor shape.

## Inferences

These use tensor names and shapes only:

| field | values |
| --- | --- |
| network type | LoRA, LyCORIS/LoHa, LyCORIS/LoKr, LyCORIS/OFT, full checkpoint, mixed, unknown |
| rank | one rank when the matrices agree, `mixed` when modules differ, `unknown` when they do not agree |
| blocks | DiT, UNet, text encoder, VAE, other |
| base family | SD1.x, SDXL, Flux-style, other, unknown |

`other` means the pattern is recognisable and is not SD1.x, SDXL, or Flux-style. A cross-attention width of 1024 is `other` because that width matches SD2.x. SD3-style `joint_blocks` or a third text encoder are also `other`.

`unknown` means the names and shapes were not enough, or two signals disagreed. The evidence lists the signals. UNet-looking names without a cross-attention width stay `unknown`, because that header could be SD1.x, SD2.x, or SDXL.

Rank comes from LoRA down/up (or `lora_A` / `lora_B`) shapes: down axis 0 and up axis 1, including conv layouts. A transposed pair is used only when the usual axes disagree and the swapped axes agree. LoHa rank is `hada_w1_a` axis 0 when the other factors agree. Factored LoKr uses `lokr_w1_a` axis 0. Full LoKr factors are not reduced to a single LoRA rank; the shapes are in the evidence. Rank is omitted when the file has no adapter matrices, including a full checkpoint. `ss_network_dim` stays in the stated section even when it disagrees with the inferred rank, or when there is no inferred rank.

Text and markdown list at most 40 modules. `--json` lists every module.

Block names are a best effort. Flux-style keys often still start with `lora_unet_` even though the blocks are a DiT; `double_blocks`, `single_blocks`, and `single_transformer_blocks` are reported as DiT. `attn2` key/value shapes are read as cross-attention width (768 SD1.x, 1024 SD2.x, 2048 SDXL). Self-attention (`attn1`) is not used for that, because its width is the channel count.

## Likely trigger words

If `ss_tag_frequency` parses, the highest-count caption tags are listed and labelled as a guess. They are often generic words. A trigger phrase the file actually records (`modelspec.trigger_phrase` or `modelspec.triggers`) is shown only under stated metadata. The guess does not copy it into the tag list and does not claim it is confirmed.

Dataset directory names inside the frequency map are not treated as tags. If those names are absolute paths, they are handled as privacy findings.

## Privacy

Training metadata often stores dataset directories as absolute paths. A path under `/home/<name>`, `/Users/<name>`, or `\Users\<name>` includes a username. `strip` and `--redact` replace the path text with `[redacted-path]`.

The default inspect output prints the metadata and flags the keys. That is deliberate: you are looking at your own file and need to see what would leak. `--redact` changes the report only. It does not change the file. The JSON `file` field stays the path you passed on the command line.

`strip` writes a new `.safetensors` file. It rewrites the header with those paths replaced, copies the tensor bytes unchanged, and checks the copy (same length, byte-for-byte compare, and SHA-256). `data_offsets` stay relative to the tensor region, so a shorter header does not shift them. It will not overwrite the input, and it will not overwrite an existing output. The default output name is `<name>.stripped.safetensors` beside the input. The strip summary does not print the removed paths. If there was nothing to redact, it still writes the copy and says that no metadata keys changed. Tensor bytes are still checked.

A username typed on its own, outside a path, is not detected. `https://` URLs are not treated as local paths.

## Pickle files

`.ckpt`, `.pt`, `.pth`, `.pkl`, and `.pickle` are refused. A file whose bytes are a zip-packed PyTorch save, or pickle protocol bytes that are not a valid safetensors header, is refused too. A safetensors header whose length happens to start with the same first bytes as a pickle protocol is still read, as long as the JSON parses.

This tool does not unpickle anything. For those files, see https://github.com/Deconstruct2021/model-airlock instead.

## Limits

- Header size is 64 MiB by default (`--max-header-bytes`). The reader will not go above 256 MiB.
- At most 200,000 tensors.
- At most 8 shape dimensions, and each dimension at most 100,000,000.
- Each tensor's `data_offsets` must fall inside the bytes after the header, and the byte length must match the dtype and shape.
- Overlapping ranges are reported as warnings. The file is still described.
- Inspect reads the header into memory, up to the limit above, and does not read the tensor bytes. The data-region size comes from the file length. `strip` reads the tensor bytes only to copy and check them.
- Top 20 tags.
- Text and markdown list at most 40 modules.

## What this does not do

- It does not check that weights are finite, that the bytes inside a tensor are uncorrupted, or that a file loads in any particular program.
- It does not prove which base checkpoint a LoRA was trained on. The family is a guess. The trainer's own base-model string, when the file has one, is quoted separately.
- It does not merge, convert, or quantize files.
- It does not fetch licences, hashes, or model cards. It does not use the network.
- It is not a sandbox. A hostile file can still spend CPU on a header up to the size limit.

## Exit status

- 0 — every requested file was read. Warnings still exit 0.
- 1 — a file was missing, malformed, or refused, a folder had nothing to inspect, or `strip` / `card` could not write. Files that did read are still included.
- 2 — the command line was wrong, including an impossible header limit.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT. Copyright (c) 2026 Deconstruct.
