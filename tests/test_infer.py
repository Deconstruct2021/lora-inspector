"""Inferences come from tensor names and shapes, not from metadata."""

from __future__ import annotations

import json

from synth import inferred_map, load_report, lora_pair, stated_map


UNET = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"
TE = "lora_te_text_model_encoder_layers_0_self_attn_q_proj"


def test_sd1_lora_is_inferred_even_when_metadata_names_another_family(tmp_path):
    tensors = [
        *lora_pair(UNET, 4, 768, 320),
        *lora_pair(TE, 4, 8, 8),
        (f"{UNET}.alpha", "F32", []),
    ]
    _path, report = load_report(
        tmp_path,
        "sd1.safetensors",
        tensors,
        {
            "ss_base_model_version": "flux-made-up",
            "ss_network_dim": "128",
            "ss_network_alpha": "64",
            "trainer_note": "synthetic",
        },
    )
    inferred = inferred_map(report)
    stated = stated_map(report)
    assert inferred["network_type"]["label"] == "inferred"
    assert inferred["network_type"]["value"] == "LoRA"
    assert inferred["base_family"]["value"] == "SD1.x"
    assert "768" in " ".join(inferred["base_family"]["evidence"])
    assert "flux-made-up" not in " ".join(inferred["base_family"]["evidence"])
    assert inferred["blocks"]["value"] == "UNet, text encoder"
    assert inferred["rank"]["value"] == "4"
    assert stated["ss_base_model_version"]["value"] == "flux-made-up"
    assert stated["ss_base_model_version"]["label"] == "stated in metadata"
    assert stated["ss_network_dim"]["value"] == "128"
    assert [field["key"] for field in report["stated_in_metadata"]] == [
        "ss_base_model_version",
        "ss_network_dim",
        "ss_network_alpha",
        "trainer_note",
    ]
    assert report["likely_trigger_words"] is None
    ranks = {module["name"]: module["rank"] for module in report["modules"]}
    assert ranks[UNET] == 4
    assert ranks[TE] == 4
    assert "1 alpha" in " ".join(inferred["network_type"]["evidence"])


def test_stated_training_fields_are_not_merged_or_invented(tmp_path):
    metadata = {
        "ss_epoch": "3",
        "ss_num_epochs": "10",
        "ss_steps": "20",
        "ss_max_train_steps": "100",
        "ss_resolution": "(512, 512)",
        "ss_network_module": "networks.lora",
        "ss_network_args": json.dumps({"conv_dim": 8, "algo": "lora"}),
        "modelspec.title": "Synthetic square",
        "modelspec.architecture": "stable-diffusion-v1",
        "modelspec.license": "MIT",
        "modelspec.licence": "MIT-spellings",
        "modelspec.trigger_phrase": "blue square",
    }
    _path, report = load_report(tmp_path, "stated.safetensors", lora_pair(TE, 2, 4, 4), metadata)
    stated = stated_map(report)
    assert stated["ss_epoch"]["value"] == "3"
    assert stated["ss_num_epochs"]["value"] == "10"
    assert stated["ss_steps"]["value"] == "20"
    assert stated["ss_max_train_steps"]["value"] == "100"
    assert "ss_resolution" in stated
    assert "conv_dim" not in stated
    assert "conv_dim" in stated["ss_network_args"]["value"]
    assert stated["modelspec.license"]["value"] == "MIT"
    assert stated["modelspec.licence"]["value"] == "MIT-spellings"
    assert "ss_dataset_dirs" not in stated
    assert "ss_network_alpha" not in stated


def test_both_sdxl_and_sd1_widths_keep_sdxl_and_record_both(tmp_path):
    other = UNET + "_b"
    _path, report = load_report(
        tmp_path,
        "both-widths.safetensors",
        [*lora_pair(UNET, 4, 2048, 8), *lora_pair(other, 4, 768, 8)],
    )
    inferred = inferred_map(report)
    assert inferred["base_family"]["value"] == "SDXL"
    evidence = " ".join(inferred["base_family"]["evidence"])
    assert "768" in evidence and "2048" in evidence


def test_sdxl_from_context_width_and_from_a_second_text_encoder(tmp_path):
    width_only = lora_pair(UNET, 4, 2048, 8)
    _path, by_width = load_report(tmp_path, "width.safetensors", width_only)
    assert inferred_map(by_width)["base_family"]["value"] == "SDXL"

    te1 = "lora_te1_text_model_encoder_layers_0_mlp_fc1"
    _path, by_name = load_report(tmp_path, "name.safetensors", lora_pair(te1, 4, 8, 8))
    inferred = inferred_map(by_name)
    assert inferred["base_family"]["value"] == "SDXL"
    assert inferred["blocks"]["value"] == "text encoder"
    assert "second text encoder" in " ".join(inferred["base_family"]["evidence"])


def test_diffusers_lora_names(tmp_path):
    module = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
    _path, report = load_report(
        tmp_path,
        "diffusers.safetensors",
        lora_pair(module, 8, 768, 320, down="lora_A", up="lora_B"),
    )
    inferred = inferred_map(report)
    assert inferred["network_type"]["value"] == "LoRA"
    assert inferred["rank"]["value"] == "8"
    assert inferred["base_family"]["value"] == "SD1.x"
    assert inferred["blocks"]["value"] == "UNet"


def test_peft_default_suffix_and_conv_rank(tmp_path):
    module = "lora_unet_down_blocks_0_resnets_0_conv1"
    tensors = [
        (f"{module}.lora_A.default.weight", "F16", [4, 3, 3, 3]),
        (f"{module}.lora_B.default.weight", "F16", [8, 4, 1, 1]),
    ]
    _path, report = load_report(tmp_path, "conv.safetensors", tensors)
    inferred = inferred_map(report)
    assert inferred["rank"]["value"] == "4"
    assert inferred["base_family"]["value"] == "unknown"
    assert "UNet-style names" in " ".join(inferred["base_family"]["evidence"])
    assert report["modules"][0]["block"] == "UNet"


def test_flux_style_stays_flux_when_a_second_text_encoder_is_present(tmp_path):
    tensors = [
        *lora_pair("lora_unet_double_blocks_0_img_attn_proj", 4, 16, 16),
        *lora_pair("lora_unet_single_blocks_0_linear1", 4, 16, 16),
        *lora_pair("lora_te1_clip_mlp", 4, 8, 8),
    ]
    _path, report = load_report(tmp_path, "flux.safetensors", tensors)
    inferred = inferred_map(report)
    assert inferred["network_type"]["value"] == "LoRA"
    assert inferred["base_family"]["value"] == "Flux-style"
    assert inferred["blocks"]["value"] == "DiT, text encoder"
    assert "signals disagree" not in " ".join(inferred["base_family"]["evidence"])


def test_conflicting_family_signals_are_unknown(tmp_path):
    tensors = [
        *lora_pair("lora_unet_double_blocks_0_img_attn_proj", 4, 16, 16),
        *lora_pair(UNET, 4, 768, 8),
    ]
    _path, report = load_report(tmp_path, "conflict.safetensors", tensors)
    inferred = inferred_map(report)
    assert inferred["base_family"]["value"] == "unknown"
    assert "disagree" in " ".join(inferred["base_family"]["evidence"])


def test_sd2_width_is_other(tmp_path):
    _path, report = load_report(tmp_path, "sd2.safetensors", lora_pair(UNET, 4, 1024, 8))
    inferred = inferred_map(report)
    assert inferred["base_family"]["value"] == "other"
    joined = " ".join(inferred["base_family"]["evidence"])
    assert "1024" in joined
    assert "SD2.x" in joined


def test_sd3_joint_blocks_are_other(tmp_path):
    _path, report = load_report(
        tmp_path,
        "sd3.safetensors",
        lora_pair("lora_unet_joint_blocks_0_attn", 4, 8, 8),
    )
    assert inferred_map(report)["base_family"]["value"] == "other"
    assert inferred_map(report)["blocks"]["value"] == "DiT"


def test_loha_lokr_and_oft(tmp_path):
    _path, loha = load_report(
        tmp_path,
        "loha.safetensors",
        [
            ("lora_unet_down_blocks_0.hada_w1_a", "F16", [8, 16]),
            ("lora_unet_down_blocks_0.hada_w1_b", "F16", [32, 8]),
            ("lora_unet_down_blocks_0.hada_w2_a", "F16", [8, 16]),
            ("lora_unet_down_blocks_0.hada_w2_b", "F16", [32, 8]),
        ],
    )
    assert inferred_map(loha)["network_type"]["value"] == "LyCORIS/LoHa"
    assert inferred_map(loha)["rank"]["value"] == "8"

    _path, factored = load_report(
        tmp_path,
        "lokr.safetensors",
        [
            ("lora_unet_down_blocks_0.lokr_w1_a", "F16", [2, 8]),
            ("lora_unet_down_blocks_0.lokr_w1_b", "F16", [8, 2]),
            ("lora_unet_down_blocks_0.lokr_w2", "F16", [4, 4]),
        ],
    )
    assert inferred_map(factored)["network_type"]["value"] == "LyCORIS/LoKr"
    assert inferred_map(factored)["rank"]["value"] == "2"

    _path, full = load_report(
        tmp_path,
        "lokr-full.safetensors",
        [
            ("lora_unet_down_blocks_0.lokr_w1", "F32", [16, 8]),
            ("lora_unet_down_blocks_0.lokr_w2", "F32", [8, 16]),
        ],
    )
    assert inferred_map(full)["network_type"]["value"] == "LyCORIS/LoKr"
    assert inferred_map(full)["rank"]["value"] == "unknown"
    assert "not reduced" in " ".join(inferred_map(full)["rank"]["evidence"])

    _path, oft = load_report(
        tmp_path,
        "oft.safetensors",
        [("lora_unet_down_blocks_0.oft_diag", "F32", [4])],
    )
    assert inferred_map(oft)["network_type"]["value"] == "LyCORIS/OFT"


def test_full_checkpoint_and_unknown_and_mixed(tmp_path):
    _path, checkpoint = load_report(
        tmp_path,
        "checkpoint.safetensors",
        [
            (
                "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
                "F16",
                [8, 768],
            ),
            (
                "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight",
                "F16",
                [4, 4],
            ),
            ("first_stage_model.decoder.conv_in.weight", "F16", [2, 2, 1, 1]),
        ],
    )
    inferred = inferred_map(checkpoint)
    assert inferred["network_type"]["value"] == "full checkpoint"
    assert inferred["base_family"]["value"] == "SD1.x"
    assert inferred["blocks"]["value"] == "UNet, text encoder, VAE"
    assert "rank" not in inferred

    _path, unknown = load_report(tmp_path, "custom.safetensors", [("custom.weight", "F32", [2, 2])])
    assert inferred_map(unknown)["network_type"]["value"] == "unknown"
    assert inferred_map(unknown)["base_family"]["value"] == "unknown"

    _path, mixed = load_report(
        tmp_path,
        "mixed.safetensors",
        [
            *lora_pair("lora_unet_down_blocks_0_resnets_0_conv1", 4, 8, 8),
            ("model.diffusion_model.middle_block.1.weight", "F32", [2, 2]),
        ],
    )
    assert inferred_map(mixed)["network_type"]["value"] == "mixed"


def test_rank_disagreement_and_transposed_layout(tmp_path):
    _path, bad = load_report(
        tmp_path,
        "bad-rank.safetensors",
        [
            ("lora_unet_down_blocks_0.lora_down.weight", "F16", [4, 8]),
            ("lora_unet_down_blocks_0.lora_up.weight", "F16", [7, 5]),
        ],
    )
    assert inferred_map(bad)["rank"]["value"] == "unknown"
    assert bad["modules"][0]["rank"] is None

    _path, transposed = load_report(
        tmp_path,
        "transposed.safetensors",
        [
            ("lora_unet_down_blocks_0.lora_down.weight", "F16", [16, 4]),
            ("lora_unet_down_blocks_0.lora_up.weight", "F16", [4, 32]),
        ],
    )
    assert inferred_map(transposed)["rank"]["value"] == "4"
    assert "transposed" in transposed["modules"][0]["detail"]


def test_metadata_only_file_does_not_invent_a_rank(tmp_path):
    _path, report = load_report(
        tmp_path,
        "meta.safetensors",
        [],
        {"ss_network_dim": "32", "ss_network_alpha": "16"},
    )
    inferred = inferred_map(report)
    assert inferred["network_type"]["value"] == "unknown"
    assert "rank" not in inferred
    assert stated_map(report)["ss_network_dim"]["value"] == "32"
    assert report["tensor_count"] == 0


def test_dora_scale_is_evidence_not_a_separate_network(tmp_path):
    module = "lora_unet_down_blocks_0"
    _path, report = load_report(
        tmp_path,
        "dora.safetensors",
        [
            *lora_pair(module, 4, 8, 8),
            (f"{module}.dora_scale", "F16", [8]),
        ],
    )
    assert inferred_map(report)["network_type"]["value"] == "LoRA"
    assert "dora_scale" in " ".join(inferred_map(report)["network_type"]["evidence"])
