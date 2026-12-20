import datetime
import hashlib
import json
import os
import sys
from collections import OrderedDict

import torch

now_dir = os.getcwd()
sys.path.append(now_dir)


VOCODER_CONFIG_FOLDER = {
    "HiFi-GAN": "hifi",
    "APEX-GAN": "apex_gan",
    "RefineGAN": "refine",
    "RingFormer_v1": "ringformer_v1",
    "RingFormer_v2": "ringformer_v2",
    "Wavehax": "wavehax",
}


class _ConfigNode:
    def __init__(self, data):
        for key, value in data.items():
            setattr(self, key, _ConfigNode(value) if isinstance(value, dict) else value)


def replace_keys_in_dict(d, old_key_part, new_key_part):
    if isinstance(d, OrderedDict):
        updated_dict = OrderedDict()
    else:
        updated_dict = {}
    for key, value in d.items():
        new_key = key.replace(old_key_part, new_key_part)
        if isinstance(value, dict):
            value = replace_keys_in_dict(value, old_key_part, new_key_part)
        updated_dict[new_key] = value
    return updated_dict


def build_synth_config(hps, vocoder):
    """
    Builds the (config_list, vocoder_params) pair from an HParams config.
    """
    config_list = [
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        hps.model.inter_channels,
        hps.model.hidden_channels,
        hps.model.text_enc_filter_channels,
        hps.model.text_enc_hidden_dim,
        hps.model.text_enc_n_heads,
        hps.model.text_enc_n_layers,
        hps.model.text_enc_kernel_size,
        hps.model.text_enc_p_dropout,
        hps.model.gin_channels,
        hps.model.spk_embed_dim,
        hps.data.sample_rate,
    ]

    if vocoder == "Wavehax":
        vocoder_params = {
            "convnext_channels": hps.model.convnext_channels,
            "convnext_expansion": hps.model.convnext_expansion,
            "convnext_kernel_size": hps.model.convnext_kernel_size,
            "convnext_num_blocks": hps.model.convnext_num_blocks,
            "n_fft": hps.model.n_fft,
            "framewise_norm": hps.model.framewise_norm,
        }
    elif vocoder in ["RingFormer_v1", "RingFormer_v2"]:
        vocoder_params = {
            "gen_istft_n_fft": hps.model.gen_istft_n_fft,
            "gen_istft_hop_size": hps.model.gen_istft_hop_size,
            "resblock_kernel_sizes": hps.model.resblock_kernel_sizes,
            "resblock_dilation_sizes": hps.model.resblock_dilation_sizes,
            "upsample_rates": hps.model.upsample_rates,
            "upsample_initial_channel": hps.model.upsample_initial_channel,
            "upsample_kernel_sizes": hps.model.upsample_kernel_sizes,
        }
    else:  # HiFi-GAN, APEX-GAN and RefineGAN
        vocoder_params = {
            "resblock_kernel_sizes": hps.model.resblock_kernel_sizes,
            "resblock_dilation_sizes": hps.model.resblock_dilation_sizes,
            "upsample_rates": hps.model.upsample_rates,
            "upsample_initial_channel": hps.model.upsample_initial_channel,
            "upsample_kernel_sizes": hps.model.upsample_kernel_sizes,
        }

    return config_list, vocoder_params


def load_vocoder_params(sr, vocoder):
    """Rebuild vocoder-specific kwargs from the matching config JSON."""
    folder = VOCODER_CONFIG_FOLDER.get(vocoder)
    if folder is None:
        raise ValueError(f"Unknown vocoder architecture: {vocoder}")

    config_path = os.path.join(now_dir, "rvc", "configs", folder, f"{sr}.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"No config found for vocoder '{vocoder}' at {sr}Hz: {config_path}"
        )

    with open(config_path, "r") as f:
        hps = _ConfigNode(json.load(f))

    return build_synth_config(hps, vocoder)[1]


def extract_model(
    ckpt,
    sr,
    name,
    model_path,
    epoch,
    step,
    hps,
    vocoder,
    architecture,
    pitch_guidance=True,
    version="v2",
):
    try:
        model_dir = os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)

        if os.path.exists(os.path.join(model_dir, "model_info.json")):
            with open(os.path.join(model_dir, "model_info.json"), "r") as f:
                data = json.load(f)
                dataset_length = data.get("total_dataset_duration", None)
                embedder_model = data.get("embedder_model", None)
                speakers_id = data.get("speakers_id", 1)
                vocoder_architecture = data.get("vocoder_architecture", None)
                use_tta2x = bool(data.get("use_tta2x", False))
        else:
            dataset_length = None
            embedder_model = None
            speakers_id = 1
            vocoder_architecture = None
            use_tta2x = False

        with open(os.path.join(now_dir, "assets", "config.json"), "r") as f:
            data = json.load(f)
            model_author = data.get("model_author", None)

        opt = OrderedDict(weight={key: value.half() for key, value in ckpt.items() if "enc_q" not in key})

        # Base configuration list + vocoder-specific params
        config_list, vocoder_params = build_synth_config(hps, vocoder)

        # Assigning to opt config
        opt["config"] = config_list
        opt["vocoder_params"] = vocoder_params

        opt["epoch"] = epoch
        opt["step"] = step
        opt["sr"] = sr
        opt["f0"] = pitch_guidance
        opt["version"] = version
        opt["creation_date"] = datetime.datetime.now().isoformat()

        hash_input = f"{name}-{epoch}-{step}-{sr}-{version}-{opt['config']}"
        opt["model_hash"] = hashlib.sha256(hash_input.encode()).hexdigest()
        opt["dataset_length"] = dataset_length
        opt["model_name"] = name
        opt["author"] = model_author
        opt["embedder_model"] = embedder_model
        opt["use_tta2x"] = use_tta2x
        opt["speakers_id"] = speakers_id
        opt["vocoder"] = vocoder
        opt["vocoder_architecture"] = vocoder_architecture

        # Since fork uses new API for weight norm ( parametrizations )
        # and mainline RVC ( Original ), W-okada and such rely on old API, we're performing keys conversion.
        #
        #   Old API:  .weight_g / .weight_v
        #   New API:  .parametrizations.weight.original0 (direction) / .original1 (gain)

        NEW_TO_OLD = [
            (".parametrizations.weight.original1", ".weight_g"),
            (".parametrizations.weight.original0", ".weight_v"),
        ]
        OLD_TO_NEW = [
            (".weight_g", ".parametrizations.weight.original1"),
            (".weight_v", ".parametrizations.weight.original0"),
        ]

        has_new = any("parametrizations.weight.original" in k for k in opt)
        has_old = any(k.endswith(".weight_v") or k.endswith(".weight_g") for k in opt)

        if architecture == "RVC" and has_new: # RVC Arch models TRAIN with new api, but are SAVED with old-API compatibility in mind.
            for old, new in NEW_TO_OLD:
                opt = replace_keys_in_dict(opt, old, new)

        elif architecture != "RVC" and has_old: # Fork arch doesn't use old API but this is a safety-fallback for whatever
            for old, new in OLD_TO_NEW:
                opt = replace_keys_in_dict(opt, old, new)

        torch.save(opt, model_path)
        print(f"Saved model '{model_path}' (epoch {epoch} and step {step})")

    except Exception as error:
        print(f"An error occurred extracting the model: {error}")
