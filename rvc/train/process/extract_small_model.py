import json
import os
import sys
import torch
import hashlib
import datetime
import traceback
from collections import OrderedDict

now_dir = os.getcwd()
sys.path.append(now_dir)

from rvc.train.process.extract_model import build_synth_config

class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, HParams(**v) if isinstance(v, dict) else v)

# Maps vocoder name to the config folder that holds its config files
VOCODER_CONFIG_FOLDER = {
    "HiFi-GAN": "hifi",
    "APEX-GAN": "apex_gan",
    "RefineGAN": "refine",
    "RingFormer_v1": "ringformer_v1",
    "RingFormer_v2": "ringformer_v2",
    "Wavehax": "wavehax",
}

# Legacy 18-item configs for checkpoints trained with old-style configs.
# Indexes follow the classic layout: [spec, seg, inter, hidden, filter, n_heads,
# n_layers, kernel, dropout, resblock, rk, rd, ups, up_init, up_kern, spk, gin, sr]
LEGACY_CONFIG_MAP = {
    "40000": [
        1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5]] * 3, [10, 10, 2, 2], 512, [16, 16, 4, 4],
        109, 256, 40000,
    ],
}


def legacy_config_for(sr, version):
    if str(sr) in LEGACY_CONFIG_MAP:
        return LEGACY_CONFIG_MAP[str(sr)]
    if sr == 48000:
        return [
            1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
            [3, 7, 11], [[1, 3, 5]] * 3,
            [12, 10, 2, 2] if version != "v1" else [10, 6, 2, 2, 2], 512,
            [24, 20, 4, 4] if version != "v1" else [16, 16, 4, 4, 4],
            109, 256, 48000,
        ]
    if sr == 32000:
        return [
            513, 32, 192, 192, 768, 2, 6, 3, 0, "1",
            [3, 7, 11], [[1, 3, 5]] * 3,
            [10, 8, 2, 2] if version != "v1" else [10, 4, 2, 2, 2], 512,
            [20, 16, 4, 4] if version != "v1" else [16, 16, 4, 4, 4],
            109, 256, 32000,
        ]
    return []


def load_synth_config(sr, vocoder):
    """
    Loads the matching config JSON for (sr, vocoder) and builds the new-format
    (config_list, vocoder_params) pair.
    """
    folder = VOCODER_CONFIG_FOLDER.get(vocoder)
    if folder is None:
        raise ValueError(f"Unknown vocoder '{vocoder}'. Expected one of {sorted(VOCODER_CONFIG_FOLDER)}")

    config_path = os.path.join(now_dir, "rvc", "configs", folder, f"{sr}.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"No config found for vocoder '{vocoder}' at {sr}Hz: {config_path}")

    with open(config_path, "r") as f:
        hps = HParams(**json.load(f))

    return build_synth_config(hps, vocoder)


def extract_small_model(
    path: str,
    name: str,
    output_dir: str,
    sr: int,
    pitch_guidance: bool,
    version: str,
    vocoder: str = "HiFi-GAN",
    new_format: bool = True,
):
    """
    Extracts a small inference-ready model from a Big G checkpoint.

    Args:
        path: Path to the Generator checkpoint (state dict or {"model": ...}).
        name: Output model name.
        output_dir: Directory where the final .pth will be saved.
        sr: Sample rate of the model.
        pitch_guidance: Whether the model was trained with F0 guidance.
        version: Model version ("v1" or "v2").
        vocoder: Vocoder architecture (new format only).
        new_format: If True, writes the 13-item config + vocoder_params built from
            the matching rvc/configs JSON. If False, falls back to the legacy
            18-item config_map for Big checkpoints trained with old-style configs.
    """
    if not path:
        return "Error: Please upload a Generator checkpoint ( Big G network .pth file )."

    if isinstance(new_format, str):
        new_format = new_format.lower() == "new"

    try:
        if not output_dir:
            output_dir = "logs/EXTRACTED_SMALL_MODELS"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        pth_file = f"{name}.pth"
        final_pth_path = os.path.join(output_dir, pth_file)

        ckpt = torch.load(path, map_location="cpu")

        if "model" in ckpt:
            ckpt = ckpt["model"]

        opt = OrderedDict(weight={key: value.half() for key, value in ckpt.items() if "enc_q" not in key})

        if new_format:
            config_list, vocoder_params = load_synth_config(sr, vocoder)
            if "emb_g.weight" in opt["weight"]:
                config_list = list(config_list)
                config_list[11] = opt["weight"]["emb_g.weight"].shape[0]
            opt["config"] = config_list
            opt["vocoder_params"] = vocoder_params
            speakers_id = config_list[11]
        else:
            legacy_config = legacy_config_for(sr, version)
            opt["config"] = legacy_config
            speakers_id = legacy_config[15] if len(legacy_config) > 15 else 1

        opt.update(
            {
                "sr": sr,
                "f0": int(pitch_guidance),
                "version": version,
                "creation_date": datetime.datetime.now().isoformat(),
                "speakers_id": speakers_id,
                "vocoder": vocoder if new_format else "HiFi-GAN",
            }
        )

        torch.save(opt, final_pth_path)

        return f" Successfully extracted and saved model to {final_pth_path} ..."

    except Exception as error:
        print(f"An error occurred extracting the model: {error}")
        return f" Failed to extract model: {error}\n{traceback.format_exc()}"
