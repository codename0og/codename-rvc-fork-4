import os
import sys
import soxr
import librosa
import ffmpeg
import soundfile as sf
import numpy as np
import re
import unicodedata
import wget
import pyloudnorm as pyln
import torch
import torch.nn.functional as F

from transformers import AutoFeatureExtractor

import logging
import warnings

# Remove this to see warnings about transformers models
warnings.filterwarnings("ignore")

logging.getLogger("fairseq").setLevel(logging.ERROR)
logging.getLogger("faiss.loader").setLevel(logging.ERROR)

now_dir = os.getcwd()
sys.path.append(now_dir)

base_path = os.path.join(now_dir, "rvc", "models", "formant", "stftpitchshift")
stft = base_path + ".exe" if sys.platform == "win32" else base_path


def load_audio_16k(file):
    # this is used by f0 and feature extractions that load preprocessed 16k files, so there's no need to resample - Noobies
    try:
        audio, sr = librosa.load(file, sr=16000)
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio(file, sample_rate):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        audio, sr = sf.read(file)
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio_ffmpeg(
    source: [str, np.ndarray],
    sample_rate: int = 48000,
    source_sr: int = None,
) -> np.ndarray:
    """
    Args:
        source (str | np.ndarray): The path to the audio file or an in-memory audio chunk.
        sample_rate (int): The target sample rate to resample the audio to.
        source_sr (int): The sample rate of the input source. Required for in-memory audio.

    Returns:
        np.ndarray: A NumPy array containing the audio waveform as 32-bit floats.
    """
    if isinstance(source, str):
        # Handle file path
        source = source.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.exists(source):
            raise FileNotFoundError(f"The audio file was not found at the provided path: {source}")

        try:
            out, err = (
                ffmpeg.input(source, threads=0)
                .output("-", format="f32le", acodec="pcm_f32le", ac=1, ar=sample_rate)
                .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
            )
        except ffmpeg.Error as e:
            print(e.stderr.decode())  # Print FFmpeg's error output for debugging
            raise RuntimeError(f"Failed to load audio file '{source}':\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while loading audio: {e}") from e
    elif isinstance(source, np.ndarray):
        # Handle in-memory audio chunk
        if source_sr is None:
            raise ValueError("source_sr must be provided when passing a NumPy array.")
        
        # Ensure the array is a 32-bit float and mono
        if source.dtype != np.float32:
            source = source.astype(np.float32)

        if source.ndim > 1:
            # If stereo, convert to mono
            source = np.mean(source, axis=1)

        try:
            process = (
                ffmpeg
                .input('pipe:0', format='f32le', acodec='pcm_f32le', ar=source_sr, ac=1)
                .output('pipe:1', format='f32le', acodec='pcm_f32le', ar=sample_rate)
                .run_async(pipe_stdin=True, pipe_stdout=True, quiet=True)
            )
            out, err = process.communicate(input=source.tobytes())
        except ffmpeg.Error as e:
            print(e.stderr.decode()) # Print FFmpeg's error output for debugging
            raise RuntimeError(f"Failed to resample audio chunk:\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while processing audio chunk: {e}") from e
    else:
        raise ValueError("Invalid source type. Must be a file path (str) or a NumPy array (np.ndarray).")

    return np.frombuffer(out, np.float32).flatten()


def load_audio_infer(
    file,
    sample_rate,
    **kwargs,
):
    formant_shifting = kwargs.get("formant_shifting", False)
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.isfile(file):
            raise FileNotFoundError(f"File not found: {file}")
        audio, sr = sf.read(file)

        print(f"[INFER] loaded audio: {file}")

        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
            print("[WARNING] Provided input audio is in stereo. Converting to mono. - For future, please use mono only.")
        if sr != sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq")

        if formant_shifting:
            formant_qfrency = kwargs.get("formant_qfrency", 0.8)
            formant_timbre = kwargs.get("formant_timbre", 0.8)

            from stftpitchshift import StftPitchShift

            pitchshifter = StftPitchShift(1024, 32, sample_rate)
            audio = pitchshifter.shiftpitch(
                audio,
                factors=1,
                quefrency=formant_qfrency * 1e-3,
                distortion=formant_timbre,
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")
    return np.array(audio).flatten()


def format_title(title):
    formatted_title = unicodedata.normalize("NFC", title)
    formatted_title = re.sub(r"[\u2500-\u257F]+", "", formatted_title)
    formatted_title = re.sub(r"[^\w\s.-]", "", formatted_title, flags=re.UNICODE)
    formatted_title = re.sub(r"\s+", "_", formatted_title)
    return formatted_title


from transformers import HubertModel
from torch import nn


class HubertModelWithFinalProj(HubertModel):
    def __init__(self, config):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


def load_embedder_model(embedder_model, custom_embedder=None):
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("torch").setLevel(logging.ERROR)

    embedder_root = os.path.join(now_dir, "rvc", "models", "embedders")
    embedding_list = {
        "contentvec": os.path.join(embedder_root, "contentvec"),
        "spin_v1": os.path.join(embedder_root, "spin_v1"),
        "spin_v2": os.path.join(embedder_root, "spin_v2"),
    }

    online_embedders = {
        "contentvec": "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/pytorch_model.bin",
    }

    config_files = {
        "contentvec": "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/config.json",
    }

    if embedder_model == "custom":
        if os.path.exists(custom_embedder):
            model_path = custom_embedder
        else:
            print(f"Custom embedder not found: {custom_embedder}, using contentvec")
            model_path = embedding_list["contentvec"]
    elif embedder_model == "spin_v1":
        model_path = embedding_list[embedder_model]
        bin_file = os.path.join(model_path, "pytorch_model.bin")
        json_file = os.path.join(model_path, "config.json")
    elif embedder_model == "spin_v2":
        model_path = embedding_list[embedder_model]
        bin_file = os.path.join(model_path, "pytorch_model.bin")
        json_file = os.path.join(model_path, "config.json")
    else:
        if embedder_model not in embedding_list:
            print(f"Embedder not found: {embedder_model}, using contentvec")
            embedder_model = "contentvec"
        model_path = embedding_list[embedder_model]
        bin_file = os.path.join(model_path, "pytorch_model.bin")
        json_file = os.path.join(model_path, "config.json")
        os.makedirs(model_path, exist_ok=True)
        if not os.path.exists(bin_file):
            url = online_embedders.get(embedder_model)
            if url is not None:
                print(f"Downloading {url} to {model_path}...")
                wget.download(url, out=bin_file)
        if not os.path.exists(json_file):
            url = config_files.get(embedder_model)
            if url is not None:
                print(f"Downloading {url} to {model_path}...")
                wget.download(url, out=json_file)

    model = HubertModelWithFinalProj.from_pretrained(model_path)

    do_normalize = False
    try:
        fe = AutoFeatureExtractor.from_pretrained(model_path)
        do_normalize = getattr(fe, "do_normalize", False)
    except Exception:
        pass

    return model, do_normalize


def _extract_features_raw(model, source, version):
    if version == "v1":
        outputs = model(
            input_values=source,
            output_hidden_states=True,
            return_dict=True,
        )
        return model.final_proj(outputs.hidden_states[9])

    return model(
        input_values=source,
        output_hidden_states=False,
        return_dict=True,
    ).last_hidden_state


def extract_features(model, source, version, do_normalize=False):
    """Extract HuBERT features for RVC inference/training.

    For v1 (256-D): extracts layer 9 hidden states, then applies final_proj.
    For v2 (768-D): uses the last hidden state directly.

    If do_normalize is True, applies F.layer_norm to the raw waveform before
    feeding to the model (matching what ContentVec/HuBERT expects).

    Args:
        model: HubertModelWithFinalProj instance.
        source: Audio tensor of shape (1, num_samples).
        version: "v1" or "v2".
        do_normalize: Whether to apply layer normalization to the input.

    Returns:
        Tensor of shape (1, T, 256) for v1 or (1, T, 768) for v2.
    """
    if do_normalize:
        source = F.layer_norm(source, source.shape)
    return _extract_features_raw(model, source, version)


def extract_features_tta2x(model, source, version, do_normalize=False):
    """Extract features on a 100 fps grid using TTA2x (test-time augmentation).

    This is a 1:1 reproduction of DDSP-SVC's ContentVec TTA2x approach:
    run the encoder once on the original waveform (frames at 0, 20, 40... ms),
    then again with the waveform delayed by 160 samples / 10 ms at 16 kHz
    (half of the encoder's 320-sample hop; frames at 10, 30, 50... ms), and
    interleave the two 50 fps streams into a single 100 fps stream.

    Args:
        model: HubertModelWithFinalProj instance.
        source: Audio tensor of shape (1, num_samples).
        version: "v1" or "v2".
        do_normalize: Whether to normalize the input waveform before the two passes.

    Returns:
        Tensor of shape (1, ~2T, 256) for v1 or (1, ~2T, 768) for v2.
    """
    if do_normalize:
        source = F.layer_norm(source, source.shape)
    feats = _extract_features_raw(model, source, version)
    shifted_source = F.pad(source, (160, 0))
    feats2 = _extract_features_raw(model, shifted_source, version)

    n = feats2.shape[1] - feats.shape[1]
    if n > 0:
        feats = F.pad(feats, (0, 0, 0, 1))
    feats_tta = torch.cat((feats2, feats), dim=2).reshape(
        feats.shape[0], -1, feats.shape[-1]
    )
    feats_tta = feats_tta[:, 1:, :]
    if n > 0:
        feats_tta = feats_tta[:, :-1, :]
    return feats_tta
