"""
Batch worker for codename-rvc-fork-4.

Runs with the fork's env python (e.g. D:\\GITHUB\\codename-rvc-fork-4\\env\\python.exe).
Loads the model ONCE, then converts a shard of files sequentially.

Called by batch_convert_gui.py, but can also be used manually:

    env\\python.exe batch_convert_worker.py --model "logs\\Esdeath_Ultimate\\Esdeath_Ultimate.pth" ^
        --index "logs\\Esdeath_Ultimate\\Esdeath_Ultimate.index" ^
        --filelist shard_0.txt --output_folder "D:\\out" ^
        --index_rate 0.6 --resample_sr 44100 --seed 0

Chained mode (--chained_count N): groups N files into one virtual long file,
runs ONE inference per chain (amortizes F0/index reload + model round-trips),
then splits back. Output names and lengths are enforced 1:1 with the
originals -- any mapping violation falls back to per-file conversion.
"""
import argparse
import gc
import os
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4",
              ".aac", ".alac", ".wma", ".aiff", ".webm", ".ac3")

# Chained mode constants.
# GAP_16K must stay a multiple of 160 (Hubert/hop grid) so gap spans map to
# exact frames and are removed without residue.
GAP_16K = 1600
# Chains are capped so the pipeline stays single-chunk (no internal opt_ts
# joints): 0.9 * Config().x_max seconds, computed at runtime. Multi-chunk
# chains would reintroduce joint bind-gaps inside content.
CHAIN_FRACTION_OF_T_MAX = 0.9
CHAIN_HARD_CAP_SEC = 300.0


def enable_warm_reuse():
    """Load each heavy object ONCE per worker and reuse for every file.

    Identical math to cold mode: same weights, same inputs, same call order.
    What changes is only that these stop being re-read from disk per file:
      - F0 predictor (RMVPE/FCPE/CREPE): pipeline.get_f0() reinstantiates it
        per file, which re-runs torch.load(rmvpe.pt) + .to(device) every time.
      - FAISS index: pipeline.pipeline() re-runs faiss.read_index on the
        66MB .index file every time.
    Peak VRAM is unchanged (the objects were resident during conversion
    anyway); per-file latency drops by the reload cost. Patch lives only in
    this worker script -- core pipeline code is untouched.
    """
    import rvc.infer.pipeline as pipe_mod

    _f0_cache = {}

    def _cached_cls(orig_cls):
        def factory(*a, **k):
            key = (orig_cls.__name__, str(a), str(sorted(k.items(), key=lambda kv: kv[0])))
            inst = _f0_cache.get(key)
            if inst is None:
                inst = orig_cls(*a, **k)
                _f0_cache[key] = inst
            return inst
        factory.__name__ = orig_cls.__name__
        return factory

    for _name in ("RMVPE", "FCPE", "CREPE"):
        _orig = getattr(pipe_mod, _name)
        # factory functions have no __name__ clash issues; keep original reachable
        _cached = _cached_cls(_orig)
        _cached._orig_cls = _orig
        setattr(pipe_mod, _name, _cached)

    import faiss as _faiss

    _index_cache = {}
    _orig_read_index = _faiss.read_index

    def _cached_read_index(path, *a, **k):
        inst = _index_cache.get(path)
        if inst is None:
            inst = _orig_read_index(path, *a, **k)
            _index_cache[path] = inst
        return inst

    _faiss.read_index = _cached_read_index
    print("[WORKER] Warm reuse ON: F0 predictor + FAISS index load once per worker.", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="RVC batch shard worker")
    p.add_argument("--model", required=True, help="Path to .pth / .uvmp model")
    p.add_argument("--index", default="", help="Path to .index file (may be empty)")
    p.add_argument("--filelist", required=True, help="Text file, one input audio path per line")
    p.add_argument("--output_folder", required=True)
    p.add_argument("--index_rate", type=float, default=0.6)
    p.add_argument("--resample_sr", type=int, default=0,
                   help="0 = model default (e.g. 48000). Else 16000/22050/32000/40000/44100/48000. Uses soxr_vhq resampling internally.")
    p.add_argument("--seed", type=int, default=0,
                   help="0 = random seed per file. Non-zero = same fixed seed for every file.")
    p.add_argument("--pitch", type=int, default=0)
    p.add_argument("--f0_method", default="rmvpe",
                   choices=["rmvpe", "fcpe", "crepe", "crepe-tiny"])
    p.add_argument("--export_format", default="WAV",
                   choices=["WAV", "MP3", "FLAC", "OGG", "M4A"])
    p.add_argument("--filter_radius", type=int, default=3)
    p.add_argument("--protect", type=float, default=0.33)
    p.add_argument("--sid", type=int, default=0)
    p.add_argument("--overwrite", action="store_true",
                   help="Re-convert even if output already exists.")
    p.add_argument("--chained_count", type=int, default=0,
                   help="0 = per-file conversion. N>1 = chain N files into one virtual "
                        "file, convert once, split back with 1:1 names/lengths.")
    return p.parse_args()


def _final_path(base, args):
    out_wav = os.path.join(args.output_folder, base + ".wav")
    fmt = args.export_format.lower()
    return (out_wav if fmt == "wav"
            else os.path.join(args.output_folder, base + f".{fmt}")), out_wav


def _convert_one(vc, args, in_path, tag):
    """Single-file conversion. Returns 'ok' / 'fail' / 'skip'. Logs per file.

    NOTE: resampling + 1:1 length enforcement happen HERE, not in convert_audio:
    upstream writes model-SR samples mislabeled with the override SR for WAV,
    so we convert at model SR (resample_sr=0) and resample ourselves.
    """
    import traceback

    import librosa
    import numpy as np
    import soundfile as sf
    from rvc.infer.infer import VoiceConverter

    base = os.path.splitext(os.path.basename(in_path))[0]
    expected, out_wav = _final_path(base, args)

    if (os.path.exists(expected) or os.path.exists(out_wav)) and not args.overwrite:
        print(f"[WORKER] {tag} SKIP (exists): {base}", flush=True)
        return "skip"

    seed = args.seed if args.seed != 0 else random.randint(1, 2 ** 31 - 1)
    print(f"[WORKER] {tag} {base} (seed={seed}) ...", flush=True)
    t0 = time.time()
    try:
        vc.convert_audio(
            audio_input_path=in_path,
            audio_output_path=out_wav,  # VoiceConverter writes WAV then converts format
            model_path=args.model,
            index_path=args.index,
            pitch=args.pitch,
            f0_method=args.f0_method,
            index_rate=args.index_rate,
            volume_envelope=1.0,
            protect=args.protect,
            split_audio=False,
            f0_autotune=False,
            filter_radius=args.filter_radius,
            embedder_model="contentvec",
            clean_audio=False,
            export_format="WAV",  # format conversion happens after our resample
            resample_sr=0,        # model SR, correctly labeled; we resample below
            sid=args.sid,
            seed=seed,
        )
        if not (os.path.isfile(out_wav) and os.path.getsize(out_wav) > 0
                and os.path.getmtime(out_wav) >= t0 - 5):
            print(f"[WORKER] {tag} FAILED: {base} (no output written — see CUDA/error lines above)", flush=True)
            return "fail"
        # Proper resample (upstream skips WAV) + 1:1 length enforcement.
        data, sr_model = sf.read(out_wav, dtype="float32")
        final_sr = args.resample_sr if args.resample_sr >= 16000 else sr_model
        if sr_model != final_sr:
            data = librosa.resample(data.astype(np.float32), orig_sr=sr_model,
                                    target_sr=final_sr, res_type="soxr_vhq").astype(np.float32)
        data = _enforce_array(data, _expected_len(in_path, final_sr), base, tag, final_sr)
        sf.write(out_wav, data, final_sr, format="WAV")
        fmt = args.export_format.lower()
        if fmt != "wav":
            final = VoiceConverter.convert_audio_format(
                out_wav, os.path.join(args.output_folder, base + f".{fmt}"), args.export_format) or expected
            if os.path.abspath(out_wav) != os.path.abspath(final) and os.path.exists(out_wav):
                try:
                    os.remove(out_wav)
                except OSError:
                    pass
        else:
            final = out_wav
        if os.path.isfile(final) and os.path.getsize(final) > 0:
            print(f"[WORKER] {tag} DONE: {base}", flush=True)
            return "ok"
        print(f"[WORKER] {tag} FAILED: {base} (post-process write failed)", flush=True)
        return "fail"
    except Exception as e:  # noqa: BLE001 - log and continue with rest of shard
        print(f"[WORKER] {tag} FAILED: {base}: {e}", flush=True)
        traceback.print_exc()
        return "fail"
    finally:
        try:
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _enforce_array(audio, expected, base, tag, sr=0):
    """Trim/zero-pad to exactly `expected` frames. Engine-safe: never longer."""
    import numpy as np

    n = audio.shape[0]
    if n == expected:
        return audio
    if sr:
        ms = abs(n - expected) * 1000.0 / sr
        loud = " LOUD: >50ms adjustment, check this file!" if ms > 50 else ""
    else:
        loud = ""
    if n > expected:
        print(f"[WORKER] {tag} length enforce: trimmed {base} {n} -> {expected} frames.{loud}", flush=True)
        return audio[:expected]
    print(f"[WORKER] {tag} length enforce: zero-padded {base} {n} -> {expected} frames.{loud}", flush=True)
    return np.pad(audio, (0, expected - n))


def _expected_len(in_path, out_sr):
    """1:1 length promise: output frames for the file's own sample rate."""
    import soundfile as sf

    info = sf.info(in_path)
    if out_sr == info.samplerate:
        return info.frames
    return int(round(info.frames * out_sr / info.samplerate))


def _enforce_len_file(path, expected):
    """Trim/zero-pad an existing file to exactly `expected` frames. Returns True if untouched."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    n = data.shape[0]
    if n == expected:
        return True
    if n > expected:
        print(f"[WORKER] Length enforce: trimmed {os.path.basename(path)} {n} -> {expected} frames", flush=True)
        data = data[:expected]
    else:
        print(f"[WORKER] Length enforce: zero-padded {os.path.basename(path)} {n} -> {expected} frames", flush=True)
        data = np.pad(data, ((0, expected - n), (0, 0)))
    sf.write(path, data, sr, format="WAV")
    return False


def _finish_piece(audio, audio_sr, base, in_path, final_sr, args, tag=""):
    """Peak-norm (per piece, mirrors single-file), resample, enforce 1:1 length, write."""
    import librosa
    import numpy as np
    import soundfile as sf
    from rvc.infer.infer import VoiceConverter

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.abs(audio).max()) / 0.99 if audio.size else 0.0
    if peak > 1:
        audio = (audio / peak).astype(np.float32)
    if audio_sr != final_sr:
        audio = librosa.resample(audio, orig_sr=audio_sr,
                                 target_sr=final_sr, res_type="soxr_vhq").astype(np.float32)
    audio = _enforce_array(audio, _expected_len(in_path, final_sr), base, tag, final_sr)
    out_wav = os.path.join(args.output_folder, base + ".wav")
    sf.write(out_wav, audio, final_sr, format="WAV")
    fmt = args.export_format.lower()
    final = out_wav if fmt == "wav" else os.path.join(args.output_folder, base + f".{fmt}")
    if fmt != "wav":
        conv = VoiceConverter.convert_audio_format(out_wav, final, args.export_format) or final
        final = conv
        if os.path.abspath(out_wav) != os.path.abspath(final) and os.path.exists(out_wav):
            try:
                os.remove(out_wav)
            except OSError:
                pass
    if os.path.isfile(final) and os.path.getsize(final) > 0:
        return final
    return None


def _chain_duration_cap():
    """Max chain seconds: stay single-chunk (no internal opt_ts joints)."""
    from rvc.configs.config import Config

    try:
        return min(CHAIN_HARD_CAP_SEC, CHAIN_FRACTION_OF_T_MAX * Config().x_max)
    except Exception:
        return 58.5


def _build_chains(inputs, count, max_sec):
    """Group sorted files into chains of `count`, splitting further past max_sec."""
    import soundfile as sf

    chains, cur, cur_dur = [], [], 0.0
    for p in inputs:
        try:
            info = sf.info(p)
            dur = info.frames / float(info.samplerate or 1)
        except Exception:
            dur = 0.0
        if cur and (len(cur) >= count or cur_dur + dur > max_sec):
            chains.append(cur)
            cur, cur_dur = [], 0.0
        cur.append(p)
        cur_dur += dur
    if cur:
        chains.append(cur)
    return chains


def _predict_chain_layout(filt, sr_model):
    """Replicate pipeline.py tiling (filt/opt_ts/bounds/trim) to map every
    chain sample to its exact output offset.

    Returns (owned, total) where owned[k] = dict(S, cover_start, cover_end,
    out_start) partitioning the padded input (later chunks yield overlap to
    earlier ones, so content is never duplicated), or None if any assumption
    fails (caller falls back to per-file conversion).

    Assumptions (all runtime-verified by the caller via total assert):
      Hubert frames F(L) = (L-400)//320 + 1  (measured on this codebase)
      net_g output = frames * (sr_model/100) samples exactly.
    """
    import numpy as np
    from scipy import signal as _sig

    from rvc.configs.config import Config
    from rvc.infer.pipeline import bh, ah

    if sr_model % 100 != 0:
        return None
    cfg = Config()
    x_pad, x_query, x_center, x_max = cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max
    w, sr16 = 160, 16000
    t_pad = sr16 * x_pad
    t_pad2 = t_pad * 2
    t_query = sr16 * x_query
    t_center = sr16 * x_center
    t_max = sr16 * x_max

    audio = _sig.filtfilt(bh, ah, filt).astype(np.float32)
    audio_pad_w = np.pad(audio, (w // 2, w // 2), mode="reflect")
    opt_ts = []
    if audio_pad_w.shape[0] > t_max:
        audio_sum = np.zeros_like(audio)
        for i in range(w):
            audio_sum += audio_pad_w[i: i - w]
        for t in range(t_center, audio.shape[0], t_center):
            seg = audio_sum[t - t_query: t + t_query]
            opt_ts.append(t - t_query + np.where(np.abs(seg) == np.abs(seg).min())[0][0])

    Lp = audio.shape[0] + 2 * t_pad
    bounds, s = [], 0
    for t_raw in opt_ts:
        t = t_raw // w * w
        bounds.append((s, t + t_pad2 + w))
        s = t
    bounds.append((s, Lp))

    R_out = sr_model // 100
    t_pad_tgt = sr_model * x_pad
    chunks, cum = [], 0
    for (S, E) in bounds:
        Lk = E - S
        if Lk <= 400:
            return None
        F = (Lk - 400) // 320 + 1
        p = min(Lk // w, 2 * F)
        out = p * R_out - 2 * t_pad_tgt
        if out <= 0:
            return None
        cover_start = S + t_pad
        cover_end = S + p * w - t_pad
        if cover_end <= cover_start:
            return None
        chunks.append((S, E, cover_start, cover_end, cum))
        cum += out

    owned, prev_end = [], None
    for (S, E, cs, ce, out_start) in chunks:
        os_ = cs if prev_end is None else max(cs, prev_end)
        if os_ >= ce:
            return None
        owned.append({"cover_start": cs, "owned_start": os_, "owned_end": ce,
                      "out_start": out_start})
        prev_end = ce
    # Bind-gaps: input ranges with no output anywhere (Hubert floor effect at
    # chunk tails). In unpadded chain coords. Content here is genuinely absent
    # from the pipeline output (same for upstream long-file inference).
    gaps = []
    for k in range(len(owned) - 1):
        if owned[k]["owned_end"] < owned[k + 1]["owned_start"]:
            gaps.append((owned[k]["owned_end"] - t_pad, owned[k + 1]["owned_start"] - t_pad))
    tail_gap = (Lp - t_pad) - owned[-1]["owned_end"]  # >= 0; tail shortfall
    if tail_gap < 0:
        return None
    return owned, cum, t_pad, gaps, tail_gap


def _convert_chain(vc, args, chain_paths, ci, tmp_dir):
    """One inference for the whole chain, then exact split. Returns (ok, fail, skipped)."""
    import numpy as np
    import soundfile as sf
    from rvc.lib.utils import load_audio_infer

    tag = f"[CHAIN {ci} n={len(chain_paths)}]"
    ok = fail = skipped = 0

    # Load pieces @16k (chain domain) + per-file skip check.
    pieces, need_idx = [], []
    for p in chain_paths:
        base = os.path.splitext(os.path.basename(p))[0]
        expected, out_wav = _final_path(base, args)
        if (os.path.exists(expected) or os.path.exists(out_wav)) and not args.overwrite:
            print(f"[WORKER] {tag} SKIP (exists): {base}", flush=True)
            skipped += 1
            continue
        try:
            a16 = load_audio_infer(p, 16000).astype(np.float32)
        except Exception as e:
            print(f"[WORKER] {tag} FAILED: {base} (load: {e})", flush=True)
            fail += 1
            continue
        need_idx.append(len(pieces))
        pieces.append((base, p, a16))

    if not pieces:
        return ok, fail, skipped

    # Build virtual long file: pieces joined with exact GAP_16K silence.
    spans, parts = [], []
    cur = 0
    for j, (base, _p, a16) in enumerate(pieces):
        if j:
            parts.append(np.zeros(GAP_16K, dtype=np.float32))
            cur += GAP_16K
        spans.append((base, cur, cur + a16.shape[0]))
        parts.append(a16)
        cur += a16.shape[0]
    chain = np.concatenate(parts)
    del parts
    chain_in = os.path.join(tmp_dir, f"chain_{ci:03d}_in.wav")
    chain_out = os.path.join(tmp_dir, f"chain_{ci:03d}_out.wav")
    sf.write(chain_in, chain, 16000, format="WAV", subtype="FLOAT")
    del chain
    # Reload through the SAME path inference uses (load_audio_infer on the
    # chain file). Bit-identical input => bit-identical chunking (opt_ts),
    # which float32-vs-float64 filter rounding could otherwise flip.
    chain_reloaded = load_audio_infer(chain_in, 16000)

    seed = args.seed if args.seed != 0 else random.randint(1, 2 ** 31 - 1)
    print(f"[WORKER] {tag} converting {len(pieces)} file(s) as one ({seed=}, "
          f"seed scope = per chain in chained mode) ...", flush=True)
    t0 = time.time()
    try:
        # Force model-SR output: splitting needs the exact integer frame grid,
        # per-piece resampling to the target SR happens in _finish_piece.
        vc.convert_audio(
            audio_input_path=chain_in,
            audio_output_path=chain_out,
            model_path=args.model,
            index_path=args.index,
            pitch=args.pitch,
            f0_method=args.f0_method,
            index_rate=args.index_rate,
            volume_envelope=1.0,
            protect=args.protect,
            split_audio=False,
            f0_autotune=False,
            filter_radius=args.filter_radius,
            embedder_model="contentvec",
            clean_audio=False,
            export_format="WAV",
            resample_sr=0,
            sid=args.sid,
            seed=seed,
        )
    except Exception as e:
        import traceback
        print(f"[WORKER] {tag} chain inference raised: {e} -- falling back to per-file", flush=True)
        traceback.print_exc()
        return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))
    finally:
        try:
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if not (os.path.isfile(chain_out) and os.path.getsize(chain_out) > 0
            and os.path.getmtime(chain_out) >= t0 - 5):
        print(f"[WORKER] {tag} no chain output -- falling back to per-file", flush=True)
        return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))

    # Exact split via predicted tiling layout (never positional guessing).
    data, sr = sf.read(chain_out, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)
    R = sr / 16000.0
    layout = _predict_chain_layout(chain_reloaded, sr)
    del chain_reloaded
    if layout is None:
        print(f"[WORKER] {tag} layout unpredictable -- falling back to per-file", flush=True)
        return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))
    owned, total_pred, t_pad, bind_gaps, tail_gap = layout
    if total_pred != data.shape[0]:
        print(f"[WORKER] {tag} layout mismatch (predicted {total_pred} vs actual {data.shape[0]}) "
              f"-- falling back to per-file", flush=True)
        return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))

    # Allowed zones for bind-gaps: inter-piece silences + already-skipped spans.
    # A bind-gap inside a REQUIRED piece would eat real content -> fallback.
    required = set(need_idx)
    piece_ranges = {k: (spans[k][1], spans[k][2]) for k in range(len(pieces))}
    safe_zones = []
    for k in range(len(pieces)):
        if k not in required:
            safe_zones.append(piece_ranges[k])
    for k in range(len(pieces) - 1):
        safe_zones.append((spans[k][2], spans[k + 1][1]))  # inter-piece gap
    for (g0, g1) in bind_gaps:
        if not any(z0 <= g0 and g1 <= z1 for (z0, z1) in safe_zones):
            print(f"[WORKER] {tag} chunk joint eats content @[{g0},{g1}] -- falling back to per-file", flush=True)
            return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))
    if bind_gaps:
        print(f"[WORKER] {tag} {len(bind_gaps)} joint gap(s) land in silences, pieces unaffected", flush=True)

    # Piece spans in unpadded chain coords -> assembled output via owned partition.
    # Last required piece may be short by the tail shortfall (padded in _finish_piece).
    piece_spans = []  # per piece: list of (out_a, out_b) segments
    tol = 0 if float(R).is_integer() else 1
    tail_allow = R * tail_gap + tol
    last_req = max(required) if required else -1
    for k, (base, A, B) in enumerate(spans):
        segs, lo, hi = [], A + t_pad, B + t_pad
        for ch in owned:
            a = max(lo, ch["owned_start"])
            b = min(hi, ch["owned_end"])
            if b > a:
                oa = ch["out_start"] + int(round((a - ch["cover_start"]) * R))
                ob = ch["out_start"] + int(round((b - ch["cover_start"]) * R))
                if not (0 <= oa <= ob <= data.shape[0]):
                    segs = None
                    break
                segs.append((oa, ob))
        if not segs:
            print(f"[WORKER] {tag} mapping violation on {base} -- falling back to per-file", flush=True)
            return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))
        piece_spans.append(segs)
        got_len = sum(b - a for a, b in segs)
        want_len = R * (B - A)
        short = want_len - got_len
        allowed = tail_allow if k == last_req else tol
        if short < -tol or short > allowed:
            print(f"[WORKER] {tag} mapping violation on {base} -- falling back to per-file", flush=True)
            return _convert_chain_fallback(vc, args, pieces, need_idx, tag, (ok, fail, skipped))

    final_sr = args.resample_sr if args.resample_sr >= 16000 else sr
    for k, (base, in_path, _a) in enumerate(pieces):
        if k not in need_idx:
            continue
        segs = piece_spans[k]
        piece = np.concatenate([data[a:b] for a, b in segs]) if len(segs) > 1 else data[segs[0][0]:segs[0][1]].copy()
        got = _finish_piece(piece, sr, base, in_path, final_sr, args, tag)
        if got:
            print(f"[WORKER] {tag} DONE: {base}", flush=True)
            ok += 1
        else:
            print(f"[WORKER] {tag} FAILED: {base} (piece write failed)", flush=True)
            fail += 1

    for f in (chain_in, chain_out):
        try:
            if os.path.exists(f):
                os.remove(f)
        except OSError:
            pass
    print(f"[WORKER] {tag} split {ok} file(s), 1:1 names + lengths enforced", flush=True)
    return ok, fail, skipped


def _convert_chain_fallback(vc, args, pieces, need_idx, tag, counts):
    """Safety net: per-file conversion + length enforcement, so the 1:1 promise holds."""
    ok, fail, skipped = counts
    for k, (base, in_path, _a) in enumerate(pieces):
        if k not in need_idx:
            continue
        r = _convert_one(vc, args, in_path, tag)
        if r == "ok":
            expected, out_wav = _final_path(base, args)
            target = expected if os.path.exists(expected) else out_wav
            if os.path.exists(target):
                exp_len = _expected_len(in_path, __import__("soundfile").info(target).samplerate)
                _enforce_len_file(target, exp_len)
            ok += 1
        elif r == "skip":
            skipped += 1
        else:
            fail += 1
    return ok, fail, skipped


def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        print(f"[WORKER] Model not found: {args.model}", flush=True)
        sys.exit(2)
    if args.index and not os.path.isfile(args.index):
        print(f"[WORKER] WARNING: index not found ({args.index}), continuing without index.", flush=True)
        args.index = ""
    if not os.path.isfile(args.filelist):
        print(f"[WORKER] Filelist not found: {args.filelist}", flush=True)
        sys.exit(2)
    os.makedirs(args.output_folder, exist_ok=True)

    with open(args.filelist, "r", encoding="utf-8") as f:
        inputs = [line.strip().strip('"') for line in f if line.strip()]

    inputs = [x for x in inputs if os.path.isfile(x)]
    print(f"[WORKER] {len(inputs)} file(s) in this shard. Model: {os.path.basename(args.model)}", flush=True)

    from rvc.infer.infer import VoiceConverter

    enable_warm_reuse()
    vc = VoiceConverter()
    ok, fail, skipped = 0, 0, 0

    if args.chained_count and args.chained_count > 1:
        import tempfile

        cap = _chain_duration_cap()
        chains = _build_chains(inputs, args.chained_count, cap)
        print(f"[WORKER] Chained inference ON: {len(inputs)} file(s) -> {len(chains)} chain(s) "
              f"(count={args.chained_count}, max ~{cap:.0f}s/chain for single-pass, "
              f"gap=0.1s, seed scope=per chain)", flush=True)
        tmp_dir = tempfile.mkdtemp(prefix="rvc_chain_")
        for ci, chain_paths in enumerate(chains):
            c_ok, c_fail, c_skip = _convert_chain(vc, args, chain_paths, ci, tmp_dir)
            ok, fail, skipped = ok + c_ok, fail + c_fail, skipped + c_skip
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    else:
        for i, in_path in enumerate(inputs, 1):
            r = _convert_one(vc, args, in_path, f"[{i}/{len(inputs)}]")
            if r == "ok":
                ok += 1
            elif r == "skip":
                skipped += 1
            else:
                fail += 1

    print(f"[WORKER] Shard finished. ok={ok} failed={fail} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
