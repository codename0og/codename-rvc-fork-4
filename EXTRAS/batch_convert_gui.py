"""
Simple batch-conversion GUI for codename-rvc-fork-4.

Run with ANY python that has tkinter (system python is fine):
    python batch_convert_gui.py

The actual inference is delegated to N parallel worker processes running
with the fork's env python (default D:\\GITHUB\\codename-rvc-fork-4\\env\\python.exe),
each worker loads the model once and converts its shard sequentially.

Covers the requested controls:
  1. Model picker (.pth / .uvmp)
  2. Index picker (.index)
  3. Index strength (index_rate 0.0 - 1.0)
  4. Parallel workers slider (1 - 8)
  5. Output sample rate (model default or explicit; resampled with soxr_vhq inside RVC)
  6. Input folder (all audio inside is converted)
  7. Output folder
  8. Seed (0 = random per file, else same fixed seed for all files)
  9. Env python picker
"""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(REPO_ROOT, "batch_gui_config.json")
WORKER_SCRIPT = os.path.join(REPO_ROOT, "batch_convert_worker.py")

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4",
              ".aac", ".alac", ".wma", ".aiff", ".webm", ".ac3")

DEFAULTS = {
    "env_python": r"D:\GITHUB\codename-rvc-fork-4\env\python.exe",
    "model": r"D:\GITHUB\codename-rvc-fork-4\logs\Esdeath_Ultimate\Esdeath_Ultimate.pth",
    "index": r"D:\GITHUB\codename-rvc-fork-4\logs\Esdeath_Ultimate\Esdeath_Ultimate.index",
    "index_rate": 0.6,
    "workers": 1,
    "sample_rate": "Model default",
    "input_folder": "",
    "output_folder": "",
    "seed": 0,
    "pitch": 0,
    "f0_method": "rmvpe",
    "export_format": "WAV",
    "overwrite": False,
    "chained": False,
    "chain_count": 100,
}

SAMPLE_RATE_OPTIONS = ["Model default", "16000", "22050", "32000", "40000", "44100", "48000"]


def load_config():
    cfg = dict(DEFAULTS)
    try:
        if os.path.isfile(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass


class BatchGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RVC Batch Converter — L4D2 voice-mod helper")
        self.geometry("760x680")
        self.cfg = load_config()

        self.log_queue = queue.Queue()
        self.procs = []
        self.stop_event = threading.Event()
        self.running = False

        self._build_widgets()
        self._poll_log()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI ----------
    def _path_row(self, parent, label, key, is_file, filetypes=None, is_dir=False):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=2)
        ttk.Label(frame, text=label, width=16).pack(side="left")
        var = tk.StringVar(value=self.cfg.get(key, ""))
        entry = ttk.Entry(frame, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        def browse():
            if is_dir:
                v = filedialog.askdirectory()
            else:
                v = filedialog.askopenfilename(filetypes=filetypes) if filetypes else filedialog.askopenfilename()
            if v:
                var.set(v)
        ttk.Button(frame, text="Browse…", command=browse).pack(side="right")
        setattr(self, f"var_{key}", var)
        return var

    def _build_widgets(self):
        pad = {"padx": 10, "pady": 2}
        ttk.Label(self, text="RVC Batch Converter", font=("", 13, "bold")).pack(pady=(10, 2))
        ttk.Label(self, text="Each worker holds the full model + F0 in VRAM: 1 is safest, 3-4 only with headroom. Warm reuse is ON (F0 + index load once per worker).",
                  wraplength=700, foreground="red").pack(pady=(0, 6))

        paths = ttk.LabelFrame(self, text="Paths")
        paths.pack(fill="x", padx=10, pady=4)
        self._path_row(paths, "Env python", "env_python", True,
                       [("Python", "python.exe"), ("All", "*.*")])
        self._path_row(paths, "Model (.pth)", "model", True,
                       [("Model", "*.pth *.uvmp"), ("All", "*.*")])
        self._path_row(paths, "Index (.index)", "index", True,
                       [("Index", "*.index"), ("All", "*.*")])
        self._path_row(paths, "Input folder", "input_folder", False, None, True)
        self._path_row(paths, "Output folder", "output_folder", False, None, True)

        params = ttk.LabelFrame(self, text="Conversion settings")
        params.pack(fill="x", padx=10, pady=4)

        # Index strength
        row1 = ttk.Frame(params); row1.pack(fill="x", **pad)
        ttk.Label(row1, text="Index strength", width=16).pack(side="left")
        self.var_index_rate = tk.DoubleVar(value=float(self.cfg.get("index_rate", 0.6)))
        self.lbl_index_rate = ttk.Label(row1, text=f"{self.var_index_rate.get():.2f}", width=5)
        self.lbl_index_rate.pack(side="right")
        s1 = ttk.Scale(row1, from_=0.0, to=1.0, variable=self.var_index_rate,
                       command=lambda _v: self.lbl_index_rate.config(text=f"{self.var_index_rate.get():.2f}"))
        s1.pack(side="left", fill="x", expand=True, padx=6)

        # Parallel workers
        row2 = ttk.Frame(params); row2.pack(fill="x", **pad)
        ttk.Label(row2, text="Parallel workers", width=16).pack(side="left")
        self.var_workers = tk.IntVar(value=int(self.cfg.get("workers", 1)))
        self.lbl_workers = ttk.Label(row2, text=str(self.var_workers.get()), width=5)
        self.lbl_workers.pack(side="right")
        s2 = ttk.Scale(row2, from_=1, to=8, variable=self.var_workers,
                       command=lambda _v: self.lbl_workers.config(text=str(int(float(_v)))))
        s2.pack(side="left", fill="x", expand=True, padx=6)

        # Sample rate / seed / pitch / f0 / format
        row3 = ttk.Frame(params); row3.pack(fill="x", **pad)
        ttk.Label(row3, text="Output sample rate", width=16).pack(side="left")
        self.var_sample_rate = tk.StringVar(value=self.cfg.get("sample_rate", "Model default"))
        ttk.Combobox(row3, textvariable=self.var_sample_rate, values=SAMPLE_RATE_OPTIONS,
                     state="readonly", width=16).pack(side="left")
        ttk.Label(row3, text="(soxr_vhq resample; Model default = e.g. 48000)").pack(side="left", padx=6)

        row4 = ttk.Frame(params); row4.pack(fill="x", **pad)
        ttk.Label(row4, text="Seed", width=16).pack(side="left")
        self.var_seed = tk.IntVar(value=int(self.cfg.get("seed", 0)))
        ttk.Spinbox(row4, from_=-1, to=2**31 - 1, textvariable=self.var_seed, width=14).pack(side="left")
        ttk.Label(row4, text="0 = random per file, else same seed for all", foreground="gray").pack(side="left", padx=6)

        row5 = ttk.Frame(params); row5.pack(fill="x", **pad)
        ttk.Label(row5, text="Pitch", width=16).pack(side="left")
        self.var_pitch = tk.IntVar(value=int(self.cfg.get("pitch", 0)))
        ttk.Spinbox(row5, from_=-24, to=24, textvariable=self.var_pitch, width=6).pack(side="left", padx=(0, 12))
        ttk.Label(row5, text="F0 method").pack(side="left")
        self.var_f0 = tk.StringVar(value=self.cfg.get("f0_method", "rmvpe"))
        ttk.Combobox(row5, textvariable=self.var_f0, values=["rmvpe", "fcpe", "crepe", "crepe-tiny"],
                     state="readonly", width=11).pack(side="left", padx=6)
        ttk.Label(row5, text="Format").pack(side="left")
        self.var_format = tk.StringVar(value=self.cfg.get("export_format", "WAV"))
        ttk.Combobox(row5, textvariable=self.var_format, values=["WAV", "FLAC", "MP3", "OGG", "M4A"],
                     state="readonly", width=8).pack(side="left", padx=6)
        self.var_overwrite = tk.BooleanVar(value=bool(self.cfg.get("overwrite", False)))
        ttk.Checkbutton(row5, text="Overwrite", variable=self.var_overwrite).pack(side="left", padx=6)

        row6 = ttk.Frame(params); row6.pack(fill="x", **pad)
        self.var_chained = tk.BooleanVar(value=bool(self.cfg.get("chained", False)))
        ttk.Checkbutton(row6, text="Chained inference", variable=self.var_chained).pack(side="left")
        ttk.Label(row6, text="Count").pack(side="left", padx=(12, 2))
        self.var_chain_count = tk.IntVar(value=int(self.cfg.get("chain_count", 100)))
        ttk.Spinbox(row6, from_=2, to=500, textvariable=self.var_chain_count, width=6).pack(side="left")
        ttk.Label(row6, text="files/chain (auto-split ~1min single-pass chains). Seed applies per chain.",
                  foreground="gray").pack(side="left", padx=6)

        # Buttons + progress
        btns = ttk.Frame(self); btns.pack(fill="x", padx=10, pady=6)
        self.btn_start = ttk.Button(btns, text="Start batch", command=self.start_batch)
        self.btn_start.pack(side="left", padx=(0, 6))
        self.btn_stop = ttk.Button(btns, text="Stop", command=self.stop_batch, state="disabled")
        self.btn_stop.pack(side="left")
        self.progress = ttk.Progressbar(btns, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=10)
        self.lbl_status = ttk.Label(btns, text="idle", width=22)
        self.lbl_status.pack(side="right")

        logframe = ttk.LabelFrame(self, text="Log")
        logframe.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.log_text = tk.Text(logframe, height=14, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=6)

    # ---------- logging ----------
    def log(self, msg):
        self.log_queue.put(msg)

    def _poll_log(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.config(state="normal")
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
                self.log_text.config(state="disabled")
                if "DONE:" in msg or "FAILED:" in msg or "SKIP" in msg:
                    try:
                        self.progress["value"] += 1
                    except Exception:
                        pass
        except queue.Empty:
            pass
        self.after(150, self._poll_log)

    # ---------- batch ----------
    def _collect_settings(self):
        return {
            "env_python": self.var_env_python.get().strip().strip('"'),
            "model": self.var_model.get().strip().strip('"'),
            "index": self.var_index.get().strip().strip('"'),
            "index_rate": round(float(self.var_index_rate.get()), 3),
            "workers": max(1, min(8, int(float(self.var_workers.get())))),
            "sample_rate": self.var_sample_rate.get().strip(),
            "input_folder": self.var_input_folder.get().strip().strip('"'),
            "output_folder": self.var_output_folder.get().strip().strip('"'),
            "seed": int(self.var_seed.get()),
            "pitch": int(self.var_pitch.get()),
            "f0_method": self.var_f0.get().strip(),
            "export_format": self.var_format.get().strip().upper(),
            "overwrite": bool(self.var_overwrite.get()),
            "chained": bool(self.var_chained.get()),
            "chain_count": max(2, int(self.var_chain_count.get())),
        }

    def start_batch(self):
        if self.running:
            return
        s = self._collect_settings()
        save_config(s)

        # Validation
        if not os.path.isfile(s["env_python"]):
            return messagebox.showerror("Error", f"Env python not found:\n{s['env_python']}")
        if not os.path.isfile(s["model"]):
            return messagebox.showerror("Error", f"Model not found:\n{s['model']}")
        if s["index"] and not os.path.isfile(s["index"]):
            if not messagebox.askyesno("Index missing",
                    f"Index not found:\n{s['index']}\n\nContinue without index (weaker similarity)?"):
                return
            s["index"] = ""
        if not os.path.isdir(s["input_folder"]):
            return messagebox.showerror("Error", f"Input folder not found:\n{s['input_folder']}")
        if not s["output_folder"]:
            return messagebox.showerror("Error", "Pick an output folder first.")
        os.makedirs(s["output_folder"], exist_ok=True)
        if not os.path.isfile(WORKER_SCRIPT):
            return messagebox.showerror("Error", f"Worker script missing:\n{WORKER_SCRIPT}")

        files = [os.path.join(s["input_folder"], f) for f in sorted(os.listdir(s["input_folder"]))
                 if f.lower().endswith(AUDIO_EXTS)]
        if not files:
            return messagebox.showerror("Error", f"No audio files found in:\n{s['input_folder']}")
        if s["sample_rate"] == "Model default":
            resample_sr = 0
        else:
            resample_sr = int(s["sample_rate"])

        self.log(f"Found {len(files)} file(s). Workers={s['workers']}, "
                 f"index_rate={s['index_rate']}, sr={'model' if resample_sr == 0 else resample_sr}, "
                 f"seed={s['seed']} ({'random/file' if s['seed'] == 0 else 'fixed'}"
                 f"{', per chain' if s['chained'] else ''}), "
                 f"f0={s['f0_method']}, pitch={s['pitch']}, fmt={s['export_format']}"
                 f"{', chained x%d' % s['chain_count'] if s['chained'] else ''}")
        self.log("NOTE: each worker loads the full model + F0 on the SAME GPU (VRAM x workers). "
                 "Warm reuse is ON: F0 weights + index load once per worker, so shards run faster than before.")

        # Shard file list round-robin
        n = min(s["workers"], len(files))
        shards = [files[i::n] for i in range(n)]
        tmpdir = tempfile.mkdtemp(prefix="rvc_batch_")
        filelists = []
        for i, shard in enumerate(shards):
            fp = os.path.join(tmpdir, f"shard_{i}.txt")
            with open(fp, "w", encoding="utf-8") as f:
                f.write("\n".join(shard))
            filelists.append(fp)

        self.progress["maximum"] = len(files)
        self.progress["value"] = 0
        self.stop_event.clear()
        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text=f"converting 0/{len(files)}")

        t = threading.Thread(target=self._run_workers, args=(s, filelists, resample_sr, len(files)), daemon=True)
        t.start()

    def _run_workers(self, s, filelists, resample_sr, total):
        self.procs = []
        threads = []
        done_counter = {"n": 0, "failed": 0}

        def pump(proc, wid):
            try:
                for line in iter(proc.stdout.readline, ""):
                    if not line:
                        break
                    line = line.rstrip()
                    self.log(f"[w{wid}] {line}")
                    if ("DONE:" in line or "FAILED:" in line or "SKIP" in line) and not self.stop_event.is_set():
                        done_counter["n"] += 1
                        if "FAILED:" in line:
                            done_counter["failed"] += 1
                        self.lbl_status.config(text=f"converting {done_counter['n']}/{total}")
            except Exception as e:
                self.log(f"[w{wid}] log-pump error: {e}")

        for wid, fl in enumerate(filelists):
            cmd = [s["env_python"], WORKER_SCRIPT,
                   "--model", s["model"],
                   "--index", s["index"],
                   "--filelist", fl,
                   "--output_folder", s["output_folder"],
                   "--index_rate", str(s["index_rate"]),
                   "--resample_sr", str(resample_sr),
                   "--seed", str(s["seed"]),
                   "--pitch", str(s["pitch"]),
                   "--f0_method", s["f0_method"],
                   "--export_format", s["export_format"],
                   "--chained_count", str(s["chain_count"] if s["chained"] else 0)]
            if s["overwrite"]:
                cmd.append("--overwrite")
            self.log(f"[w{wid}] launching: {len(open(fl, encoding='utf-8').read().splitlines())} file(s)")
            try:
                env = dict(os.environ)
                # Reduces "out of memory" from CUDA memory fragmentation when
                # RMVPE / Hubert / net_g allocate+free every file.
                if "PYTORCH_CUDA_ALLOC_CONF" not in env:
                    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, cwd=REPO_ROOT, env=env)
            except Exception as e:
                self.log(f"[w{wid}] FAILED to launch: {e}")
                continue
            self.procs.append(proc)
            th = threading.Thread(target=pump, args=(proc, wid), daemon=True)
            th.start()
            threads.append(th)

        for proc in self.procs:
            try:
                while proc.poll() is None:
                    if self.stop_event.is_set():
                        proc.terminate()
                        break
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            except Exception as e:
                self.log(f"wait error: {e}")

        for th in threads:
            th.join(timeout=2)

        if self.stop_event.is_set():
            self.log("Stopped by user.")
            self.lbl_status.config(text="stopped")
        else:
            nf = done_counter["failed"]
            self.log(f"All workers finished ({done_counter['n']}/{total} processed, {nf} FAILED). Output in: {s['output_folder']}")
            if nf:
                self.log("Tip: re-run with Workers=1 and Overwrite OFF to retry just the missing files.")
            self.lbl_status.config(text=f"done {done_counter['n']}/{total} ({nf} failed)")
        self.running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.procs = []

    def stop_batch(self):
        if not self.running:
            return
        self.stop_event.set()
        self.log("Stopping… terminating workers.")
        for p in self.procs:
            try:
                p.terminate()
            except Exception:
                pass

    def _on_close(self):
        if self.running:
            if not messagebox.askyesno("Quit?", "Batch is still running. Stop workers and quit?"):
                return
            self.stop_batch()
        self.destroy()


if __name__ == "__main__":
    app = BatchGUI()
    app.mainloop()
