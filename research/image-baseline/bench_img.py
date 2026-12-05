#!/usr/bin/env python3
"""Image baseline: off-the-shelf quantized builds of both reference image models on one Apple Silicon Mac.

Usage: bench_img.py CONFIG [CONFIG ...]     (`bench_img.py list` prints the configs)

Each config is one runtime x build, run from a cold file cache (purge) after the quiet gate:
  text-to-image: five requests at the model's default resolution and recommended steps. Request 1 is cold
    (the runtime starts and loads), requests 2-4 are warm with new prompts and seeds, request 5 repeats
    request 1's prompt and seed to test same-seed determinism.
  editing: three requests with one input image: cold, warm with another seed, then request 1 again.
bench.py's Monitor samples memory and the Responsive probes the whole time, and its kill-switch applies the
Responsive rule live. A second sampler adds each runtime process's physical footprint, which counts the
Metal and MLX buffers that RSS misses. Results carry no paths, usernames or hostnames.

Environment:
  MF_IMG_ROOT     scratch dir with the runtimes (sdcpp/, comfyui/, venv-*/); default ~/mf-bench/img
  MF_IMG_MODELS   downloaded builds (download.sh); default /Volumes/SSD1/sarto/img/models
  MF_OUT          results dir; default ./results next to this file
"""
import base64
import ctypes
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import psutil
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  the text baseline's Monitor, quiet gate and Responsive rule, unchanged

ROOT = Path(os.environ.get("MF_IMG_ROOT", Path.home() / "mf-bench" / "img"))
MODELS = Path(os.environ.get("MF_IMG_MODELS", "/Volumes/SSD1/sarto/img/models"))
OUT = Path(os.environ.get("MF_OUT", HERE / "results"))
SCRATCH = ROOT / "out"
PORT = bench.PORT = 8091
GiB = bench.GiB

# The quiet gate the recent research runs use (gate.py, run_inkling.py): normal pressure, 6 GiB available and no
# other runtime or download, held for 60 s. Other processes' CPU is recorded (memory.foreign_cores,
# foreign_procs_over_quarter_core) but neither holds a start nor stops a run: macOS's mediaanalysisd alone takes
# 1-3 cores in bursts on this Mac and stopped two smoke runs in a row.
bench.QUIET["available_gib_min"] = 6.0
bench.QUIET["busy_checks"] = 10 ** 9
bench.QUIET["cpu_percent_max"] = 100
_text_is_runtime = bench.is_runtime


def is_runtime(argv: list) -> bool:
    names = [os.path.basename(a) for a in argv[:3]]
    return (_text_is_runtime(argv) or any(n in ("sd-server", "sd-cli", "llama-mf-score", "llama-quantize") for n in names)
            or any(n.startswith("mflux-") for n in names)
            or any(n in ("convert_hf_to_gguf.py", "stream_convert.py", "mlx_score.py", "score_fit.py", "diffusers_worker.py") for n in names)
            or ("main.py" in names and "--listen" in argv))


bench.is_runtime = is_runtime


def clean(s: str) -> str:
    return bench.clean(s.replace(str(MODELS), "$MODELS").replace(str(ROOT), "$IMG_ROOT"))


# ---------------------------------------------------------------- workload

PROMPTS = [
    "A red fox sitting in a snowy pine forest at dawn, soft golden light through the trees, photorealistic, high detail",
    "A cozy bookshop interior with tall wooden shelves and a cat asleep on a stack of books, warm lamp light, watercolor style",
    "A neon sign reading \"OPEN LATE\" above a small ramen shop on a rainy city street at night, reflections on the wet asphalt",
    "Isometric illustration of a tiny island with a lighthouse, two sailboats and seagulls, clean vector style, pastel colors",
]
T2I = [(PROMPTS[0], 42), (PROMPTS[1], 43), (PROMPTS[2], 44), (PROMPTS[3], 45), (PROMPTS[0], 42)]
EDIT_PROMPT = "Change the season to autumn: replace the snow with fallen orange leaves and make the light warmer."
EDIT = [(EDIT_PROMPT, 42), (EDIT_PROMPT, 43), (EDIT_PROMPT, 42)]
EDIT_INPUT = HERE / "inputs" / "edit-input.png"  # FLUX.2 [klein] 4B output for PROMPTS[0] (klein-sdcpp-q8, seed 42)

# ---------------------------------------------------------------- builds

QWEN_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]  # model_index.json sample_sigmas + terminal
KLEIN = {"source": "black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294",
         "width": 1024, "height": 1024, "steps": 4, "cfg": 1.0, "planned_s": 900}
QWEN = {"source": "Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b",
        "width": 1024, "height": 1024, "steps": 8, "cfg": 1.0, "sigmas": QWEN_SIGMAS, "planned_s": 1800}


def f(repo, rev, path):
    return {"repo": repo, "revision": rev, "file": path}


K_DIT = lambda q: f("unsloth/FLUX.2-klein-4B-GGUF", "a09d5bb51ac4000ccd9643d10e9db3ed14200508", f"flux-2-klein-4b-{q}.gguf")
K_TE = lambda q: f("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120", f"Qwen3-4B-{q}.gguf")
K_VAE = f("Comfy-Org/flux2-klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965", "split_files/vae/flux2-vae.safetensors")
K_SRC = f("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294", "")
Q_DIT = lambda q: f("unsloth/Qwen-Image-2.1-Turbo-GGUF", "bd53e520a64472adaff780da0b2f2d7eb1605e30", f"qwen-image-2.1-turbo-{q}.gguf")
Q_TE = f("Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96", "Qwen3VL-8B-Instruct-Q4_K_M.gguf")
Q_VISION = f("Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96", "mmproj-Qwen3VL-8B-Instruct-F16.gguf")
Q_TE_W4A8 = f("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b", "text_encoders/qwen3vl_8b_w4a8.safetensors")
Q_VAE = f("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b", "vae/qwen_image_2.1_vae_bf16.safetensors")
Q_SRC = f("Qwen/Qwen-Image-2.1-Turbo", "fc13ba1986fcb905854dc8de2f52eee395f49b5b", "")
MF = lambda repo, rev: f(repo, rev, "")

CONFIGS = {
    "klein-sdcpp-q8": dict(model=KLEIN, runtime="sdcpp", parts={"diffusion": K_DIT("Q8_0"), "te": K_TE("Q8_0"), "vae": K_VAE}),
    "klein-sdcpp-q4": dict(model=KLEIN, runtime="sdcpp", parts={"diffusion": K_DIT("Q4_K_M"), "te": K_TE("Q4_K_M"), "vae": K_VAE}),
    # sd.cpp's default decodes the VAE in one piece (a 6.5 GiB Metal buffer for klein at 1024²); --vae-tiling is
    # its documented low-memory switch.
    "klein-sdcpp-q8-vaetile": dict(model=KLEIN, runtime="sdcpp", args=["--vae-tiling"],
                                   parts={"diffusion": K_DIT("Q8_0"), "te": K_TE("Q8_0"), "vae": K_VAE}),
    "klein-mflux-q8": dict(model=KLEIN, runtime="mflux", base="flux2-klein-4b",
                           parts={"pipeline": MF("mflux-community/flux2-klein-4b-mflux-q8", "755dc213d6767d4a4eae9291dd3f6e829454177e")}),
    "klein-mflux-q4": dict(model=KLEIN, runtime="mflux", base="flux2-klein-4b",
                           parts={"pipeline": MF("mflux-community/flux2-klein-4b-mflux-q4", "794cd159538149ad9830848508c31f0ea7088e58")}),
    "klein-comfy-q8": dict(model=KLEIN, runtime="comfy", parts={"diffusion": K_DIT("Q8_0"), "te": K_TE("Q8_0"), "vae": K_VAE}),
    "klein-diffusers-bf16": dict(model=KLEIN, runtime="diffusers", parts={"pipeline": K_SRC}),
    "qwen-sdcpp-q8": dict(model=QWEN, runtime="sdcpp", parts={"diffusion": Q_DIT("Q8_0"), "te": Q_TE, "vae": Q_VAE}),
    "qwen-sdcpp-q4": dict(model=QWEN, runtime="sdcpp", parts={"diffusion": Q_DIT("Q4_K_M"), "te": Q_TE, "vae": Q_VAE}),
    "qwen-sdcpp-q8-vaetile": dict(model=QWEN, runtime="sdcpp", args=["--vae-tiling"],
                                  parts={"diffusion": Q_DIT("Q8_0"), "te": Q_TE, "vae": Q_VAE}),
    "qwen-mflux-4bit": dict(model=QWEN, runtime="mflux", base="qwen-image-2.1-turbo",
                            parts={"pipeline": MF("OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit", "972ad82377ce1190b64256d35966108c500075df")}),
    "qwen-mflux-8bit": dict(model=QWEN, runtime="mflux", base="qwen-image-2.1-turbo",
                            parts={"pipeline": MF("OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit", "b03f3e21956b3f492f59f16299ec901c237bbc4e")}),
    "qwen-comfy-q8": dict(model=QWEN, runtime="comfy", parts={"diffusion": Q_DIT("Q8_0"), "te": Q_TE_W4A8, "vae": Q_VAE}),
    "qwen-diffusers-int8": dict(model=QWEN, runtime="diffusers", parts={"pipeline": Q_SRC}),
}
# Editing runs: the same builds with one input image. Qwen's editing reads the image through the Qwen3-VL vision
# tower: sd.cpp loads it from the mmproj GGUF; the Comfy run already uses ComfyUI's own w4a8 text encoder, which
# includes the vision tower (the Qwen3-VL GGUF text encoder from ComfyUI-GGUF cannot serve Qwen-Image-2.1 at all:
# it emits the legacy 3-layer 12288-wide embeddings, and the first sampler node fails on the 4096-wide norm).
for _n, _c in list(CONFIGS.items()):
    _e = {**_c, "edit": True, "parts": dict(_c["parts"])}
    if _n.startswith("qwen-sdcpp"):
        _e["parts"]["vision"] = Q_VISION
    if _n == "qwen-comfy-q8":
        _e["parts"]["te"] = Q_TE_W4A8
    CONFIGS[f"{_n}-edit"] = _e

# "Can Qwen-Image-2.1-Turbo run Responsive on stable-diffusion.cpp on the M4 16 GB, with a per-component mix chosen
# by hand and the memory check fixed?": per-component mixes on a locally patched sd.cpp (MF_SDCPP, MF_SDCPP_BIN).
# Each mix is a text-to-image config and an editing one ("-edit", which adds the vision tower).
Q_TE_Q3 = f("unsloth/Qwen3-VL-8B-Instruct-GGUF", "b93a7ee713758252c555be4210c00540df954dc2", "Qwen3-VL-8B-Instruct-Q3_K_M.gguf")
Q_VISION_Q8 = f("Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf")
# Qwen's untiled VAE decode at 1024² asks for an 8.8 GB Metal buffer, which never fits beside anything else: sd.cpp
# fails it and retries tiled. Every mix past the baseline-equivalent "q8" therefore tiles from the start.
TE_DISK = ["--mmap", "--params-backend", "te=disk", "--vae-tiling"]
ALL_DISK = ["--mmap", "--params-backend", "disk", "--vae-tiling"]
MIXES = {
    "q8": dict(dit="Q8_0"),
    "q8-tedisk": dict(dit="Q8_0", args=TE_DISK),
    "q8-disk": dict(dit="Q8_0", args=ALL_DISK),
    "q8-tecpu-disk": dict(dit="Q8_0", args=["--backend", "te=cpu", *ALL_DISK]),
    "q6-tedisk": dict(dit="Q6_K", args=TE_DISK),
    "q6-disk": dict(dit="Q6_K", args=ALL_DISK),
    "q5-tedisk": dict(dit="Q5_K_M", args=TE_DISK),
    "q4-tedisk": dict(dit="Q4_K_M", args=TE_DISK),
    "q4-disk": dict(dit="Q4_K_M", args=ALL_DISK),
    "q8-te3-disk": dict(dit="Q8_0", te=Q_TE_Q3, args=ALL_DISK),
    "q4-te3-tedisk": dict(dit="Q4_K_M", te=Q_TE_Q3, args=TE_DISK),
    # Editing: the reference image's 4096 condition tokens make Qwen's prefix cache about 2 GiB (FP16) on top of a
    # 2-4 GB denoiser workspace; "-nopc" turns the cache off.
    "q8-disk-nopc": dict(dit="Q8_0", args=[*ALL_DISK, "--model-args", "qwen_image_2_1_prefix_cache=false"]),
    "q4-disk-nopc": dict(dit="Q4_K_M", args=[*ALL_DISK, "--model-args", "qwen_image_2_1_prefix_cache=false"]),
}
for _n, _m in MIXES.items():
    _c = dict(model=QWEN, runtime="sdcpp", args=_m.get("args", []),
              parts={"diffusion": Q_DIT(_m["dit"]), "te": _m.get("te", Q_TE), "vae": Q_VAE})
    CONFIGS[f"m58-{_n}"] = _c
    for _v, _part in (("", Q_VISION), ("-v8", Q_VISION_Q8)):
        CONFIGS[f"m58-{_n}-edit{_v}"] = {**_c, "edit": True, "parts": {**_c["parts"], "vision": _part}}


def local(part: dict) -> Path:
    return MODELS / part["repo"] / part["file"] if part["file"] else MODELS / part["repo"]


# ---------------------------------------------------------------- build description

def gguf_summary(path: Path) -> dict:
    from gguf import GGUFReader  # header and tensor table only; data stays memory-mapped and unread
    r = GGUFReader(str(path))
    types, n = {}, 0
    for t in r.tensors:
        name = t.tensor_type.name
        types[name] = types.get(name, 0) + int(t.n_bytes)
        n += int(t.n_elements)
    arch = r.fields.get("general.architecture")
    return {"params_b": round(n / 1e9, 3), "bytes_by_type_gb": {k: round(v / 1e9, 2) for k, v in sorted(types.items(), key=lambda kv: -kv[1])},
            "architecture": bytes(arch.parts[-1]).decode() if arch else None}


def safetensors_summary(paths: list) -> dict:
    types, n = {}, 0
    for p in paths:
        with open(p, "rb") as fh:
            hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            size = v["data_offsets"][1] - v["data_offsets"][0]
            types[v["dtype"]] = types.get(v["dtype"], 0) + size
            n += 1
    return {"tensors": n, "bytes_by_dtype_gb": {k: round(v / 1e9, 2) for k, v in sorted(types.items(), key=lambda kv: -kv[1])}}


def describe(cfg: dict) -> dict:
    out = {}
    for role, part in cfg["parts"].items():
        p = local(part)
        src = {k: part[k] for k in ("repo", "revision", "file") if part[k]}
        if p.is_file():
            d = {**src, "bytes": p.stat().st_size}
            d |= gguf_summary(p) if p.suffix == ".gguf" else safetensors_summary([p])
            out[role] = d
        else:  # a pipeline folder: one entry per component folder
            comps = {}
            for sub in sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith(".")):
                files = sorted(x for x in sub.glob("*.safetensors") if not x.name.startswith("._"))  # exFAT AppleDouble
                if files:
                    comps[sub.name] = {"bytes": sum(x.stat().st_size for x in files)} | safetensors_summary(files)
            out[role] = {**src, "components": comps}
    return out


# ---------------------------------------------------------------- footprint sampling

class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten", "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background",
        "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive",
        "billed_system_time", "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions",
        "cycles", "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time")]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def rusage(pid: int):
    ri = _RusageV4()
    return ri if _libproc.proc_pid_rusage(pid, 4, ctypes.byref(ri)) == 0 else None


class Footprint:
    """Physical footprint of the runtime's process tree every 0.5 s, by phase, plus each process's lifetime maximum."""

    def __init__(self, mon):
        self.mon, self.samples, self.max_by_pid, self._stop = mon, [], {}, threading.Event()

    def _pids(self):
        pids = set()
        for pid in self.mon.pids_fn():
            try:
                p = psutil.Process(pid)
                pids |= {pid} | {c.pid for c in p.children(recursive=True)}
            except psutil.NoSuchProcess:
                pass
        return pids

    def _run(self):
        while not self._stop.is_set():
            tot = 0
            for pid in self._pids():
                ri = rusage(pid)
                if ri:
                    tot += ri.phys_footprint
                    self.max_by_pid[pid] = max(self.max_by_pid.get(pid, 0), ri.lifetime_max_phys_footprint)
            self.samples.append((round(time.time() - self.mon.t0, 2), self.mon.phase, tot))
            self._stop.wait(0.5)

    def __enter__(self):
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join(timeout=5)

    def summary(self) -> dict:
        by_phase = {}
        for _, ph, b in self.samples:
            by_phase[ph] = max(by_phase.get(ph, 0), b)
        return {"peak_footprint_gib": round(max((b for *_, b in self.samples), default=0) / GiB, 2),
                "peak_footprint_by_phase_gib": {k: round(v / GiB, 2) for k, v in by_phase.items()},
                "max_lifetime_footprint_one_process_gib": round(max(self.max_by_pid.values(), default=0) / GiB, 2)}


def phase_memory(samples: list) -> dict:
    """Per phase: peak system swap used, compressor and wired, and the worst pressure level."""
    out = {}
    for s in samples:
        d = out.setdefault(s["phase"], {"swap_used_gib": 0, "compressor_gib": 0, "wired_gib": 0, "max_pressure": 0})
        d["swap_used_gib"] = max(d["swap_used_gib"], round(s["swap_used"] / GiB, 2))
        d["compressor_gib"] = max(d["compressor_gib"], round(s["compressor"] / GiB, 2))
        d["wired_gib"] = max(d["wired_gib"], round(s["wired"] / GiB, 2))
        d["max_pressure"] = max(d["max_pressure"], s["pressure"])
    return out


# ---------------------------------------------------------------- images

def pixel_hash(img: Image.Image) -> str:
    h = hashlib.sha256(f"{img.mode}{img.size}".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def image_diff(a: Path, b: Path) -> dict:
    import numpy as np
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    if x.shape != y.shape:
        return {"same_shape": False}
    d = np.abs(x - y)
    mse = float((d.astype(np.float64) ** 2).mean())
    return {"same_shape": True, "max_abs": int(d.max()), "mean_abs": round(float(d.mean()), 4),
            "pixels_differing_share": round(float((d.max(axis=2) > 0).mean()), 4),
            "psnr_db": round(10 * np.log10(255 ** 2 / mse), 2) if mse else None}


def b64png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------- runtimes

def wait_http(url: str, proc, timeout: float) -> float:
    t = time.perf_counter()
    while time.perf_counter() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"runtime exited with code {proc.returncode} while loading")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return time.perf_counter() - t
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError(url)


def git_rev(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def pip_versions(venv: Path, names: list) -> dict:
    out = subprocess.run([str(venv / "bin" / "python"), "-c",
                          "import importlib.metadata as m, json, sys\n"
                          "v = {}\n"
                          "for n in sys.argv[1:]:\n"
                          "    try: v[n] = m.version(n)\n"
                          "    except m.PackageNotFoundError: pass\n"
                          "print(json.dumps(v))", *names], capture_output=True, text=True).stdout
    return json.loads(out or "{}")


class SdCpp:
    """stable-diffusion.cpp's sd-server with the build on its command line; native async job API.
    MF_SDCPP picks the source tree (default $IMG_ROOT/sdcpp), MF_SDCPP_BIN the sd-server binary (default its
    build/bin/sd-server) and MF_SDCPP_PATCH the local patch that binary was built with, recorded in the result."""
    name = "stable-diffusion.cpp"
    DIR = Path(os.environ.get("MF_SDCPP", ROOT / "sdcpp"))
    BIN = Path(os.environ.get("MF_SDCPP_BIN", DIR / "build" / "bin" / "sd-server"))
    FLAG = {"diffusion": "--diffusion-model", "te": "--llm", "vae": "--vae", "vision": "--llm_vision"}

    def __init__(self, cfg, log):
        self.cfg, self.log, self.proc = cfg, log, None

    def version(self):
        patch = os.environ.get("MF_SDCPP_PATCH")
        return {"commit": git_rev(self.DIR), "ggml_commit": git_rev(self.DIR / "ggml"),
                "local_patch": Path(patch).read_text() if patch else None,
                "binary_sha256": hashlib.sha256(self.BIN.read_bytes()).hexdigest()}

    def pids(self):
        return [self.proc.pid] if self.proc and self.proc.poll() is None else []

    def start(self) -> float:
        bench.port_free()
        args = [str(self.BIN), "--listen-port", str(PORT), "-v"]
        for role, part in self.cfg["parts"].items():
            args += [self.FLAG[role], str(local(part))]
        args += self.cfg.get("args", [])
        self.cmdline = clean(" ".join(args[1:]))
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT)
        return wait_http(f"http://127.0.0.1:{PORT}/sdcpp/v1/capabilities", self.proc, 600)

    def generate(self, prompt, seed, image, out: Path) -> dict:
        m = self.cfg["model"]
        sp = {"sample_method": "euler", "sample_steps": m["steps"], "guidance": {"txt_cfg": m["cfg"]}}
        if m.get("sigmas"):
            sp["custom_sigmas"] = m["sigmas"]
        body = {"prompt": prompt, "negative_prompt": "", "width": m["width"], "height": m["height"], "seed": seed,
                "batch_count": 1, "embed_image_metadata": False, "sample_params": sp,
                "ref_images": [b64png(image)] if image else []}
        r = requests.post(f"http://127.0.0.1:{PORT}/sdcpp/v1/img_gen", json=body, timeout=30)
        r.raise_for_status()
        job = r.json()["id"]
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"sd-server exited with code {self.proc.returncode}")
            j = requests.get(f"http://127.0.0.1:{PORT}/sdcpp/v1/jobs/{job}", timeout=30).json()
            if j["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.2)
        if j["status"] != "completed":
            raise RuntimeError(f"job {j['status']}: {j.get('error')}")
        out.write_bytes(base64.b64decode(j["result"]["images"][0]["b64_json"]))
        return {"server_ms": j["completed"] - j["started"]}

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class MFlux:
    """mflux's own CLI, one process per image as the CLI is used: it has no server. The text encoder is freed
    after encoding (single-seed run), so every request loads the pipeline again, from the file cache if it fits."""
    name = "mflux"
    VENV = ROOT / "venv-mflux"

    def __init__(self, cfg, log):
        self.cfg, self.log, self.proc = cfg, log, None
        self.cmdline = None

    def version(self):
        return {"commit": git_rev(ROOT / "mflux"), **pip_versions(self.VENV, ["mflux", "mlx", "mlx-metal"])}

    def pids(self):
        return [self.proc.pid] if self.proc and self.proc.poll() is None else []

    def start(self) -> float:
        return 0.0

    def generate(self, prompt, seed, image, out: Path) -> dict:
        m, qwen = self.cfg["model"], self.cfg["base"].startswith("qwen")
        exe = ("mflux-generate-qwen-2.1-edit" if image else "mflux-generate-qwen-2.1") if qwen else \
              ("mflux-generate-flux2-edit" if image else "mflux-generate-flux2")
        args = [str(self.VENV / "bin" / exe), "--model", str(local(self.cfg["parts"]["pipeline"])), "--base-model", self.cfg["base"],
                "--prompt", prompt, "--seed", str(seed), "--width", str(m["width"]), "--height", str(m["height"]),
                "--steps", str(m["steps"]), "--output", str(out)]
        if image:
            args += ["--image-paths", str(image)]
        self.cmdline = clean(" ".join(args[1:]))
        print(f"### mflux request seed={seed}", file=self.log, flush=True)
        t = time.perf_counter()
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT)
        rc = self.proc.wait()
        if rc != 0 or not out.exists():
            raise RuntimeError(f"{exe} exited with code {rc}")
        return {"process_s": round(time.perf_counter() - t, 2)}

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


def comfy_graph(cfg: dict, prompt: str, seed: int, image: str | None, prefix: str) -> dict:
    """ComfyUI API-format graph, as in ComfyUI's own templates (image_flux2_klein_*_4b_distilled,
    image_qwen_image_2_1_turbo_*) with the GGUF loaders in place of UNETLoader/CLIPLoader."""
    m, p = cfg["model"], cfg["parts"]
    qwen = m is QWEN
    g = {"unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["diffusion"]["file"]}},
         "vae": {"class_type": "VAELoader", "inputs": {"vae_name": Path(p["vae"]["file"]).name}},
         "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
         "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
         "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sca", 0], "vae": ["vae", 0]}},
         "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": prefix}}}
    te = p["te"]["file"]
    if te.endswith(".gguf"):
        g["clip"] = {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": te, "type": "qwen_image" if qwen else "flux2"}}
    else:
        g["clip"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": Path(te).name, "type": "qwen_image", "device": "default"}}
    if image:
        g["load"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    if qwen:
        enc = {"clip": ["clip", 0], "prompt": prompt, "negative_prompt": "", "resolution": 1024}
        if image:
            enc |= {"vae": ["vae", 0], "images.image_1": ["load", 0]}
        g["enc"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc}
        g["cache"] = {"class_type": "QwenImage21Cache", "inputs": {"model": ["unet", 0], "device": "auto", "dtype": "default"}}
        g["guider"] = {"class_type": "CFGGuider", "inputs": {"model": ["cache", 0], "positive": ["enc", 0], "negative": ["enc", 1], "cfg": m["cfg"]}}
        g["sigmas"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": ", ".join(str(s) for s in m["sigmas"])}}
        latent = ["enc", 2] if image else ["empty", 0]
        if not image:
            g["empty"] = {"class_type": "EmptyLatentImage", "inputs": {"width": m["width"], "height": m["height"], "batch_size": 1}}
    else:
        g["enc"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}}
        g["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["enc", 0]}}
        pos, neg = ["enc", 0], ["neg", 0]
        if image:
            g["scale"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["load", 0], "upscale_method": "nearest-exact", "megapixels": 1.0, "resolution_steps": 1}}
            g["venc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["vae", 0]}}
            g["refp"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": ["venc", 0]}}
            g["refn"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg, "latent": ["venc", 0]}}
            pos, neg = ["refp", 0], ["refn", 0]
        g["guider"] = {"class_type": "CFGGuider", "inputs": {"model": ["unet", 0], "positive": pos, "negative": neg, "cfg": m["cfg"]}}
        g["sigmas"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": m["steps"], "width": m["width"], "height": m["height"]}}
        g["empty"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": m["width"], "height": m["height"], "batch_size": 1}}
        latent = ["empty", 0]
    g["sca"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                                                                  "sigmas": ["sigmas", 0], "latent_image": latent}}
    return g


class Comfy:
    """ComfyUI server with default settings and ComfyUI-GGUF, driven through /prompt as its own templates wire it."""
    name = "ComfyUI"
    DIR = ROOT / "comfyui"
    VENV = ROOT / "venv-comfy"

    def __init__(self, cfg, log):
        self.cfg, self.log, self.proc, self.n = cfg, log, None, 0
        self.client = uuid.uuid4().hex

    def version(self):
        return {"commit": git_rev(self.DIR), "comfyui_gguf_commit": git_rev(self.DIR / "custom_nodes" / "ComfyUI-GGUF"),
                **pip_versions(self.VENV, ["torch", "comfy-aimdo", "comfy-kitchen", "gguf"])}

    def pids(self):
        return [self.proc.pid] if self.proc and self.proc.poll() is None else []

    def _link_models(self):
        dirs = {"diffusion": "unet", "te": "text_encoders", "vae": "vae"}
        for role, part in self.cfg["parts"].items():
            d = self.DIR / "models" / dirs[role]
            dst = d / (part["file"] if role != "vae" and part["file"].endswith(".gguf") else Path(part["file"]).name)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(local(part))

    def start(self) -> float:
        bench.port_free()
        self._link_models()
        if self.cfg.get("edit"):
            shutil.copy(EDIT_INPUT, self.DIR / "input" / EDIT_INPUT.name)
        args = [str(self.VENV / "bin" / "python"), "main.py", "--listen", "127.0.0.1", "--port", str(PORT), "--disable-auto-launch"]
        self.cmdline = clean(" ".join(args[1:]))
        self.proc = subprocess.Popen(args, cwd=self.DIR, stdout=self.log, stderr=subprocess.STDOUT)
        return wait_http(f"http://127.0.0.1:{PORT}/system_stats", self.proc, 600)

    def generate(self, prompt, seed, image, out: Path) -> dict:
        self.n += 1
        if self.n > 1 and (prompt, seed) == self.first:
            # ComfyUI would return its cached outputs for an identical graph: free its caches first, which
            # drops the loaded node outputs too, so this repeat also reloads the models (from the file cache).
            requests.post(f"http://127.0.0.1:{PORT}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
            time.sleep(2)
        self.first = getattr(self, "first", (prompt, seed))
        prefix = f"mf-{self.client[:8]}-{self.n}"
        g = comfy_graph(self.cfg, prompt, seed, EDIT_INPUT.name if image else None, prefix)
        r = requests.post(f"http://127.0.0.1:{PORT}/prompt", json={"prompt": g, "client_id": self.client}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"/prompt {r.status_code}: {r.text[:2000]}")
        pid = r.json()["prompt_id"]
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited with code {self.proc.returncode}")
            h = requests.get(f"http://127.0.0.1:{PORT}/history/{pid}", timeout=30).json()
            if pid in h and h[pid].get("status", {}).get("completed") is not None:
                if h[pid]["status"].get("status_str") == "success" or h[pid].get("outputs"):
                    break
                raise RuntimeError(f"prompt failed: {json.dumps(h[pid]['status'])[:2000]}")
            time.sleep(0.2)
        img = h[pid]["outputs"]["save"]["images"][0]
        shutil.move(self.DIR / "output" / img.get("subfolder", "") / img["filename"], out)
        msgs = h[pid]["status"].get("messages", [])
        ts = {m[0]: m[1].get("timestamp") for m in msgs if isinstance(m, list) and len(m) == 2}
        return {"server_ms": (ts["execution_success"] - ts["execution_start"]) if "execution_success" in ts and "execution_start" in ts else None}

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Diffusers:
    """diffusers on MPS in a worker process (diffusers_worker.py), one component resident at a time."""
    name = "diffusers"
    VENV = ROOT / "venv-diffusers"

    def __init__(self, cfg, log):
        self.cfg, self.log, self.proc = cfg, log, None

    def version(self):
        return {"commit": git_rev(ROOT / "diffusers"), **pip_versions(self.VENV, ["diffusers", "torch", "transformers", "gguf", "optimum-quanto", "accelerate"])}

    def pids(self):
        return [self.proc.pid] if self.proc and self.proc.poll() is None else []

    def start(self) -> float:
        spec = {"model": "qwen" if self.cfg["model"] is QWEN else "klein", "pipeline": str(local(self.cfg["parts"]["pipeline"])),
                "quantize_at_load": "optimum-quanto int8: text encoder, denoiser" if self.cfg["model"] is QWEN else None,
                **{k: self.cfg["model"][k] for k in ("width", "height", "steps", "cfg")}}
        args = [str(self.VENV / "bin" / "python"), "-u", str(HERE / "diffusers_worker.py"), json.dumps(spec)]
        self.cmdline = clean(" ".join(args[1:]))
        t = time.perf_counter()
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self._read()  # "ready": imports done; components load on the first request
        return time.perf_counter() - t

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"diffusers worker exited with code {self.proc.wait()}")
        msg = json.loads(line)
        if msg.get("error"):
            raise RuntimeError(msg["error"])
        return msg

    def generate(self, prompt, seed, image, out: Path) -> dict:
        self.proc.stdin.write(json.dumps({"prompt": prompt, "seed": seed, "image": str(image) if image else None, "out": str(out)}) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


RUNTIMES = {"sdcpp": SdCpp, "mflux": MFlux, "comfy": Comfy, "diffusers": Diffusers}


# ---------------------------------------------------------------- one config

def run(name: str) -> dict:
    cfg = CONFIGS[name]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    work = SCRATCH / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log_path = OUT / f"{name}.log"
    requests_ = (EDIT if cfg.get("edit") else T2I)[: int(os.environ["MF_SMOKE"]) if os.environ.get("MF_SMOKE") else None]
    bench.PLANNED_S = cfg["model"]["planned_s"]
    with open(log_path, "w") as log:
        rt = RUNTIMES[cfg["runtime"]](cfg, log)
        res = {"config": name, "runtime": rt.name, "runtime_version": rt.version(), "source_model": cfg["model"]["source"],
               "task": "edit" if cfg.get("edit") else "text-to-image", "build": describe(cfg),
               "settings": {k: cfg["model"][k] for k in ("width", "height", "steps", "cfg", "sigmas") if k in cfg["model"]},
               "requests": [{"prompt": p, "seed": s} for p, s in requests_],
               "edit_input": EDIT_INPUT.name if cfg.get("edit") else None,
               "iogpu_wired_limit_mb": bench.sysctl_int("iogpu.wired_limit_mb"), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "responsive_criteria": {**bench.RESPONSIVE, "planned_s": bench.PLANNED_S}, "quiet_criteria": bench.QUIET}
        subprocess.run(["sudo", "-n", "/usr/sbin/purge"], check=True)  # cold file cache: request 1 is a cold load
        # MF_SMOKE=N: harness check with the first N requests and no quiet gate or kill-switch; its results are not
        # evidence and go to a scratch MF_OUT.
        res["start_gate"] = "skipped: smoke run" if os.environ.get("MF_SMOKE") else bench.start_gate()
        baseline = bench.snapshot()
        images = []
        with bench.Monitor() as mon, Footprint(mon) as fp:
            mon.pids_fn = rt.pids
            try:
                mon.phase = "load"
                t0 = time.perf_counter()
                res["load_s"] = round(rt.start(), 2)
                res["cmdline"] = getattr(rt, "cmdline", None)
                for i, (prompt, seed) in enumerate(requests_, 1):
                    mon.phase = f"req{i}"
                    out = work / f"{i}.png"
                    t = time.perf_counter()
                    extra = rt.generate(prompt, seed, EDIT_INPUT if cfg.get("edit") else None, out)
                    dt = time.perf_counter() - t
                    img = Image.open(out)
                    images.append({"i": i, "seconds": round(dt, 2), "since_start_s": round(time.perf_counter() - t0, 2),
                                   "size": list(img.size), "pixel_sha256": pixel_hash(img), **(extra or {})})
                    if cfg.get("runtime") == "mflux" and rt.cmdline:
                        res["cmdline"] = rt.cmdline
            except Exception as e:  # a failure is a result too
                res["error"] = clean(f"{type(e).__name__}: {e}")
            finally:
                mon.phase = "unload"
                try:
                    rt.stop()
                except Exception as e:
                    res["stop_error"] = clean(str(e))
                time.sleep(3)
        res["images"] = images
        res["memory"] = mon.summary(baseline) | fp.summary()
        res["memory_by_phase"] = phase_memory(mon.samples)
        res["contaminated"] = mon.contaminated
        res["aborted"] = mon.tripped
        res["responsive"] = bench.responsive(res["memory"], mon.tripped)
        n_warm = 2 if cfg.get("edit") else 4
        if len(images) >= 1:
            res["cold_s"] = round(res["load_s"] + images[0]["seconds"], 2)  # runtime start to first image
        warm = [x["seconds"] for x in images[1:n_warm]]
        if warm:
            res["warm_s_mean"] = round(statistics.mean(warm), 2)
            res["images_per_hour_warm"] = round(3600 / res["warm_s_mean"], 1)
        if len(images) == len(requests_):
            res["run_s"] = images[-1]["since_start_s"]
            res["images_per_hour_run"] = round(3600 * len(images) / res["run_s"], 1)  # the whole run, cold load included
            last = len(images)
            res["same_seed_identical"] = images[0]["pixel_sha256"] == images[-1]["pixel_sha256"]
            if not res["same_seed_identical"]:
                res["same_seed_diff"] = image_diff(work / "1.png", work / f"{last}.png")
        if images:
            Image.open(work / "1.png").convert("RGB").save(OUT / "images" / f"{name}.jpg", quality=92)
    res["log_excerpt"] = [clean(l) for l in log_path.read_text(errors="ignore").splitlines()
                          if any(k in l.lower() for k in ("error", "warn", "offload", "loaded", "unload", "memory", "vram", "fit", "budget", "segment", "params", "took", "completed in", "executed in"))][:150]
    log_path.write_text("\n".join(clean(l) for l in log_path.read_text(errors="ignore").splitlines()
                                  if "ggml_metal_library_compile_pipeline" not in l) + "\n")
    res["machine"] = {"chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                      "mem_gib": round(psutil.virtual_memory().total / GiB), "macos": platform.mac_ver()[0]}
    out_dir = OUT / "contaminated" if mon.contaminated else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f".{int(time.time())}" if mon.contaminated else ""
    if mon.contaminated:
        log_path.rename(out_dir / f"{name}{stamp}.log")
    (out_dir / f"{name}{stamp}.json").write_text(json.dumps(res, indent=2))
    (out_dir / f"{name}{stamp}.samples.json").write_text(json.dumps({"samples": mon.samples, "footprint": fp.samples}, separators=(",", ":")))
    return res


def measured(n: str) -> dict:
    for attempt in range(bench.QUIET["retries"] + 1):
        r = run(n)
        if not r.get("contaminated"):
            break
        print(json.dumps({"config": n, "contaminated": r["contaminated"], "retry": attempt < bench.QUIET["retries"]}), flush=True)
    return r


def is_stall(r: dict) -> bool:
    """A Stall ("Does one >= 500 ms pause with memory pressure never critical fail Responsive, or is the run
    retried?", map ticket 32): the kill-switch fired on a hang and pressure never reached critical."""
    return bool(r.get("aborted")) and "pressure" not in r["aborted"] and r["memory"]["max_pressure_level"] < 4


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["list"]:
        print("\n".join(CONFIGS))
        sys.exit()
    if os.environ.get("MF_SMOKE"):
        bench.Monitor._kill = lambda self: None  # smoke runs record a trip but keep going
    for n in args:
        r = measured(n)
        if is_stall(r):  # runs once more; the candidate passes only if this second run has no hang
            for ext in ("json", "samples.json", "log"):
                (OUT / f"{n}.{ext}").rename(OUT / f"{n}.stall1.{ext}")
            print(json.dumps({"config": n, "stall": r["aborted"], "retry": True}), flush=True)
            r = measured(n)
            r["stall_retry_of"] = f"{n}.stall1.json"
            (OUT / f"{n}.json").write_text(json.dumps(r, indent=2))
        brief = {k: r.get(k) for k in ("config", "load_s", "cold_s", "warm_s_mean", "images_per_hour_warm", "images_per_hour_run",
                                       "same_seed_identical", "responsive", "aborted", "error")}
        brief |= {k: r["memory"].get(k) for k in ("peak_footprint_gib", "peak_proc_rss_gib", "peak_swap_used_gib", "swapouts_gib", "pressure")}
        brief["seconds"] = [x["seconds"] for x in r.get("images", [])]
        print(json.dumps(brief), flush=True)
