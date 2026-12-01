#!/usr/bin/env python3
"""diffusers on MPS, one component resident at a time, as a request/response worker for bench_img.py.

argv[1]: JSON spec {model: klein|qwen, pipeline: Source repo dir,
width, height, steps, cfg}. Requests on stdin, one JSON per line {prompt, seed, image, out}; one JSON reply per
line on stdout. Logs go to stderr.

Neither Source pipeline fits 16 GB with its text encoder and denoiser both resident (FLUX.2 [klein] 4B: 8.0 + 7.8 GB
at BF16; Qwen-Image-2.1-Turbo: an 8.8 B text encoder), so each request runs the documented low-memory order:
load the text encoder, encode, free it; load the denoiser and VAE, denoise and decode (tiled), free them. Qwen's text
encoder and denoiser are quantized to int8 with optimum-quanto at load: no int8 build is published for diffusers, and
diffusers' GGUF loader can't run unsloth's Qwen GGUF (it keeps BF16 norm weights as raw bytes). Initial noise comes
from a CPU generator.
"""
import gc
import json
import sys
import time

import torch

spec = json.loads(sys.argv[1])
DEV, DT = "mps", torch.bfloat16
QWEN = spec["model"] == "qwen"

from PIL import Image  # noqa: E402
import diffusers  # noqa: E402

if QWEN:
    from diffusers import QwenImage21Pipeline as Pipe, QwenImage21Transformer2DModel as DiT, AutoencoderKLQwenImage21 as VAE
else:
    from diffusers import Flux2KleinPipeline as Pipe, Flux2Transformer2DModel as DiT, AutoencoderKLFlux2 as VAE


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def free():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def mps_gib():
    return round(torch.mps.driver_allocated_memory() / 2**30, 2)


def load_text_stage():
    kw = {}
    if QWEN:
        from transformers import QuantoConfig, Qwen3VLForConditionalGeneration
        te = Qwen3VLForConditionalGeneration.from_pretrained(spec["pipeline"], subfolder="text_encoder", torch_dtype=DT,
                                                             quantization_config=QuantoConfig(weights="int8"))
        kw["text_encoder"] = te
    return Pipe.from_pretrained(spec["pipeline"], transformer=None, vae=None, torch_dtype=DT, **kw).to(DEV)


def load_image_stage(pipe):
    kw = {}
    if QWEN:
        from diffusers import QuantoConfig
        kw["quantization_config"] = QuantoConfig(weights_dtype="int8")
    dit = DiT.from_pretrained(spec["pipeline"], subfolder="transformer", torch_dtype=DT, **kw)
    pipe.transformer = dit.to(DEV)
    pipe.vae = VAE.from_pretrained(spec["pipeline"], subfolder="vae", torch_dtype=DT).to(DEV)
    # Tiled decode: a whole-image decode at 1024² needs ~6.5 GiB more, which does not fit next to the denoiser.
    pipe.vae.enable_tiling()
    if not QWEN:  # the FLUX.2 VAE only tiles images larger than its 1024 px sample_size; tile at 512 px
        pipe.vae.tile_sample_min_size, pipe.vae.tile_latent_min_size = 512, 64


def generate(req):
    t, timings = time.perf_counter(), {}
    image = Image.open(req["image"]).convert("RGB") if req.get("image") else None
    pipe = load_text_stage()
    timings["te_load_s"] = round(time.perf_counter() - t, 2)
    t1 = time.perf_counter()
    with torch.no_grad():
        if QWEN:
            # The pipeline resizes condition images before encoding; encode the same way it would.
            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
            enc_images = None
            if image is not None:
                w, h, _ = calculate_dimensions(1024 * 1024, image.size[0] / image.size[1])
                enc_images = [pipe.image_processor.resize(image.convert("RGBA"), width=w, height=h)]
            cached = pipe.encode_prompt(prompt=req["prompt"], image=enc_images, device=DEV)
        else:
            cached = pipe.encode_prompt(prompt=req["prompt"], device=DEV)
        torch.mps.synchronize()
    timings["encode_s"] = round(time.perf_counter() - t1, 2)
    timings["te_peak_mps_gib"] = mps_gib()
    pipe.text_encoder = None
    free()
    timings["after_te_free_mps_gib"] = mps_gib()
    t2 = time.perf_counter()
    load_image_stage(pipe)
    timings["dit_vae_load_s"] = round(time.perf_counter() - t2, 2)
    t3 = time.perf_counter()
    gen = torch.Generator("cpu").manual_seed(req["seed"])
    with torch.no_grad():
        if QWEN:
            pipe.encode_prompt = lambda **kw: cached  # the text encoder is gone; reuse what it produced
            out = pipe(prompt=req["prompt"], image=image, width=spec["width"], height=spec["height"],
                       true_cfg_scale=spec["cfg"], generator=gen).images[0]
        else:
            out = pipe(prompt_embeds=cached[0], image=image, width=spec["width"], height=spec["height"],
                       num_inference_steps=spec["steps"], guidance_scale=spec["cfg"], generator=gen).images[0]
    timings["denoise_decode_s"] = round(time.perf_counter() - t3, 2)
    timings["dit_peak_mps_gib"] = mps_gib()
    out.save(req["out"])
    del pipe
    free()
    return timings


print(json.dumps({"ready": True, "diffusers": diffusers.__version__, "torch": torch.__version__}), flush=True)
for line in sys.stdin:
    try:
        print(json.dumps(generate(json.loads(line))), flush=True)
    except Exception as e:
        log(repr(e))
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)
        raise
