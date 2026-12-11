#!/usr/bin/env python3
"""
stable_audio3_bridge.py
-----------------------
XMVP Bridge for Local Stable Audio 3.0 Medium (`~/METMcloud/METMroot/tools/stableaudio3local`).
Loads the 9.2GB `stabilityai/stable-audio-3-medium` ARC (`rf_denoiser`, 8-step `pingpong`)
model ONCE on Apple Silicon MPS and batch-generates high-resolution 44.1kHz stereo sound effects.
"""

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

SA3_ROOT = Path(
    os.environ.get(
        "SA3_ROOT",
        str(Path.home() / "METMcloud" / "METMroot" / "tools" / "stableaudio3local"),
    )
)
SA3_PYTHON = SA3_ROOT / "venv" / "bin" / "python"
SA3_WEIGHTS = SA3_ROOT / "stableaudio-3-weights"


class StableAudio3Bridge:
    def __init__(
        self,
        python_bin: Path = SA3_PYTHON,
        weights_dir: Path = SA3_WEIGHTS,
    ):
        self.python_bin = Path(python_bin)
        self.weights_dir = Path(weights_dir)

    def is_available(self) -> bool:
        return self.python_bin.exists() and self.weights_dir.exists()

    def generate(
        self,
        prompt: str,
        output_path: str,
        duration_sec: float = 4.0,
        seed: Optional[int] = None,
    ) -> bool:
        res = self.generate_batch(
            [
                {
                    "id": "single",
                    "prompt": prompt,
                    "output_path": output_path,
                    "duration_sec": duration_sec,
                    "seed": seed,
                }
            ],
            skip_existing=False,
        )
        return res.get("single", False)

    def generate_batch(
        self,
        jobs: List[Dict],
        skip_existing: bool = True,
    ) -> Dict[str, bool]:
        """
        Batch-generates multiple sound effects in a single model load on MPS.
        Each job: {"id": str, "prompt": str, "output_path": str, "duration_sec": float, "seed": optional int}
        """
        results: Dict[str, bool] = {}
        pending = []
        for j in jobs:
            jid = str(j["id"])
            out_p = j["output_path"]
            if skip_existing and os.path.exists(out_p) and os.path.getsize(out_p) > 1000:
                results[jid] = True
            else:
                pending.append(j)

        if not pending:
            return results

        if not self.is_available():
            logging.error(f"StableAudio3Bridge: Missing venv or weights at {SA3_ROOT}")
            for j in pending:
                results[str(j["id"])] = False
            return results

        logging.info(f"   🔊 Stable Audio 3.0 Medium: Batch generating {len(pending)} sound effects on MPS...")

        worker_code = r'''
import json, os, random, sys
import numpy as np
import soundfile as sf
import torch
from einops import rearrange
from stable_audio_tools.models.factory import create_model_from_config
from stable_audio_tools.models.utils import load_ckpt_state_dict, copy_state_dict

weights_dir = sys.argv[1]
jobs_path = sys.argv[2]
res_path = sys.argv[3]

with open(jobs_path, "r") as f:
    jobs = json.load(f)

cfg_file = "model_config.json" if os.path.exists(os.path.join(weights_dir, "model_config.json")) else "config.json"
with open(os.path.join(weights_dir, cfg_file), "r") as f:
    model_config = json.load(f)

ckpt_file = next(fn for fn in os.listdir(weights_dir) if fn.endswith(".safetensors") or fn.endswith(".ckpt"))
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

model = create_model_from_config(model_config)
state_dict = load_ckpt_state_dict(os.path.join(weights_dir, ckpt_file))
copy_state_dict(model, state_dict)
model = model.to(device).eval().requires_grad_(False)

sr = model_config.get("sample_rate", 44100)
model_sample_size = model_config.get("sample_size", 30 * sr)
diff_obj = getattr(model, "diffusion_objective", "v")
is_rf_denoiser = diff_obj == "rf_denoiser"
is_rf = diff_obj == "rectified_flow"
steps = 8 if is_rf_denoiser else (50 if is_rf else 100)
cfg = 1.0 if is_rf_denoiser else 7.0
sampler = "pingpong" if is_rf_denoiser else ("dpmpp" if is_rf else "dpmpp-3m-sde")
sampler_kwargs = {"sampler_type": sampler}
if is_rf or is_rf_denoiser:
    sampler_kwargs["sigma_max"] = 1.0

is_inpaint = model_config.get("model_type") == "diffusion_cond_inpaint" or "inpaint_mask" in getattr(model, "local_add_cond_ids", [])
if is_inpaint:
    from stable_audio_tools.inference.generation import generate_diffusion_cond_inpaint as gen_fn
else:
    from stable_audio_tools.inference.generation import generate_diffusion_cond as gen_fn

outcomes = {}
for idx, j in enumerate(jobs, 1):
    jid = str(j["id"])
    dur = max(1.5, min(30.0, float(j.get("duration_sec", 4.0))))
    # SA3 conditioning uses integer/float seconds_total
    gen_dur = max(2, int(round(dur + 0.5)))
    seed = j.get("seed")
    if seed is None:
        seed = random.randint(0, 2**31 - 1)
    cond = [{"prompt": j["prompt"], "seconds_total": gen_dur}]
    try:
        out = gen_fn(
            model,
            steps=steps,
            cfg_scale=cfg,
            conditioning=cond,
            sample_size=model_sample_size,
            device=device,
            seed=int(seed),
            **sampler_kwargs,
        )
        out = rearrange(out, "b d n -> d (b n)")
        req_samples = int(dur * sr)
        if out.shape[-1] > req_samples:
            out = out[:, :req_samples]
        audio = out.float().cpu().numpy().T
        # Apply smooth 20ms fade-in and 80ms fade-out so SFX never click
        n = audio.shape[0]
        fi = min(int(0.02 * sr), n // 4)
        fo = min(int(0.08 * sr), n // 3)
        if fi > 0:
            audio[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        if fo > 0:
            audio[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        os.makedirs(os.path.dirname(os.path.abspath(j["output_path"])), exist_ok=True)
        sf.write(j["output_path"], audio, sr)
        outcomes[jid] = True
        print(f"SA3_DONE {idx}/{len(jobs)}: {jid}", flush=True)
    except Exception as e:
        print(f"SA3_ERR {jid}: {e}", file=sys.stderr, flush=True)
        outcomes[jid] = False

with open(res_path, "w") as f:
    json.dump(outcomes, f)
'''

        with tempfile.TemporaryDirectory() as tmpdir:
            j_path = os.path.join(tmpdir, "sa3_jobs.json")
            r_path = os.path.join(tmpdir, "sa3_res.json")
            with open(j_path, "w") as f:
                json.dump(pending, f)

            env = os.environ.copy()
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            proc = subprocess.run(
                [str(self.python_bin), "-c", worker_code, str(self.weights_dir), j_path, r_path],
                capture_output=True,
                text=True,
                env=env,
            )
            if os.path.exists(r_path):
                with open(r_path, "r") as f:
                    results.update(json.load(f))
            else:
                logging.error(
                    f"StableAudio3Bridge failed:\nSTDOUT: {proc.stdout[-500:]}\nSTDERR: {proc.stderr[-800:]}"
                )
                for j in pending:
                    results[str(j["id"])] = False

        ok_cnt = sum(1 for v in results.values() if v)
        logging.info(f"   ✅ Stable Audio 3.0 Complete: {ok_cnt}/{len(jobs)} SFX ready.")
        return results


_BRIDGE: Optional[StableAudio3Bridge] = None


def get_sa3_bridge() -> StableAudio3Bridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = StableAudio3Bridge()
    return _BRIDGE
