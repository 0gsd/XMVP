import json
import logging
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

# Path to the isolated RVC Python environment
DEFAULT_RVC_BIN = str(Path.home() / "miniconda3/envs/rvc_env/bin/python")


class RVCBridge:
    def __init__(self, rvc_python_bin: str = DEFAULT_RVC_BIN):
        self.rvc_bin = rvc_python_bin

    @staticmethod
    def _resolve_model_files(model_dir: str):
        model_dir_path = Path(model_dir)
        if not model_dir_path.exists():
            logging.error(f"   ❌ RVC Model Directory not found: {model_dir}")
            return None, ""
        pth_files = sorted(model_dir_path.glob("*.pth"))
        index_files = sorted(model_dir_path.glob("*.index"))
        if not pth_files:
            logging.error(f"   ❌ No .pth model found in {model_dir}")
            return None, ""
        return str(pth_files[0]), (str(index_files[0]) if index_files else "")

    def generate(
        self,
        input_wav: str,
        model_dir: str,
        output_wav: Optional[str] = None,
        pitch_shift: int = 0,
        post_formant_st: float = 0.0,
    ) -> bool:
        """
        Runs single-clip RVC inference over an existing WAV file.
        """
        if not output_wav:
            output_wav = input_wav
        res = self.batch_generate([
            {
                "id": "single",
                "input_wav": input_wav,
                "output_wav": output_wav,
                "model_dir": model_dir,
                "pitch_shift": pitch_shift,
                "post_formant_st": post_formant_st,
            }
        ], skip_existing=False)
        return res.get("single", False)

    def batch_generate(
        self,
        jobs: List[Dict],
        skip_existing: bool = True,
        num_workers: int = 3,
    ) -> Dict[str, bool]:
        """
        High-throughput batched RVC inference on Apple Silicon MPS.
        Groups clips by `model_dir` so HuBERT + RMVPE load ONCE and each `.pth`
        model loads ONCE per batch instead of once per line.

        Each job dict:
          {
            "id": str,
            "input_wav": str,
            "output_wav": str,
            "model_dir": str,
            "pitch_shift": int (default 0),
            "post_formant_st": float (default 0.0; >0 shifts formants+pitch up cleanly for female-coded voices)
          }
        Note: Uses `index_rate=0.0` on macOS MPS to avoid Apple Silicon faiss SIGSEGV crashes.
        """
        results: Dict[str, bool] = {}
        grouped: Dict[str, List[Dict]] = defaultdict(list)

        for j in jobs:
            jid = str(j["id"])
            out_w = j["output_wav"]
            in_w = j["input_wav"]
            if (
                skip_existing
                and out_w != in_w
                and os.path.exists(out_w)
                and os.path.getsize(out_w) > 400
            ):
                results[jid] = True
                continue
            if not os.path.exists(in_w):
                logging.error(f"   ❌ RVC input WAV missing: {in_w}")
                results[jid] = False
                continue
            pth_file, _ = self._resolve_model_files(j["model_dir"])
            if not pth_file:
                results[jid] = False
                continue
            item = dict(j)
            item["pth_file"] = pth_file
            grouped[pth_file].append(item)

        if not grouped:
            return results

        total_pending = sum(len(v) for v in grouped.values())
        actual_workers = max(1, min(num_workers, len(grouped)))
        logging.info(
            f"   🎤 RVC Batch Converting {total_pending} clips across {len(grouped)} voice models ({actual_workers} parallel MPS workers)..."
        )

        # Balance model groups across `actual_workers` shards by clip count (LPT greedy bin-packing)
        sorted_groups = sorted(
            [{"pth_file": pth, "items": items} for pth, items in grouped.items()],
            key=lambda g: len(g["items"]),
            reverse=True,
        )
        shards: List[List[Dict]] = [[] for _ in range(actual_workers)]
        shard_loads = [0] * actual_workers
        for g in sorted_groups:
            lightest = min(range(actual_workers), key=lambda wi: shard_loads[wi])
            shards[lightest].append(g)
            shard_loads[lightest] += len(g["items"])

        worker_code = r'''
import json, os, subprocess, sys, traceback
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from scipy.io import wavfile

_orig_load = torch.load
def _unsafe_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _unsafe_load

from rvc_python.infer import RVCInference

manifest_path = sys.argv[1]
results_path = sys.argv[2]
with open(manifest_path, "r") as f:
    data = json.load(f)

device = "mps" if torch.backends.mps.is_available() else "cpu"
rvc = RVCInference(device=device)
outcomes = {}

for grp in data["groups"]:
    pth_file = grp["pth_file"]
    items = grp["items"]
    try:
        try:
            rvc.load_model(pth_file, version="v2")
        except Exception:
            rvc.load_model(pth_file)
    except Exception as e:
        print(f"MODEL_LOAD_ERR {pth_file}: {e}", file=sys.stderr)
        for it in items:
            outcomes[str(it["id"])] = False
        continue

    for idx, it in enumerate(items, 1):
        jid = str(it["id"])
        in_wav = it["input_wav"]
        out_wav = it["output_wav"]
        pitch = int(it.get("pitch_shift", 0))
        formant_st = float(it.get("post_formant_st", 0.0))
        tmp_rvc = out_wav + ".rvc_tmp.wav"
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
            wav_opt = rvc.vc.vc_single(
                0, in_wav, pitch, None, "rmvpe",
                "", "", 0.0, 3, 0, 0.25, 0.33
            )
            if isinstance(wav_opt, tuple):
                tgt_sr, audio_data = wav_opt
            else:
                tgt_sr, audio_data = rvc.vc.tgt_sr, wav_opt

            wavfile.write(tmp_rvc, tgt_sr, audio_data)

            if abs(formant_st) > 0.01:
                ratio = 2.0 ** (formant_st / 12.0)
                af = f"asetrate={int(tgt_sr * ratio)},aresample={tgt_sr},atempo={1.0 / ratio:.6f}"
                subprocess.run(
                    ["ffmpeg", "-y", "-i", tmp_rvc, "-af", af, out_wav, "-loglevel", "error"],
                    check=True,
                )
                if os.path.exists(tmp_rvc):
                    os.remove(tmp_rvc)
            else:
                os.replace(tmp_rvc, out_wav)

            outcomes[jid] = True
            if idx % 25 == 0 or idx == len(items):
                print(f"PROGRESS {os.path.basename(os.path.dirname(pth_file))}: {idx}/{len(items)}", flush=True)
        except Exception as e:
            print(f"CLIP_ERR {jid}: {e}", file=sys.stderr)
            if os.path.exists(tmp_rvc):
                os.remove(tmp_rvc)
            outcomes[jid] = False

with open(results_path, "w") as f:
    json.dump(outcomes, f)
print("BATCH_RVC_SUCCESS")
'''

        import concurrent.futures

        def _run_shard(w_idx: int, shard_groups: List[Dict], tmpdir: str) -> Dict[str, bool]:
            if not shard_groups:
                return {}
            m_path = os.path.join(tmpdir, f"rvc_jobs_{w_idx}.json")
            r_path = os.path.join(tmpdir, f"rvc_results_{w_idx}.json")
            with open(m_path, "w") as f:
                json.dump({"groups": shard_groups}, f)

            env = os.environ.copy()
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            proc = subprocess.Popen(
                [self.rvc_bin, "-u", "-c", worker_code, m_path, r_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line_s = line.strip()
                if line_s.startswith("PROGRESS "):
                    logging.info(f"      [RVC W{w_idx}] {line_s[9:]}")
            _, stderr_out = proc.communicate()
            if os.path.exists(r_path):
                with open(r_path, "r") as f:
                    return json.load(f)
            logging.error(f"   ❌ RVC Worker {w_idx} Failed:\nSTDERR: {stderr_out[-800:]}")
            return {str(it["id"]): False for grp in shard_groups for it in grp["items"]}

        with tempfile.TemporaryDirectory() as tmpdir:
            with concurrent.futures.ThreadPoolExecutor(max_workers=actual_workers) as ex:
                futs = [ex.submit(_run_shard, wi, shards[wi], tmpdir) for wi in range(actual_workers)]
                for fut in concurrent.futures.as_completed(futs):
                    results.update(fut.result())

        ok_cnt = sum(1 for v in results.values() if v)
        logging.info(f"   ✅ RVC Batch Complete: {ok_cnt}/{len(jobs)} succeeded.")
        return results


_BRIDGE: Optional[RVCBridge] = None


def get_rvc_bridge() -> RVCBridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = RVCBridge()
    return _BRIDGE
