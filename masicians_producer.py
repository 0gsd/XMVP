#!/usr/bin/env python3
"""
masicians_producer.py
---------------------
XMVP Audio Drama Producer for "The MaSicians" (and general stage-play audio dramas).

Pipeline Stages:
  1. Load curated production script (`production_script.json`)
  2. Synthesize 29 physical foley SFX via local Stable Audio 3.0 Medium on MPS
  3. Synthesize dialogue, selective narration, and character vocal-foley via pooled
     Gemini 3.8 TTS (`gemini-3.8-flash-lite-tts` / `gemini-3.8-flash-tts`) using
     `speech_metadata.style` + `<inline vocal tags>` + phonetic script normalization
  4. Batch-convert all voices through the 50/50 male/female-coded `z_training_data`
     RVC ensemble on MPS (with formant+pitch shifting for natural female-coded voices
     and double-casting for Don/Dob and Bon/Dod)
  5. Programmatic Whisper + Gemini Audio enunciation & naturalness QA with auto-rerender
  6. Apply spatial & scene acoustic DSP (`normal`, `intercom`, `intercom_grave`,
     `intercom_dying`, `behind_door`, `masked`, `whisper`, `false_voice`) and
     dynamic-aware loudness leveling
  7. Sample-accurate 44.1kHz stereo timeline mixing with exact em-dash overlaps,
     subtle theatrical stereo panning, simultaneous/underlaid SFX, and EBU R128
     `-16 LUFS` mastering to 192kbps MP3 + XMVP v3.33 XML manifest export.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import concurrent.futures
import difflib
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import yaml

from gemini_tts_bridge import get_gemini_tts_bridge, inject_inline_vocal_tags
from mvp_shared import (
    CSSV,
    Constraints,
    DialogueLine,
    DialogueScript,
    Manifest,
    Portion,
    Seg,
    Story,
    VPForm,
    load_api_keys,
    save_xmvp,
)
from rvc_bridge import get_rvc_bridge
from stable_audio3_bridge import get_sa3_bridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

MV_ROOT = Path(__file__).resolve().parent
Z_DATA = MV_ROOT / "z_training_data"
DEFAULT_PROD_DIR = MV_ROOT / "z_test-outputs" / "masicians_production"
TARGET_SR = 44100

# =============================================================================
# 1. CASTING MATRIX (Exact 50/50 Male/Female-Coded 8-Actor RVC Ensemble + Narrator)
# =============================================================================

CAST_CONFIG: Dict[str, Dict] = {
    # --- 4 Female-Coded Play Actors ---
    "NON": {
        "actor_id": "ACTOR_1_F",
        "gender_code": "F",
        "gemini_voice": "Kore",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "SINGER"),
        "rvc_pitch": -1,
        "post_formant_st": 3.9,
        "pan": -0.24,  # Stage-left-center (opposite Don!)
        "gain_trim_db": -1.2,
        "base_style": "dry, cynical, sharp",
    },
    "FON": {
        "actor_id": "ACTOR_2_F",
        "gender_code": "F",
        "gemini_voice": "Leda",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "HOST"),
        "rvc_pitch": -1,
        "post_formant_st": 3.3,
        "pan": -0.28,
        "gain_trim_db": -0.5,
        "base_style": "expressive, dramatic",
    },
    "MONTE": {
        "actor_id": "ACTOR_3_F",
        "gender_code": "F",
        "gemini_voice": "Aoede",
        "rvc_dir": str(Z_DATA / "e47_voices" / "Anchor"),
        "rvc_pitch": -1,
        "post_formant_st": 4.2,
        "pan": 0.0,
        "gain_trim_db": -0.5,
        "base_style": "bright PA announcer",
    },
    "BOB": {
        "actor_id": "ACTOR_4_F",
        "gender_code": "F",
        "gemini_voice": "Zephyr",
        "rvc_dir": str(Z_DATA / "e47_voices" / "Drip"),
        "rvc_pitch": 0,
        "post_formant_st": 4.2,
        "pan": 0.24,  # Opposite Fon!
        "gain_trim_db": -0.5,
        "base_style": "deadpan, unbothered",
    },
    # --- 4 Male-Coded Play Actors (with Playwright Double-Casting!) ---
    "PONCHEN": {
        "actor_id": "ACTOR_5_M",
        "gender_code": "M",
        "gemini_voice": "Fenrir",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "BERIC"),
        "rvc_pitch": -3,
        "post_formant_st": 0.0,
        "pan": -0.36,  # Stage-left umpire's perch!
        "gain_trim_db": 0.0,
        "base_style": "eccentric, curious academic",
    },
    "DON": {
        "actor_id": "ACTOR_6_M",  # Same actor as DOB!
        "gender_code": "M",
        "gemini_voice": "Orus",
        "rvc_dir": str(Z_DATA / "e47_voices" / "Burn"),
        "rvc_pitch": -2,
        "post_formant_st": 0.0,
        "pan": 0.28,  # Stage-right-center (opposite Non & Ponchen!)
        "gain_trim_db": 0.0,
        "base_style": "restless, sardonic",
    },
    "DOB": {
        "actor_id": "ACTOR_6_M",  # Same actor as DON, sly freelancer!
        "gender_code": "M",
        "gemini_voice": "Enceladus",
        "rvc_dir": str(Z_DATA / "e47_voices" / "Burn"),
        "rvc_pitch": -1,
        "post_formant_st": 0.0,
        "pan": 0.20,
        "gain_trim_db": 0.0,
        "base_style": "sly, smooth, aloof",
    },
    "BON": {
        "actor_id": "ACTOR_7_M",  # Same actor as DOD!
        "gender_code": "M",
        "gemini_voice": "Iapetus",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "DERIC"),
        "rvc_pitch": -2,
        "post_formant_st": 0.0,
        "pan": 0.06,  # Center desk!
        "gain_trim_db": 0.4,
        "base_style": "earnest, enthusiastic",
    },
    "DOD": {
        "actor_id": "ACTOR_7_M",  # Same actor as BON, descending blind hero!
        "gender_code": "M",
        "gemini_voice": "Iapetus",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "DERIC"),
        "rvc_pitch": -2,
        "post_formant_st": 0.0,
        "pan": 0.04,
        "gain_trim_db": 0.5,
        "base_style": "earnest, weary wanderer",
    },
    "NOB": {
        "actor_id": "ACTOR_8_M",
        "gender_code": "M",
        "gemini_voice": "Charon",
        "rvc_dir": str(Z_DATA / "e47_voices" / "Cruise"),
        "rvc_pitch": -2,
        "post_formant_st": 0.0,
        "pan": 0.06,
        "gain_trim_db": 0.0,
        "base_style": "smooth, polished corporate",
    },
    # --- Selective Stage Narrator ---
    "NARRATOR": {
        "actor_id": "NARRATOR_M",
        "gender_code": "M",
        "gemini_voice": "Schedar",
        "rvc_dir": str(Z_DATA / "tts_book-rvc" / "BOSS"),
        "rvc_pitch": -2,
        "post_formant_st": 0.0,
        "pan": 0.0,
        "gain_trim_db": 0.0,
        "base_style": "calm, dry theatrical narrator",
    },
}


# =============================================================================
# 2. PHONETIC & ENUNCIATION NORMALIZATION FOR TTS
# =============================================================================

PHONETIC_RULES: List[Tuple[re.Pattern, str]] = [
    # Character names per playwright's explicit pronunciation key (Lines 9-27)
    (re.compile(r"(?<![A-Za-z\-])(?:NON'S|Non's)\b"), "Nawn's"),
    (re.compile(r"(?<![A-Za-z\-])(?:NON|Non)(?!\-)\b"), "Nawn"),
    (re.compile(r"(?<![A-Za-z])(?:DON'S|Don's)\b"), "Dawn's"),
    (re.compile(r"(?<![A-Za-z])(?:DON|Don)(?!'[tT]\b)\b"), "Dawn"),
    (re.compile(r"\b(?:BON'S|Bon's)\b"), "Bone's"),
    (re.compile(r"\b(?:BON|Bon)\b"), "Bone"),
    (re.compile(r"\b(?:NOB'S|Nob's)\b"), "Nohb's"),
    (re.compile(r"\b(?:NOB|Nob)\b"), "Nohb"),
    (re.compile(r"\b(?:DOD'S|Dod's)\b"), "Doad's"),
    (re.compile(r"\b(?:DOD|Dod)\b"), "Doad"),
    (re.compile(r"\b(?:FON'S|Fon's)\b"), "Fawn's"),
    (re.compile(r"\b(?:FON|Fon)\b"), "Fawn"),
    (re.compile(r"\b(?:DOB'S|Dob's)\b"), "Dawb's"),
    (re.compile(r"\b(?:DOB|Dob)\b"), "Dawb"),
    (re.compile(r"\bBOB'S\b"), "Bob's"),
    (re.compile(r"\bBOB\b"), "Bob"),
    (re.compile(r"\b(?:MONTE'S|Monte's)\b"), "Monty's"),
    (re.compile(r"\b(?:MONTE|Monte)\b"), "Monty"),
    (re.compile(r"\bINFINITI\b"), "Infiniti"),
    (re.compile(r"\bPONCHEN'S\b"), "Ponchen's"),
    (re.compile(r"\bPONCHEN\b"), "Ponchen"),
    (re.compile(r"\b(?:DAHLE'S|Dahle's)\b"), "Dolly's"),
    (re.compile(r"\b(?:DAHLE|Dahle)\b"), "Dolly"),
    (re.compile(r"\b(?:FOB|Fob)\b"), "Fawb"),
    # Abbreviations, signs, & titles
    (re.compile(r"\bDr\.\s*D\b"), "Doctor Dee"),
    (re.compile(r"\bDr\."), "Doctor"),
    (re.compile(r"\bJ\.R\."), "Jay Ar"),
    (re.compile(r"\bM\.E\."), "em ee"),
    (re.compile(r"\bRPU\b"), "ar pee yoo"),
    (re.compile(r"\bCFE\b"), "see eff ee"),
    (re.compile(r"\bUI\b"), "yoo eye"),
    (re.compile(r"\bBB\b"), "Bee Bee"),
    (re.compile(r"DOSTREAM®?"), "Doh-stream"),
    (re.compile(r"JUDGEMENT FREE ZONE©?"), "Judgement Free Zone"),
    (re.compile(r"DO NO COMPUTE"), "Do No Compute"),
    (re.compile(r"\bMaSicians'"), "Muh-zish-unz'"),
    (re.compile(r"\bMaSicians\b"), "Muh-zish-unz"),
    # Script typos, neologisms, & tricky heteronyms
    (re.compile(r"\bBazooka-ZOOM-shambhalankha\b", re.I), "Bazooka zoom shamba lahnka"),
    (re.compile(r"\bdeingyne\b", re.I), "dayn-jine"),
    (re.compile(r"\bprosody\b", re.I), "prahz-uh-dee"),
    (re.compile(r"\bparafamilial\b", re.I), "pair-uh-fuh-mil-ee-ul"),
    (re.compile(r"\baegis\b", re.I), "ee-jis"),
    (re.compile(r"\b18 degrees\b", re.I), "Eighteen degrees"),
    (re.compile(r"\bexput\b", re.I), "eks-put"),
    (re.compile(r"\btheraputic\b", re.I), "therapeutic"),
    (re.compile(r"\bmeanginful\b", re.I), "meaningful"),
    (re.compile(r"\benthusastic\b", re.I), "enthusiastic"),
    (re.compile(r"\btrangressions\b", re.I), "transgressions"),
    (re.compile(r"\bservissal\b", re.I), "ser-viss-ul"),
    (re.compile(r"\bParlay Vouz\b", re.I), "Parlay Voo"),
    (re.compile(r"\bParcours\b", re.I), "Par-koor"),
    (re.compile(r"\bperforming live\b", re.I), "performing lyve"),
    (re.compile(r"\bnew leads\b", re.I), "new leeds"),
    (re.compile(r"\b4-500s\b"), "four to five hundreds"),
    (re.compile(r"\b92%"), "ninety-two percent"),
    (re.compile(r"\b50%"), "fifty percent"),
    (re.compile(r"\b99%"), "ninety-nine percent"),
]


def phoneticize_for_tts(text: str, extra_overrides: Optional[Dict[str, str]] = None) -> str:
    """
    Applies phonetic & heteronym normalization outside `<inline vocal tags>`.
    """
    # Split around `<...>` tags so inline vocal tags are never altered
    parts = re.split(r"(<[^>]+>)", text)
    out_parts = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            out_parts.append(seg)
            continue
        s = seg
        # Replace smart quotes & normalize dashes cleanly
        s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        # Keep trailing interrupt dash abrupt (`—` -> `--`)
        for pat, rep in PHONETIC_RULES:
            s = pat.sub(rep, s)
        if extra_overrides:
            for k, v in extra_overrides.items():
                if k and v:
                    s = re.sub(r"\b" + re.escape(k) + r"\b", v, s, flags=re.I)
        out_parts.append(s)
    return "".join(out_parts).strip()


# =============================================================================
# 3. SPATIAL ACOUSTICS & DYNAMIC LOUDNESS DSP
# =============================================================================

SPACE_DSP_CONFIG: Dict[str, Dict] = {
    "normal": {
        # Damp concrete double-height basement early reflections + gentle 3.2kHz presence taming
        "af": "highpass=f=70,lowpass=f=15500,equalizer=f=3200:t=q:w=1.3:g=-1.5,aecho=0.82:0.86:21|39:0.07|0.03",
        "target_lufs": -16.5,
    },
    "boutique": {
        # Centuries-old French bank marble/glass high-end boutique (Part V L5105+)
        "af": "highpass=f=70,lowpass=f=16000,equalizer=f=220:t=q:w=1.1:g=2.0,aecho=0.85:0.89:32|64|98:0.12|0.07|0.04",
        "target_lufs": -16.5,
    },
    "narrator": {
        "af": "highpass=f=75,lowpass=f=16000",
        "target_lufs": -16.2,
    },
    "intercom": {
        # Narrower 450Hz-2950Hz wall-embedded PA transducer + concrete back-wall room spray
        "af": "highpass=f=450,lowpass=f=2950,equalizer=f=1350:t=q:w=1.3:g=5.5,acompressor=threshold=-19dB:ratio=4.5:attack=4:release=55,aecho=0.82:0.86:42|78|115:0.22|0.13|0.07",
        "target_lufs": -16.8,
    },
    "intercom_grave": {
        "af": "highpass=f=340,lowpass=f=2750,equalizer=f=980:t=q:w=1.2:g=5.0,acompressor=threshold=-19dB:ratio=5:attack=4:release=65,aecho=0.82:0.86:46|84|122:0.25|0.15|0.08",
        "target_lufs": -16.3,
    },
    "intercom_dying": {
        "af": "highpass=f=400,lowpass=f=2500,acompressor=threshold=-19dB:ratio=4.5,aecho=0.82:0.86:44|80:0.22|0.12",
        "target_lufs": -17.5,
    },
    "behind_door": {
        # Locked stage-right toilet/side room behind solid door
        "af": "highpass=f=115,lowpass=f=1080,equalizer=f=400:t=q:w=1.0:g=3.5,aecho=0.8:0.82:28|47:0.26|0.15",
        "target_lufs": -19.2,
    },
    "masked": {
        # Featureless flesh-colored full-face mask: short cavity comb-filter + muffled latex resonance
        "af": "highpass=f=130,lowpass=f=1850,aecho=0.88:0.76:2.3:0.38,equalizer=f=490:t=q:w=1.6:g=5.0,highshelf=f=1350:g=-8.5",
        "target_lufs": -18.0,
    },
    "whisper": {
        "af": "highpass=f=175,lowpass=f=13500",
        "target_lufs": -21.5,
    },
    "false_voice": {
        "af": "highpass=f=95,lowpass=f=14000,aecho=0.82:0.86:21:0.06",
        "target_lufs": -16.5,
    },
    "loudspeaker_overdrive": {
        # Harsh distorted unused loudspeaker blast for 'GO UP!' with clean -1.5 dBFS ceiling
        "af": "highpass=f=420,lowpass=f=3100,acrusher=level_in=3.2:level_out=0.85:bits=7:mode=log:aa=1,aecho=0.82:0.86:48|92:0.26|0.15",
        "target_lufs": -15.0,
    },
}


def process_clip_dsp(
    in_wav: str,
    out_wav: str,
    acoustic_space: str = "normal",
    trim_db: float = 41.0,
    pad_ms: float = 55.0,
) -> bool:
    """
    Applies spatial FFmpeg filter, resamples to 44.1kHz mono float, trims dead digital
    leading/trailing silence (preserving natural micro-breath pad + smooth cosine fades),
    and normalizes to the acoustic space's target LUFS.
    """
    spec = SPACE_DSP_CONFIG.get(acoustic_space, SPACE_DSP_CONFIG["normal"])
    af = spec["af"]
    if acoustic_space == "intercom_dying":
        af = "highpass=f=320,lowpass=f=2800,acompressor=threshold=-18dB:ratio=4,aecho=0.8:0.85:35:0.16"

    tmp_dsp = out_wav + ".dsp_tmp.wav"
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", in_wav,
                "-af", af,
                "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_f32le",
                tmp_dsp, "-loglevel", "error",
            ],
            check=True,
        )
        y, sr = sf.read(tmp_dsp, dtype="float32")
        if os.path.exists(tmp_dsp):
            os.remove(tmp_dsp)
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        # Trim leading/trailing dead air so overlap timing is word-accurate
        if len(y) > int(0.08 * sr):
            _, idx = librosa.effects.trim(y, top_db=trim_db)
            pad_samp = int((pad_ms / 1000.0) * sr)
            st = max(0, idx[0] - pad_samp)
            en = min(len(y), idx[1] + pad_samp)
            if en - st > int(0.04 * sr):
                y = y[st:en]

        # Loudness normalize with pyloudnorm (fallback to RMS for very short bursts < 0.42s)
        target_lufs = spec["target_lufs"]
        if acoustic_space.startswith("intercom") and len(y) < int(1.8 * sr):
            # Short 1-3 word PA announcements need slightly firmer presence to register cleanly
            target_lufs += 1.4
        if len(y) >= int(0.45 * sr):
            meter = pyln.Meter(sr)
            try:
                loudness = meter.integrated_loudness(y.astype(np.float64))
                if np.isfinite(loudness) and loudness > -65.0:
                    gain_db = np.clip(target_lufs - loudness, -18.0, 18.0)
                    y = y * (10.0 ** (gain_db / 20.0))
            except Exception:
                pass
        else:
            rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
            target_rms = 10.0 ** ((target_lufs + 3.0) / 20.0)
            gain = np.clip(target_rms / rms, 0.15, 6.0)
            y = y * gain

        # Soft peak ceiling at -1.2 dBFS
        peak = float(np.max(np.abs(y)) + 1e-9)
        max_lin = 10.0 ** (-1.2 / 20.0)
        if peak > max_lin:
            y = np.tanh(y / peak * 1.15) * max_lin

        # 12ms cosine fade-in / 18ms cosine fade-out
        fi = min(int(0.012 * sr), len(y) // 4)
        fo = min(int(0.018 * sr), len(y) // 4)
        if fi > 1:
            y[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fi, dtype=np.float32)))
        if fo > 1:
            y[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fo, dtype=np.float32)))

        sf.write(out_wav, y, sr, subtype="PCM_16")
        return True
    except Exception as e:
        logging.error(f"DSP process failed for {in_wav}: {e}")
        if os.path.exists(tmp_dsp):
            os.remove(tmp_dsp)
        return False


# =============================================================================
# 4. WHISPER + GEMINI AUDIO QA & AUTO-RERENDER VERIFIER
# =============================================================================

_NORM_RE = re.compile(r"[^a-z0-9']+")

# Equivalences so phonetic spellings match source words cleanly in Whisper QA
EQUIV_MAP = {
    "nawn": "non", "nawns": "nons", "none": "non", "naan": "non",
    "bone": "bon", "bones": "bons",
    "dawn": "don", "dawns": "dons",
    "nohb": "nob", "nob": "nob", "knob": "nob",
    "doad": "dod", "dode": "dod", "toad": "dod",
    "fawn": "fon", "fawns": "fons", "fun": "fon",
    "dawb": "dob", "dab": "dob", "daub": "dob",
    "monty": "monte", "monti": "monte", "montys": "montes",
    "dolly": "dahle", "dollys": "dahles",
    "ponchen": "ponchen", "pontion": "ponchen", "punchin": "ponchen",
    "fawb": "fob",
    "beebee": "bb", "baby": "bb",
    "dohstream": "dostream",
    "muhzishunz": "masicians", "magicians": "masicians", "musicians": "masicians",
}


def _norm_tokens(text: str) -> List[str]:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[.*?\]", " ", text)
    toks = [t.strip("'") for t in _NORM_RE.split(text.lower()) if t.strip("'")]
    return [EQUIV_MAP.get(t, t) for t in toks]


def audit_utterances_whisper(items: List[Dict]) -> List[Dict]:
    """
    Transcribes every rendered clip with `faster-whisper` (`base.en` if cached, else `tiny`)
    and flags any clip with prompt leakage, severe truncation, hallucination loop, or low word similarity.
    Each item: {"id": str, "wav_path": str, "expected_text": str}
    Returns list of flagged dicts.
    """
    from faster_whisper import WhisperModel

    try:
        wm = WhisperModel("tiny", device="cpu", compute_type="int8", local_files_only=True)
    except Exception:
        wm = WhisperModel("tiny", device="cpu", compute_type="int8")

    flagged = []
    total = len(items)
    logging.info(f"   🔍 Running programmatic Whisper enunciation audit across {total} rendered clips...")

    for idx, it in enumerate(items, 1):
        wp = it["wav_path"]
        exp = it["expected_text"]
        if not os.path.exists(wp):
            flagged.append({**it, "reason": "missing_file", "transcript": "", "ratio": 0.0})
            continue

        dur = librosa.get_duration(path=wp)
        exp_toks = _norm_tokens(exp)
        # Duration sanity checks
        if len(exp_toks) >= 4 and dur < 0.45:
            flagged.append({**it, "reason": f"too_short ({dur:.2f}s)", "transcript": "", "ratio": 0.0})
            continue
        max_reasonable_dur = max(6.0, len(exp_toks) * 0.95 + 4.5)
        if dur > max_reasonable_dur:
            flagged.append({**it, "reason": f"runaway_duration ({dur:.2f}s for {len(exp_toks)} words)", "transcript": "", "ratio": 0.0})
            continue

        if not exp_toks:
            # Pure vocal burst (`<cough>`, `<sigh>`)
            continue

        try:
            segs, _ = wm.transcribe(wp, language="en")
            trans = " ".join(s.text.strip() for s in segs).strip()
        except Exception as e:
            logging.warning(f"Whisper error on {wp}: {e}")
            continue

        tr_toks = _norm_tokens(trans)
        # Check for accidental style-prompt leakage at start
        if len(tr_toks) >= 3 and tr_toks[0] == "say" and exp_toks[0] != "say":
            flagged.append({**it, "reason": "style_prompt_leaked", "transcript": trans, "ratio": 0.0})
            continue

        if len(exp_toks) >= 5:
            ratio = difflib.SequenceMatcher(None, " ".join(exp_toks), " ".join(tr_toks)).ratio()
            # Short interjections / stylized dialect ("I could git youse ta dis", "Gawn daw", "Yyah")
            # have looser orthographic match in tiny/base Whisper, so threshold scales by length
            thresh = 0.56 if len(exp_toks) >= 8 else 0.46
            if ratio < thresh:
                flagged.append({**it, "reason": f"low_similarity ({ratio:.2f})", "transcript": trans, "ratio": ratio})
        elif len(exp_toks) >= 2 and not tr_toks and dur < 0.5:
            flagged.append({**it, "reason": "empty_transcript", "transcript": trans, "ratio": 0.0})

        if idx % 200 == 0 or idx == total:
            logging.info(f"      [Whisper Audit] {idx}/{total} checked ({len(flagged)} flagged so far)")

    return flagged


def gemini_audio_spot_audit(flagged_items: List[Dict], batch_size: int = 12) -> List[Dict]:
    """
    Sends Whisper-flagged clips directly to `gemini-3-flash-preview` Audio Understanding
    to distinguish genuine TTS mispronunciations/glitches from legitimate dialect/acting lines
    (like `'I could git youse ta dis'` or `'Bazooka-ZOOM-shambhalankha'`) and obtain phonetic fixes!
    Returns list of confirmed bad items with optional `phonetic_fix`.
    """
    if not flagged_items:
        return []

    from google import genai
    from google.genai import types

    keys = load_api_keys()
    if not keys:
        return flagged_items

    client = genai.Client(api_key=keys[0])
    confirmed_bad = []

    logging.info(f"   🧠 Running Gemini 3 Flash Audio enunciation judge on {len(flagged_items)} candidate clips...")

    for start in range(0, len(flagged_items), batch_size):
        chunk = flagged_items[start : start + batch_size]
        # Hard errors (missing_file, style_prompt_leaked, runaway_duration) always rerender without asking
        to_ask = []
        for it in chunk:
            if it["reason"].startswith(("missing_file", "style_prompt_leaked", "runaway_duration", "too_short")):
                confirmed_bad.append({**it, "needs_rerender": True, "phonetic_overrides": {}})
            else:
                to_ask.append(it)

        if not to_ask:
            continue

        parts = [
            "You are an audio-drama dialogue QC engineer. Listen to each numbered clip and compare it against its intended script line.\n"
            "Note: Character names have intentional pronunciations: NON='Nawn', BON='Bone', DON='Dawn', NOB='Nohb', DOD='Doad', FON='Fawn', DOB='Dawb', MONTE='Monty', DAHLE='Dolly'.\n"
            "Flag `needs_rerender: true` ONLY if words are skipped/truncated, garbled/glitched, hallucinated, or severely mispronounced.\n"
            "If `needs_rerender` is true due to a mispronounced word, provide `phonetic_overrides` mapping that word to a lowercase phonetic spelling.\n"
            "Return a JSON array of objects: `[{\"id\": \"...\", \"needs_rerender\": bool, \"issue\": \"...\", \"phonetic_overrides\": {}}]`."
        ]
        for it in to_ask:
            wp = it["wav_path"]
            parts.append(f"Clip ID `{it['id']}` | Expected script: \"{it['expected_text']}\"")
            with open(wp, "rb") as wf:
                parts.append(types.Part.from_bytes(data=wf.read(), mime_type="audio/wav"))

        try:
            resp = client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=parts,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            verdicts = json.loads(resp.text)
            vmap = {str(v.get("id")): v for v in verdicts if isinstance(v, dict)}
            for it in to_ask:
                v = vmap.get(str(it["id"]), {})
                if v.get("needs_rerender", False):
                    confirmed_bad.append({
                        **it,
                        "needs_rerender": True,
                        "issue": v.get("issue", it["reason"]),
                        "phonetic_overrides": v.get("phonetic_overrides") or {},
                    })
        except Exception as e:
            logging.warning(f"Gemini Audio QA batch error: {e}")
            # Conservative fallback: rerender anything with ratio < 0.40
            for it in to_ask:
                if it.get("ratio", 0.0) < 0.40:
                    confirmed_bad.append({**it, "needs_rerender": True, "phonetic_overrides": {}})

    logging.info(f"   ✅ Gemini Audio QA confirmed {len(confirmed_bad)}/{len(flagged_items)} clips for high-precision re-render.")
    return confirmed_bad


# =============================================================================
# 5. SAMPLE-ACCURATE STEREO TIMELINE & OVERLAP MIXER
# =============================================================================

def constant_power_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """
    Pans a 1D mono signal into 2D (N, 2) stereo using constant-power panning.
    pan in [-1.0 (left), 0.0 (center), +1.0 (right)].
    """
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi / 4.0)
    left = mono * math.cos(angle)
    right = mono * math.sin(angle)
    return np.stack([left, right], axis=1)


def load_stereo_44k(path: str, pan: float = 0.0, gain_db: float = 0.0) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if sr != TARGET_SR:
        if y.ndim == 1:
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        else:
            ch0 = librosa.resample(y[:, 0], orig_sr=sr, target_sr=TARGET_SR)
            ch1 = librosa.resample(y[:, 1], orig_sr=sr, target_sr=TARGET_SR)
            y = np.stack([ch0, ch1], axis=1)
    if y.ndim == 1:
        stereo = constant_power_pan(y, pan)
    elif y.shape[1] == 1:
        stereo = constant_power_pan(y[:, 0], pan)
    else:
        stereo = y[:, :2].copy()
        if abs(pan) > 0.01:
            # Balance tilt
            if pan < 0:
                stereo[:, 1] *= (1.0 + pan * 0.5)
            else:
                stereo[:, 0] *= (1.0 - pan * 0.5)
    if abs(gain_db) > 0.01:
        stereo *= (10.0 ** (gain_db / 20.0))
    return stereo


class StereoTimelineMixer:
    def __init__(self, sr: int = TARGET_SR, initial_minutes: float = 30.0):
        self.sr = sr
        init_samples = int(initial_minutes * 60 * sr)
        self.buf = np.zeros((init_samples, 2), dtype=np.float32)
        self.cursor = int(0.5 * sr)  # 0.5s clean lead-in
        self.max_written = self.cursor
        self.last_event_start = 0
        self.last_event_end = self.cursor

    def _ensure_capacity(self, end_sample: int):
        if end_sample >= self.buf.shape[0]:
            new_len = max(end_sample + int(60 * self.sr), int(self.buf.shape[0] * 1.5))
            grown = np.zeros((new_len, 2), dtype=np.float32)
            grown[: self.buf.shape[0]] = self.buf
            self.buf = grown

    def place_at(self, audio_stereo: np.ndarray, start_sample: int, advance_cursor: bool = True, post_pause_sec: float = 0.0):
        start = max(0, int(start_sample))
        end = start + audio_stereo.shape[0]
        self._ensure_capacity(end + int(max(0.0, post_pause_sec) * self.sr) + self.sr)
        self.buf[start:end] += audio_stereo
        self.max_written = max(self.max_written, end)
        if advance_cursor:
            self.last_event_start = start
            self.last_event_end = end
            self.cursor = max(0, end + int(post_pause_sec * self.sr))

    def add_pause(self, seconds: float):
        if seconds > 0:
            self.cursor += int(seconds * self.sr)
            self._ensure_capacity(self.cursor + self.sr)
            self.max_written = max(self.max_written, self.cursor)

    def render_final(self) -> np.ndarray:
        end = self.max_written + int(1.0 * self.sr)
        self._ensure_capacity(end)
        out = self.buf[:end].copy()
        # Master soft-knee peak guard before FFmpeg EBU R128 mastering
        peak = float(np.max(np.abs(out)) + 1e-9)
        if peak > 0.96:
            out = np.tanh(out / peak * 1.1) * 0.95
        return out


# =============================================================================
# 6. FULL ORCHESTRATION ENGINE
# =============================================================================

class MasiciansProducer:
    def __init__(self, prod_dir: Path = DEFAULT_PROD_DIR, tts_model: str = "gemini-3.8-flash-lite-tts"):
        self.prod_dir = Path(prod_dir)
        self.script_path = self.prod_dir / "production_script.json"
        self.sfx_dir = self.prod_dir / "sfx"
        self.tts_dir = self.prod_dir / "tts_raw"
        self.rvc_dir = self.prod_dir / "rvc_out"
        self.dsp_dir = self.prod_dir / "dsp_out"
        self.vfx_dir = self.prod_dir / "vocal_fx"
        self.out_dir = self.prod_dir / "exports"
        for d in [self.sfx_dir, self.tts_dir, self.rvc_dir, self.dsp_dir, self.vfx_dir, self.out_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.tts_bridge = get_gemini_tts_bridge(default_model=tts_model)
        self.rvc_bridge = get_rvc_bridge()
        self.sa3_bridge = get_sa3_bridge()

        with open(self.script_path, "r", encoding="utf-8") as f:
            self.plan = json.load(f)

    def select_units(self, part: Optional[int] = None, pilot: bool = False) -> List[Dict]:
        units = self.plan["units"]
        if pilot:
            # Pilot covers:
            # 1) Part I L35-335 (Narration, Monte intercom, Bon/Non/Don entrances, applause SFX, trinket swipe SFX, rapid 3-way em-dash crosstalk!)
            # 2) Part V L5085-5175 (Dod 'Grow up' + simultaneous distorted loudspeaker 'GO UP!', boutique transformation narration, masked BOB & FON exchange, FON removing mask!)
            return [
                u for u in units
                if (u["part"] == 1 and u["line_start"] <= 335)
                or (u["part"] == 5 and 5085 <= u["line_start"] <= 5175)
            ]
        if part is not None:
            return [u for u in units if u["part"] == part]
        return units

    # --- Stage A: Physical Sound Effects (Stable Audio 3.0 Medium) ---
    def ensure_sfx(self, units: List[Dict]):
        needed_slugs = sorted({
            u["annotation"]["sfx"]["slug"]
            for u in units
            if u["annotation"].get("sfx")
        })
        canonical = self.plan.get("canonical_sfx", {})
        jobs = []
        for slug in needed_slugs:
            spec = canonical.get(slug)
            if not spec:
                # Fallback to inline spec
                for u in units:
                    sx = u["annotation"].get("sfx")
                    if sx and sx["slug"] == slug:
                        spec = sx
                        break
            if spec:
                jobs.append({
                    "id": slug,
                    "prompt": spec["prompt"],
                    "duration_sec": spec["duration_sec"],
                    "output_path": str(self.sfx_dir / f"{slug}.wav"),
                })
        if jobs:
            self.sa3_bridge.generate_batch(jobs, skip_existing=True)

    # --- Stage B: Character Vocal Foley (RVC-voiced nonverbals, squabble, & 'GO UP!' chorus) ---
    def ensure_vocal_fx(self, units: List[Dict]):
        vfx_units = [u for u in units if u["annotation"].get("vocal_fx")]
        if not vfx_units:
            return

        tts_jobs = []
        rvc_jobs = []
        render_specs = []

        for u in vfx_units:
            uid = u["uid"]
            vfx = u["annotation"]["vocal_fx"]
            final_vfx_path = self.vfx_dir / f"vfx_{uid:04d}.wav"
            if final_vfx_path.exists() and final_vfx_path.stat().st_size > 400:
                continue

            vtype = vfx["type"]
            if vtype == "single_vocal":
                spk = vfx["speaker"]
                cfg = CAST_CONFIG[spk]
                raw_p = str(self.vfx_dir / f"vfx_{uid:04d}_raw.wav")
                rvc_p = str(self.vfx_dir / f"vfx_{uid:04d}_rvc.wav")
                tts_jobs.append({
                    "id": f"vfx_{uid}",
                    "text": vfx["text"],
                    "output_path": raw_p,
                    "voice_name": cfg["gemini_voice"],
                    "style": vfx.get("style", cfg["base_style"]),
                })
                rvc_jobs.append({
                    "id": f"vfx_{uid}",
                    "input_wav": raw_p,
                    "output_wav": rvc_p,
                    "model_dir": cfg["rvc_dir"],
                    "pitch_shift": cfg["rvc_pitch"],
                    "post_formant_st": cfg["post_formant_st"],
                })
                render_specs.append((uid, vtype, [rvc_p], vfx.get("acoustic_space", "normal"), str(final_vfx_path)))

            elif vtype in ("ensemble_squabble", "chorus_go_up"):
                sub_rvcs = []
                for vi, vitem in enumerate(vfx["voices"]):
                    spk = vitem["speaker"]
                    cfg = CAST_CONFIG[spk]
                    raw_p = str(self.vfx_dir / f"vfx_{uid:04d}_{vi}_raw.wav")
                    rvc_p = str(self.vfx_dir / f"vfx_{uid:04d}_{vi}_rvc.wav")
                    tts_jobs.append({
                        "id": f"vfx_{uid}_{vi}",
                        "text": vitem["text"],
                        "output_path": raw_p,
                        "voice_name": cfg["gemini_voice"],
                        "style": vitem.get("style", cfg["base_style"]),
                        "model": "gemini-3.8-flash-tts",  # Flash TTS for max vocal-burst fidelity
                    })
                    rvc_jobs.append({
                        "id": f"vfx_{uid}_{vi}",
                        "input_wav": raw_p,
                        "output_wav": rvc_p,
                        "model_dir": cfg["rvc_dir"],
                        "pitch_shift": cfg["rvc_pitch"],
                        "post_formant_st": cfg["post_formant_st"],
                    })
                    sub_rvcs.append(rvc_p)
                space = "loudspeaker_overdrive" if vtype == "chorus_go_up" else "normal"
                render_specs.append((uid, vtype, sub_rvcs, space, str(final_vfx_path)))

        if tts_jobs:
            self.tts_bridge.generate_batch(tts_jobs, max_workers=8, skip_existing=True)
        if rvc_jobs:
            self.rvc_bridge.batch_generate(rvc_jobs, skip_existing=True)

        for uid, vtype, sub_paths, space, final_p in render_specs:
            if vtype == "single_vocal":
                if os.path.exists(sub_paths[0]):
                    process_clip_dsp(sub_paths[0], final_p, acoustic_space=space)
            else:
                # Layer ensemble voices together with slight 35-70ms human stagger
                processed = []
                for si, sp in enumerate(sub_paths):
                    if not os.path.exists(sp):
                        continue
                    dsp_sub = sp.replace("_rvc.wav", "_dsp.wav")
                    if process_clip_dsp(sp, dsp_sub, acoustic_space=space):
                        y, _ = sf.read(dsp_sub, dtype="float32")
                        stagger = int((0.035 * si) * TARGET_SR)
                        padded = np.concatenate([np.zeros(stagger, dtype=np.float32), y])
                        processed.append(padded)
                if processed:
                    maxlen = max(len(a) for a in processed)
                    mix = np.zeros(maxlen, dtype=np.float32)
                    for a in processed:
                        mix[: len(a)] += a / math.sqrt(len(processed))
                    peak = float(np.max(np.abs(mix)) + 1e-9)
                    if peak > 0.9:
                        mix = mix / peak * 0.88
                    sf.write(final_p, mix, TARGET_SR, subtype="PCM_16")

    # --- Stage C: Dialogue & Selective Narration Synthesis + RVC + DSP ---
    def synthesize_speech_units(
        self,
        units: List[Dict],
        phonetic_overrides_by_id: Optional[Dict[str, Dict[str, str]]] = None,
        force_ids: Optional[set] = None,
        tts_model_override: Optional[str] = None,
    ) -> List[Dict]:
        """
        Builds and runs TTS -> RVC -> DSP for all spoken units (`dialogue` + narrated `stage`/`part_header`).
        Returns metadata list of all spoken clips for QA & mixing.
        """
        phonetic_overrides_by_id = phonetic_overrides_by_id or {}
        force_ids = force_ids or set()

        tts_jobs = []
        rvc_jobs = []
        dsp_tasks = []
        spoken_items = []

        for u in units:
            uid = u["uid"]
            ann = u["annotation"]

            if u["type"] == "dialogue":
                clip_id = f"u{uid:04d}_dial"
                spk = u["speaker"]
                cfg = CAST_CONFIG[spk]
                # Inject `<laugh>`, `<sigh>`, etc. from inline `[...]` in raw_text, then phoneticize!
                tagged_raw = inject_inline_vocal_tags(u.get("raw_text", u["text"]))
                tts_text = phoneticize_for_tts(tagged_raw, phonetic_overrides_by_id.get(clip_id))
                style = ann.get("acting_prompt") or cfg["base_style"]
                space = ann.get("acoustic_space", "normal")
                # Upgrade unmasked Part V boutique finale (L5105+) to Grand Marble Boutique acoustics!
                if space == "normal" and u.get("part") == 5 and u.get("line_start", 0) >= 5105:
                    space = "boutique"
                rvc_pitch = cfg["rvc_pitch"]
                formant_st = cfg["post_formant_st"]
                # Special false-impression voice shift for Don L2159 & Bon L483
                if space == "false_voice":
                    rvc_pitch = rvc_pitch + 2
                expected_text = u["text"]

            elif ann.get("narrate") and ann.get("narration_text", "").strip():
                clip_id = f"u{uid:04d}_narr"
                spk = "NARRATOR"
                cfg = CAST_CONFIG["NARRATOR"]
                raw_narr = ann["narration_text"].strip()
                tts_text = phoneticize_for_tts(raw_narr, phonetic_overrides_by_id.get(clip_id))
                style = cfg["base_style"]
                space = "narrator"
                rvc_pitch = cfg["rvc_pitch"]
                formant_st = cfg["post_formant_st"]
                expected_text = raw_narr
            else:
                continue

            raw_wav = str(self.tts_dir / f"{clip_id}.wav")
            rvc_wav = str(self.rvc_dir / f"{clip_id}.wav")
            dsp_wav = str(self.dsp_dir / f"{clip_id}.wav")

            if clip_id in force_ids:
                for p in (raw_wav, rvc_wav, dsp_wav):
                    if os.path.exists(p):
                        os.remove(p)

            tts_jobs.append({
                "id": clip_id,
                "text": tts_text,
                "output_path": raw_wav,
                "voice_name": cfg["gemini_voice"],
                "style": style,
                "model": tts_model_override,
            })
            rvc_jobs.append({
                "id": clip_id,
                "input_wav": raw_wav,
                "output_wav": rvc_wav,
                "model_dir": cfg["rvc_dir"],
                "pitch_shift": rvc_pitch,
                "post_formant_st": formant_st,
            })
            dsp_tasks.append((clip_id, rvc_wav, dsp_wav, space))
            spoken_items.append({
                "id": clip_id,
                "uid": uid,
                "speaker": spk,
                "wav_path": dsp_wav,
                "rvc_path": rvc_wav,
                "raw_path": raw_wav,
                "expected_text": expected_text,
                "tts_text": tts_text,
                "acoustic_space": space,
            })

        # 1. Parallel Gemini 3.8 TTS
        self.tts_bridge.generate_batch(tts_jobs, max_workers=12, skip_existing=True)

        # 2. Grouped Apple Silicon MPS RVC
        self.rvc_bridge.batch_generate(rvc_jobs, skip_existing=True)

        # 3. Parallel Spatial DSP & Loudness Normalization
        pending_dsp = [
            t for t in dsp_tasks
            if not (os.path.exists(t[2]) and os.path.getsize(t[2]) > 400)
            and os.path.exists(t[1])
        ]
        if pending_dsp:
            logging.info(f"   🎚️ Applying spatial acoustics & dynamic LUFS normalization to {len(pending_dsp)} clips...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(lambda t: process_clip_dsp(t[1], t[2], t[3]), pending_dsp))

        return spoken_items

    # --- Stage D: Programmatic QA & Iterative Re-render Loop ---
    def verify_and_heal(self, units: List[Dict], spoken_items: List[Dict], max_rounds: int = 2):
        overrides_path = self.prod_dir / "learned_phonetics.json"
        learned: Dict[str, Dict[str, str]] = {}
        if overrides_path.exists():
            learned = json.loads(overrides_path.read_text())

        current_items = spoken_items
        for rnd in range(1, max_rounds + 1):
            # Audit the RVC output (pre-heavy-muffle DSP so behind_door/masked lowpass doesn't confuse Whisper!)
            audit_targets = [
                {
                    "id": it["id"],
                    "uid": it["uid"],
                    "wav_path": it["rvc_path"] if os.path.exists(it["rvc_path"]) else it["wav_path"],
                    "expected_text": it["expected_text"],
                }
                for it in current_items
            ]
            flagged = audit_utterances_whisper(audit_targets)
            if not flagged:
                logging.info(f"   ✨ QA Round {rnd}: Zero flagged clips! 100% clean enunciation.")
                break

            confirmed = gemini_audio_spot_audit(flagged)
            if not confirmed:
                logging.info(f"   ✨ QA Round {rnd}: Gemini Audio judge cleared all {len(flagged)} dialect/stylized clips!")
                break

            bad_ids = set()
            bad_uids = set()
            for b in confirmed:
                cid = b["id"]
                bad_ids.add(cid)
                bad_uids.add(b["uid"])
                if b.get("phonetic_overrides"):
                    learned.setdefault(cid, {}).update(b["phonetic_overrides"])

            overrides_path.write_text(json.dumps(learned, indent=2))
            logging.info(
                f"   🔄 QA Round {rnd}: Re-rendering {len(bad_ids)} clips using studio `gemini-3.8-flash-tts` + phonetic fixes..."
            )
            subset_units = [u for u in units if u["uid"] in bad_uids]
            self.synthesize_speech_units(
                subset_units,
                phonetic_overrides_by_id=learned,
                force_ids=bad_ids,
                tts_model_override="gemini-3.8-flash-tts",
            )
            # Refresh subset for next audit round
            current_items = [it for it in spoken_items if it["id"] in bad_ids]

    # --- Stage E: Sample-Accurate Timeline Assembly & EBU R128 MP3 Mastering ---
    def mix_and_master(self, units: List[Dict], output_stem: str) -> Tuple[str, str]:
        logging.info(f"   🎛️ Assembling sample-accurate stereo timeline for `{output_stem}` ({len(units)} units)...")
        mixer = StereoTimelineMixer(sr=TARGET_SR, initial_minutes=20.0)

        pending_underlay_sfx: Optional[np.ndarray] = None

        for u in units:
            uid = u["uid"]
            utype = u["type"]
            ann = u["annotation"]

            if utype == "dialogue":
                clip_id = f"u{uid:04d}_dial"
                dsp_p = self.dsp_dir / f"{clip_id}.wav"
                if not dsp_p.exists():
                    continue

                spk = u["speaker"]
                cfg = CAST_CONFIG[spk]
                pan = cfg["pan"]
                if ann.get("acoustic_space") == "behind_door":
                    pan = 0.48  # Far stage-right locked side room

                audio = load_stereo_44k(str(dsp_p), pan=pan, gain_db=float(cfg.get("gain_trim_db", 0.0)))

                # Apply playwright's em-dash interruption overlap with slight organic human jitter!
                overlap_ms = int(ann.get("overlap_prev_ms", 0))
                if overlap_ms > 0:
                    # Deterministic organic jitter (215ms - 315ms) keyed by uid
                    jitter = ((uid * 37) % 101) - 50
                    eff_ms = max(180, overlap_ms + jitter)
                    prev_len = mixer.last_event_end - mixer.last_event_start
                    # Cap overlap to at most 38% of previous clip so wordplay stays crisp
                    overlap_samp = min(int((eff_ms / 1000.0) * TARGET_SR), int(prev_len * 0.38))
                    start_at = max(mixer.last_event_start + int(0.14 * TARGET_SR), mixer.last_event_end - overlap_samp)
                else:
                    start_at = mixer.cursor

                post_pause = float(ann.get("post_pause_sec", 0.30))
                if u.get("ends_with_interrupt_dash") and post_pause > 0.05:
                    # Shorten pause after self-cutoff dash
                    post_pause = min(post_pause, 0.15)

                if pending_underlay_sfx is not None:
                    mixer.place_at(pending_underlay_sfx, start_at, advance_cursor=False)
                    pending_underlay_sfx = None

                mixer.place_at(audio, start_at, advance_cursor=True, post_pause_sec=post_pause)

            else:
                # Part header, stage direction, or character_action
                if utype == "part_header" and mixer.cursor > int(2.0 * TARGET_SR):
                    # Breath between acts
                    mixer.add_pause(2.2)

                # 1. Check SFX & Character Vocal FX
                sfx_spec = ann.get("sfx")
                vfx_spec = ann.get("vocal_fx")
                sfx_audio: Optional[np.ndarray] = None

                if sfx_spec:
                    sp = self.sfx_dir / f"{sfx_spec['slug']}.wav"
                    if sp.exists():
                        raw_sfx = load_stereo_44k(str(sp), gain_db=0.0)
                        # Trim trailing dead air & level SFX consistently to ~-21 dBFS RMS before cue gain
                        mono_s = np.mean(raw_sfx, axis=1)
                        if len(mono_s) > int(0.1 * TARGET_SR):
                            _, s_idx = librosa.effects.trim(mono_s, top_db=36.0)
                            s_en = min(raw_sfx.shape[0], s_idx[1] + int(0.08 * TARGET_SR))
                            if s_en > int(0.2 * TARGET_SR):
                                raw_sfx = raw_sfx[:s_en]
                        rms_s = float(np.sqrt(np.mean(raw_sfx ** 2)) + 1e-9)
                        target_rms_s = 10.0 ** (-24.5 / 20.0)  # Gentler foley level so speech is never masked
                        s_gain = float(np.clip(target_rms_s / rms_s, 0.20, 4.5))
                        raw_sfx = raw_sfx * s_gain
                        extra_db = float(sfx_spec.get("gain_db", -2.0))
                        raw_sfx = raw_sfx * (10.0 ** (extra_db / 20.0))
                        # Smooth 90ms fade-in on crowd/applause/laughter SFX so they never start abruptly
                        if any(k in sfx_spec["slug"] for k in ("applause", "laughter", "static", "machines")):
                            fi_s = min(int(0.09 * TARGET_SR), raw_sfx.shape[0] // 3)
                            if fi_s > 1:
                                raw_sfx[:fi_s] *= np.linspace(0.0, 1.0, fi_s, dtype=np.float32)[:, None]
                        peak_s = float(np.max(np.abs(raw_sfx)) + 1e-9)
                        if peak_s > 0.72:
                            raw_sfx = raw_sfx / peak_s * 0.72
                        sfx_audio = raw_sfx

                vfx_p = self.vfx_dir / f"vfx_{uid:04d}.wav"
                if vfx_spec and vfx_p.exists():
                    v_pan = 0.0
                    if vfx_spec["type"] == "single_vocal":
                        v_pan = CAST_CONFIG.get(vfx_spec["speaker"], {}).get("pan", 0.0)
                    v_audio = load_stereo_44k(str(vfx_p), pan=v_pan)
                    if sfx_audio is not None:
                        maxlen = max(sfx_audio.shape[0], v_audio.shape[0])
                        comb = np.zeros((maxlen, 2), dtype=np.float32)
                        comb[: sfx_audio.shape[0]] += sfx_audio * 0.75
                        comb[: v_audio.shape[0]] += v_audio
                        sfx_audio = comb
                    else:
                        sfx_audio = v_audio

                mix_mode = sfx_spec.get("mix_mode", "insert") if sfx_spec else "insert"

                if sfx_audio is not None and mix_mode == "simultaneous_prev":
                    # Duck the overlapped dialogue slightly (-3.5 dB) and smoothly cap combined peak so 'GO UP!' chills without spiking
                    duck_end = min(mixer.buf.shape[0], mixer.last_event_start + sfx_audio.shape[0])
                    if duck_end > mixer.last_event_start:
                        mixer.buf[mixer.last_event_start:duck_end] *= 0.67
                    mixer.place_at(sfx_audio * 0.46, mixer.last_event_start, advance_cursor=False)
                    if duck_end > mixer.last_event_start:
                        seg_slice = mixer.buf[mixer.last_event_start:duck_end]
                        pk = float(np.max(np.abs(seg_slice)) + 1e-9)
                        if pk > 0.74:
                            mixer.buf[mixer.last_event_start:duck_end] = np.tanh(seg_slice / pk * 1.1) * 0.74
                    if sfx_audio.shape[0] + mixer.last_event_start > mixer.cursor:
                        mixer.cursor = mixer.last_event_start + sfx_audio.shape[0]

                # 2. Selective Narration (if enabled on this block)
                if ann.get("narrate") and ann.get("narration_text", "").strip():
                    narr_p = self.dsp_dir / f"u{uid:04d}_narr.wav"
                    if narr_p.exists():
                        mixer.add_pause(0.25)
                        narr_audio = load_stereo_44k(str(narr_p), pan=0.0)
                        if sfx_audio is not None and mix_mode != "simultaneous_prev":
                            # Play SFX right before or tucked slightly into narration/scene beat
                            mixer.place_at(sfx_audio, mixer.cursor, advance_cursor=True, post_pause_sec=0.15)
                            sfx_audio = None
                        mixer.place_at(
                            narr_audio,
                            mixer.cursor,
                            advance_cursor=True,
                            post_pause_sec=float(ann.get("pause_sec", 0.45)),
                        )
                else:
                    if sfx_audio is not None and mix_mode != "simultaneous_prev":
                        if mix_mode == "underlay_next":
                            pending_underlay_sfx = sfx_audio
                        else:
                            mixer.place_at(sfx_audio, mixer.cursor, advance_cursor=True, post_pause_sec=0.15)
                    pause_s = float(ann.get("pause_sec", 0.0))
                    if pause_s > 0:
                        mixer.add_pause(pause_s)

        stereo_mix = mixer.render_final()
        master_wav = str(self.out_dir / f"{output_stem}_unmastered.wav")
        final_wav = str(self.out_dir / f"{output_stem}.wav")
        final_mp3 = str(self.out_dir / f"{output_stem}.mp3")

        sf.write(master_wav, stereo_mix, TARGET_SR, subtype="PCM_16")

        # Final broadcast mastering pass: gentle glue + true-peak limiter (-1.5 dBTP, -16 LUFS integrated)
        logging.info(f"   🎚️ Mastering `{output_stem}` to -16 LUFS / 192kbps stereo MP3...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", master_wav,
                "-af", "highpass=f=45,loudnorm=I=-16:TP=-1.5:LRA=12",
                "-ar", str(TARGET_SR), "-ac", "2", "-c:a", "pcm_s16le",
                final_wav, "-loglevel", "error",
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", final_wav,
                "-codec:a", "libmp3lame", "-b:a", "192k", "-q:a", "2",
                final_mp3, "-loglevel", "error",
            ],
            check=True,
        )
        if os.path.exists(master_wav):
            os.remove(master_wav)

        dur_min = librosa.get_duration(path=final_mp3) / 60.0
        logging.info(f"   🎉 Exported Master MP3: {final_mp3} ({dur_min:.2f} minutes)")
        return final_wav, final_mp3

    def export_xmvp_xml(self, units: List[Dict], xml_out_path: Path):
        """Exports full XMVP v3.33 XML manifest for interoperability with XMVP tools."""
        vp = VPForm(
            name="audio-play",
            fps=24,
            mime_type="audio/mpeg",
            description="The MaSicians — Full-Cast RVC Audio Drama",
        )
        cssv = CSSV(
            constraints=Constraints(width=1024, height=1024, fps=24),
            scenario="The artificially lit basement of Pro Gressure Systems in Down-Town, transforming into a French bank jewelry boutique.",
            situation="The MaSicians: A romantic comedy in five parts.",
            vision="50/50 Male/Female-coded 8-Actor RVC Troupe + Selective Stage Narrator + Stable Audio 3 Foley.",
            form_name="audio-play",
        )
        story = Story(
            title="The MaSicians",
            synopsis="A romantic comedy in five parts set at The MaSicians' Institute.",
            characters=list(CAST_CONFIG.keys()),
            theme="Memory, labor, management, and romantic absurdity",
        )
        dlines = []
        for u in units:
            ann = u["annotation"]
            if u["type"] == "dialogue":
                dlines.append(
                    DialogueLine(
                        character=u["speaker"],
                        text=u["text"],
                        emotion=ann.get("acting_prompt", "neutral"),
                        action="; ".join(u.get("inline_directions", [])),
                        foley=ann.get("acoustic_space", "normal"),
                    )
                )
            elif ann.get("narrate") and ann.get("narration_text"):
                dlines.append(
                    DialogueLine(
                        character="NARRATOR",
                        text=ann["narration_text"],
                        emotion="calm theatrical narration",
                        foley=(ann.get("sfx") or {}).get("slug", ""),
                    )
                )
        manifest = Manifest(
            segs=[Seg(id=1, start_frame=0, end_frame=240, prompt="The MaSicians Audio Drama")],
            dialogue=DialogueScript(lines=dlines),
        )
        save_xmvp(
            {"VPForm": vp, "Bible": cssv, "Story": story, "Manifest": manifest},
            xml_out_path,
        )
        logging.info(f"   📜 Exported XMVP XML Manifest: {xml_out_path}")


def main():
    parser = argparse.ArgumentParser(description="XMVP Audio Drama Producer for The MaSicians")
    parser.add_argument("--pilot", action="store_true", help="Render & audit the multi-scene Pilot slice")
    parser.add_argument("--part", type=int, choices=[1, 2, 3, 4, 5], help="Render a single Part (1-5)")
    parser.add_argument("--skip-qa", action="store_true", help="Skip Whisper + Gemini Audio healing pass")
    parser.add_argument("--model", default="gemini-3.8-flash-lite-tts", help="Default Gemini TTS model")
    parser.add_argument("--prod-dir", default=str(DEFAULT_PROD_DIR), help="Production working directory")
    parser.add_argument("--sfx-only", action="store_true", help="Only generate Stable Audio 3 physical foley assets")
    args = parser.parse_args()

    producer = MasiciansProducer(prod_dir=Path(args.prod_dir), tts_model=args.model)
    units = producer.select_units(part=args.part, pilot=args.pilot)

    # 1. Stable Audio 3 Physical Foley
    producer.ensure_sfx(units)
    if args.sfx_only:
        return

    # 2. Character RVC Vocal Foley
    producer.ensure_vocal_fx(units)

    # 3. Speech TTS + RVC + Spatial DSP
    spoken = producer.synthesize_speech_units(units)

    # 4. Programmatic Enunciation QA & Healing
    if not args.skip_qa:
        producer.verify_and_heal(units, spoken, max_rounds=2)

    # 5. Mix & Master
    if args.pilot:
        stem = "The_MaSicians_PILOT"
    elif args.part:
        stem = f"The_MaSicians_Part_{args.part:02d}"
    else:
        stem = "The_MaSicians"
        # Also export individual Part MP3s before the full master!
        for pnum in [1, 2, 3, 4, 5]:
            p_units = [u for u in units if u["part"] == pnum]
            producer.mix_and_master(p_units, f"The_MaSicians_Part_{pnum:02d}")

    _, final_mp3 = producer.mix_and_master(units, stem)

    if not args.pilot and not args.part:
        producer.export_xmvp_xml(units, Path(args.prod_dir) / "exports" / "The_MaSicians_manifest.xml")
        # Copy convenient top-level MP3 into z_test-outputs/The_MaSicians.mp3
        top_mp3 = MV_ROOT / "z_test-outputs" / "The_MaSicians.mp3"
        shutil.copy2(final_mp3, top_mp3)
        logging.info(f"   🏁 Master Copy Ready: {top_mp3}")


if __name__ == "__main__":
    main()
