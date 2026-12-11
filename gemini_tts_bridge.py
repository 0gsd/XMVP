#!/usr/bin/env python3
"""
gemini_tts_bridge.py
--------------------
XMVP Bridge for Gemini 3.8 TTS (`gemini-3.8-flash-lite-tts` & `gemini-3.8-flash-tts`)
using the v1beta Interactions API (`POST /v1beta/interactions`) with:
  - `speech_metadata.style` turn-level acting control (never read aloud!)
  - `<inline vocal tags>` (`<sigh>`, `<laugh>`, `<cough>`, `<sob>`, `<snort>`, etc.)
  - Thread-safe rotation across all pooled API keys (`ACTION_KEYS_LIST` + `TEXT_KEYS_LIST`)
  - Parallel batch synthesis with automatic key failover & backoff.
"""

import base64
import concurrent.futures
import itertools
import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from mvp_shared import load_api_keys, load_text_keys

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

# Map common playwright inline stage brackets to official Gemini 3.8 TTS vocal burst tags
INLINE_VOCAL_TAG_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:crying harder|sobbing|sobs)\b", re.I), "<sob>"),
    (re.compile(r"\b(?:crying|cries)\b", re.I), "<cry>"),
    (re.compile(r"\b(?:laughing angrily|manic chuckles|cackles|cackling)\b", re.I), "<cackle>"),
    (re.compile(r"\b(?:giggling|giggles)\b", re.I), "<giggle>"),
    (re.compile(r"\b(?:nervous laugh|chuckles|chuckling|forced compression laugh)\b", re.I), "<chuckle>"),
    (re.compile(r"\b(?:laughs|laughing)\b", re.I), "<laugh>"),
    (re.compile(r"\b(?:snorts|snorting)\b", re.I), "<snort>"),
    (re.compile(r"\b(?:snickers|snickering)\b", re.I), "<snicker>"),
    (re.compile(r"\b(?:sighs earnestly|sighs|sighing|deeper sigh)\b", re.I), "<sigh>"),
    (re.compile(r"\b(?:exhales very loudly|exhausts a deep breath|taking a deep breath)\b", re.I), "<heavy breath> <exhales>"),
    (re.compile(r"\b(?:coughs|coughing)\b", re.I), "<cough>"),
    (re.compile(r"\b(?:clears throat[^]]*)\b", re.I), "<throat-clearing>"),
    (re.compile(r"\b(?:clucks in disgust|tsk)\b", re.I), "<tsk>"),
    (re.compile(r"\b(?:retches[^]]*|suppressed retching[^]]*)\b", re.I), "<cough> <groan>"),
    (re.compile(r"\b(?:gasps|gasping)\b", re.I), "<gasp>"),
    (re.compile(r"\b(?:groans|groaning)\b", re.I), "<groan>"),
    (re.compile(r"\b(?:whispers|whispering[^]]*)\b", re.I), "<whispers>"),
]

# Words to strip from speech_metadata.style so we never trigger speaker-identity drift
_STYLE_FORBIDDEN_RE = re.compile(
    r"\b(?:male|female|man|woman|boy|girl|old|young|middle-aged|elderly|"
    r"monte|monty|non|nawn|bon|bone|don|dawn|ponchen|dahle|dolly|dob|dawb|"
    r"fon|fawn|nob|nohb|bob|dod|doad|british|english|american)\b",
    re.I,
)


def sanitize_style(style: Optional[str]) -> str:
    """Keep turn-level style short, expressive, and free of immutable speaker identity nouns."""
    if not style:
        return ""
    cleaned = _STYLE_FORBIDDEN_RE.sub("", style)
    cleaned = re.sub(r"^(?:say|deliver|speak|speaking|in a|with a|like a|like an)\s+", "", cleaned.strip(), flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    # Cap length to ~10 words per Gemini 3.8 TTS best practices
    words = cleaned.split()
    if len(words) > 12:
        cleaned = " ".join(words[:12])
    return cleaned


def inject_inline_vocal_tags(raw_text: str) -> str:
    """
    Converts inline `[Laughs.]`, `[Sighs.]`, `[Clears throat.]`, etc. inside raw_text
    into official Gemini 3.8 TTS `<laugh>`, `<sigh>`, `<throat-clearing>` angle-bracket tags,
    while stripping non-vocal stage directions (`[Looks at BON.]`, `[Points to door.]`).
    """
    def _replace_bracket(match: re.Match) -> str:
        inner = match.group(1).strip()
        # Check for pause inside inline bracket
        if re.fullmatch(r"(?:short\s+)?pause\.?", inner, re.I):
            return " <short pause> "
        if re.fullmatch(r"(?:long|deep|dramatic|charged|tense)\s+pause\.?", inner, re.I):
            return " <long pause> "
        tags = []
        for pat, tag in INLINE_VOCAL_TAG_PATTERNS:
            if pat.search(inner):
                tags.append(tag)
                break
        return (" " + " ".join(tags) + " ") if tags else " "

    out = re.sub(r"\[(.*?)\]", _replace_bracket, raw_text, flags=re.DOTALL)
    out = re.sub(r"[*#]", "", out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r" *\n *", "\n", out).strip()
    return out


class GeminiTTSBridge:
    def __init__(self, default_model: str = "gemini-3.8-flash-lite-tts"):
        self.default_model = default_model
        ak = load_api_keys()
        tk = load_text_keys()
        self.keys = list(dict.fromkeys(ak + tk))
        if not self.keys:
            env_k = os.environ.get("GEMINI_API_KEY", "")
            if env_k:
                self.keys = [k.strip() for k in env_k.split(",") if k.strip()]
        if not self.keys:
            logging.warning("GeminiTTSBridge: No Gemini API keys found!")
        else:
            shuffled = self.keys[:]
            random.shuffle(shuffled)
            self._key_cycle = itertools.cycle(shuffled)
        self._lock = threading.Lock()

    def _next_key(self) -> Optional[str]:
        if not self.keys:
            return None
        with self._lock:
            return next(self._key_cycle)

    def generate(
        self,
        text: str,
        output_path: str,
        voice_name: str = "Kore",
        style: str = "",
        model: Optional[str] = None,
        max_retries: int = 6,
    ) -> bool:
        """
        Synthesizes `text` into a 24kHz mono WAV file at `output_path`.
        Uses `speech_metadata.style` so acting directions are NEVER spoken aloud.
        """
        if not self.keys:
            logging.error("GeminiTTSBridge: Cannot synthesize without API keys.")
            return False

        target_model = model or self.default_model
        clean_style = sanitize_style(style)

        content_item: Dict = {
            "type": "text",
            "text": text,
        }
        if clean_style:
            content_item["annotations"] = [
                {
                    "type": "speech_metadata",
                    "style": clean_style,
                }
            ]

        payload = {
            "model": target_model,
            "input": [
                {
                    "type": "user_input",
                    "content": [content_item],
                }
            ],
            "response_format": {"type": "audio"},
            "generation_config": {
                "speech_config": [{"voice": voice_name}],
            },
        }

        for attempt in range(max_retries):
            key = self._next_key()
            if not key:
                return False
            try:
                res = requests.post(
                    INTERACTIONS_URL,
                    headers={
                        "x-goog-api-key": key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=45,
                )
                if res.status_code == 200:
                    data = res.json()
                    audio_b64 = None
                    for step in data.get("steps", []):
                        if step.get("type") == "model_output":
                            for c in step.get("content", []):
                                if c.get("type") == "audio" and c.get("data"):
                                    audio_b64 = c["data"]
                    if audio_b64:
                        raw_bytes = base64.b64decode(audio_b64)
                        if len(raw_bytes) > 200:
                            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                            with open(output_path, "wb") as wf:
                                wf.write(raw_bytes)
                            return True
                    logging.warning(f"GeminiTTSBridge: Empty audio payload on attempt {attempt + 1}")
                elif res.status_code in (429, 500, 502, 503, 504):
                    sleep_s = min(12.0, 0.8 * (1.7 ** attempt) + random.uniform(0.05, 0.4))
                    time.sleep(sleep_s)
                    continue
                else:
                    logging.error(
                        f"GeminiTTSBridge HTTP {res.status_code} ({voice_name}): {res.text[:220]}"
                    )
                    # If style caused a 400 error, retry once without style
                    if res.status_code == 400 and "annotations" in content_item:
                        content_item.pop("annotations", None)
                        continue
                    time.sleep(0.5)
            except Exception as e:
                logging.warning(f"GeminiTTSBridge exception (attempt {attempt + 1}): {e}")
                time.sleep(1.0 + attempt * 0.5)

        return False

    def generate_batch(
        self,
        jobs: List[Dict],
        max_workers: int = 12,
        skip_existing: bool = True,
    ) -> Dict[str, bool]:
        """
        Synthesizes a batch of jobs concurrently across the pooled keys.
        Each job dict: {"id": str, "text": str, "output_path": str, "voice_name": str, "style": str, "model": optional str}
        Returns {job["id"]: bool}.
        """
        results: Dict[str, bool] = {}
        pending = []
        for j in jobs:
            out_p = j["output_path"]
            if skip_existing and os.path.exists(out_p) and os.path.getsize(out_p) > 400:
                results[str(j["id"])] = True
            else:
                pending.append(j)

        if not pending:
            return results

        logging.info(f"   ☁️  GeminiTTSBridge: Synthesizing {len(pending)} utterances across {min(max_workers, max(1, len(self.keys)))} workers...")

        def _worker(job: Dict) -> Tuple[str, bool]:
            ok = self.generate(
                text=job["text"],
                output_path=job["output_path"],
                voice_name=job.get("voice_name", "Kore"),
                style=job.get("style", ""),
                model=job.get("model"),
            )
            return str(job["id"]), ok

        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(self.keys)))) as ex:
            futs = [ex.submit(_worker, j) for j in pending]
            for fut in concurrent.futures.as_completed(futs):
                jid, ok = fut.result()
                results[jid] = ok
                done_cnt += 1
                if done_cnt % 50 == 0 or done_cnt == len(pending):
                    logging.info(f"      [TTS Progress] {done_cnt}/{len(pending)} complete")

        return results


_BRIDGE: Optional[GeminiTTSBridge] = None


def get_gemini_tts_bridge(default_model: str = "gemini-3.8-flash-lite-tts") -> GeminiTTSBridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = GeminiTTSBridge(default_model=default_model)
    return _BRIDGE
