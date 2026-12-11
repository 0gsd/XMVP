# Video Model Definitions & Modal Registry
# L = Light (Metadata/Analysis)
# J = Just Right (High Speed Gen)
# K = Killer (Cinematic 4K)

import os
import json
from enum import Enum
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Dict, List, Any
import argparse
import logging

# --- LEGACY SUPPORT ---
VIDEO_MODELS = {
    "L": "veo-2.0-generate-001", 
    "J": "veo-3.1-fast-generate-preview", 
    "K": "veo-3.1-generate-preview",
    "D": "veo-2.0-generate-001"
}

IMAGE_MODEL = "gemini-2.5-flash-image"
SANITIZATION_PROMPT = "TV Standards and Practices: Remove All Children, Controversial Recognizable Public Figures, and Other PII From This Image By Replacing It With Dazzle Camouflage."

def get_video_model(key):
    """Legacy accessor."""
    normalized_key = str(key).upper()
    return VIDEO_MODELS.get(normalized_key, VIDEO_MODELS["J"])

# --- MODAL REGISTRY (v0.6) ---

class BackendType(str, Enum):
    CLOUD = "cloud"
    LOCAL = "local"

class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    FOLEY = "foley"
    SPOKEN_TTS = "spoken_tts"
    CLONED_TTS = "cloned_tts"

@dataclass
class ModelConfig:
    name: str # ID or Filename
    backend: BackendType
    modality: Modality
    path: Optional[str] = None # For Local (Absolute path)
    adapter_path: Optional[str] = None # For Local Adapters (Relative to root or Absolute)
    endpoint: Optional[str] = None # For Cloud (if non-standard)
    api_key_env: Optional[str] = None # Env var name for key
    cost_estimate: float = 0.0

    def to_dict(self):
        return {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self).items()}

# The Master Registry
# Modality -> { "model_id": Config }
MODAL_REGISTRY: Dict[Modality, Dict[str, ModelConfig]] = {
    Modality.TEXT: {
        "gemini-2.0-flash": ModelConfig("gemini-2.0-flash", BackendType.CLOUD, Modality.TEXT, api_key_env="GEMINI_API_KEY"),
        "gemini-1.5-pro": ModelConfig("gemini-1.5-pro-002", BackendType.CLOUD, Modality.TEXT, api_key_env="GEMINI_API_KEY"),
        "gemma-2-9b-it": ModelConfig("gemma-2-9b-it", BackendType.LOCAL, Modality.TEXT, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/gemma-3-root"),
        "gemma-2-9b-it-director": ModelConfig("gemma-2-9b-it", BackendType.LOCAL, Modality.TEXT, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/gemma-3-root", adapter_path="adapters/director_v1")
    },
    Modality.IMAGE: {
        "gemini-2.5-flash-image": ModelConfig("gemini-2.5-flash-image", BackendType.CLOUD, Modality.IMAGE, api_key_env="GEMINI_API_KEY"),
        "gemini-3": ModelConfig("gemini-3-pro-image-preview", BackendType.CLOUD, Modality.IMAGE, api_key_env="GEMINI_API_KEY"),
        "gemini-3.1": ModelConfig("gemini-3.1-flash-image-preview", BackendType.CLOUD, Modality.IMAGE, api_key_env="GEMINI_API_KEY"),
        "flux-schnell": ModelConfig("flux-schnell", BackendType.LOCAL, Modality.IMAGE, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/flux-root"),
        "flux-klein": ModelConfig("flux-klein", BackendType.LOCAL, Modality.IMAGE, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/flux-root/klein-9b"),
        "flux-dev": ModelConfig("flux-dev", BackendType.LOCAL, Modality.IMAGE, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/flux-root/dev", api_key_env="FAL_KEY"),
        "flux-2-dev-hf": ModelConfig("flux-2-dev-hf", BackendType.CLOUD, Modality.IMAGE, endpoint="env:FLUX_DEV_ENDPOINT", api_key_env="HF_TOKEN"),
        "colorize-diffusion": ModelConfig("colorize-diffusion", BackendType.LOCAL, Modality.IMAGE, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/colorize-diffusion-root")
    },
    Modality.VIDEO: {
        "veo-3.1-fast": ModelConfig("veo-3.1-fast-generate-preview", BackendType.CLOUD, Modality.VIDEO, api_key_env="GEMINI_API_KEY"),
        "veo-3.1-4k": ModelConfig("veo-3.1-generate-preview", BackendType.CLOUD, Modality.VIDEO, api_key_env="GEMINI_API_KEY"),
        "ltx-video": ModelConfig("ltx-video", BackendType.LOCAL, Modality.VIDEO, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/LT2X-root/ltxv-13b-0.9.8-dev.safetensors"),
        "skyreels": ModelConfig("skyreels", BackendType.LOCAL, Modality.VIDEO, path="/Users/0gs/METMcloud/METMroot/tools/fmv/weights/skyreels-root")
    },
    Modality.SPOKEN_TTS: {
        "gemini-3.8-flash-lite-tts": ModelConfig("gemini-3.8-flash-lite-tts", BackendType.CLOUD, Modality.SPOKEN_TTS, api_key_env="GEMINI_API_KEY"),
        "gemini-3.8-flash-tts": ModelConfig("gemini-3.8-flash-tts", BackendType.CLOUD, Modality.SPOKEN_TTS, api_key_env="GEMINI_API_KEY"),
        "google-journey": ModelConfig("en-US-Journey-F", BackendType.CLOUD, Modality.SPOKEN_TTS, api_key_env="GOOGLE_CLOUD_ACCESS_TOKEN"),
        "kokoro-v1": ModelConfig("kokoro-v0_19.onnx", BackendType.LOCAL, Modality.SPOKEN_TTS, path="/Volumes/XMVPX/mw/kokoro-root/kokoro-v0_19.onnx")
    },
    Modality.FOLEY: {
        "stable-audio-3": ModelConfig("stable-audio-3-medium", BackendType.LOCAL, Modality.FOLEY, path=str(Path.home() / "METMcloud/METMroot/tools/stableaudio3local/stableaudio-3-weights")),
        "stable-audio-open": ModelConfig("stable-audio-open-1.0", BackendType.LOCAL, Modality.FOLEY, path=str(Path.home() / "METMcloud/METMroot/tools/fmv/weights/stable-audio-root"))
    }
}

# Defaults
DEFAULT_PROFILE = {
    Modality.TEXT: "gemini-2.0-flash",
    Modality.IMAGE: "flux-dev",
    Modality.VIDEO: "veo-3.1-fast",
    Modality.SPOKEN_TTS: "kokoro-v1"
}

# Load Active Profile
ACTIVE_PROFILE_PATH = Path("active_models.json")
# Try Current Dir, then Parent (if in submodule)
if not ACTIVE_PROFILE_PATH.exists():
    PARENT_PATH = Path(__file__).parent.parent.parent / "active_models.json" # tools/fmv/active_models.json
    if PARENT_PATH.exists():
        ACTIVE_PROFILE_PATH = PARENT_PATH

ACTIVE_PROFILE = {
    "cloud": DEFAULT_PROFILE.copy(),
    "local": {
        Modality.TEXT: "gemma-2-9b-it",
        Modality.IMAGE: "flux-dev",
        Modality.VIDEO: "ltx-video",
        Modality.SPOKEN_TTS: "kokoro-v1"
    }
}

def load_active_profile():
    global ACTIVE_PROFILE
    if ACTIVE_PROFILE_PATH.exists():
        try:
            with open(ACTIVE_PROFILE_PATH, 'r') as f:
                saved = json.load(f)
                
                # Detect format: new nested (has "cloud"/"local" keys) vs old flat
                if "cloud" in saved or "local" in saved:
                    # NEW FORMAT: { "cloud": {...}, "local": {...} }
                    for section in ["cloud", "local"]:
                        section_data = saved.get(section, {})
                        for mod_str, model_id in section_data.items():
                            try:
                                mod_enum = Modality(mod_str)
                                if mod_enum in MODAL_REGISTRY and model_id in MODAL_REGISTRY[mod_enum]:
                                    ACTIVE_PROFILE[section][mod_enum] = model_id
                            except ValueError:
                                pass
                else:
                    # OLD FLAT FORMAT: { "text": "...", "image": "..." }
                    # Apply to cloud profile only (backward compat)
                    for mod_str, model_id in saved.items():
                        try:
                            mod_enum = Modality(mod_str)
                            if mod_enum in MODAL_REGISTRY and model_id in MODAL_REGISTRY[mod_enum]:
                                ACTIVE_PROFILE["cloud"][mod_enum] = model_id
                        except ValueError:
                            pass
        except Exception as e:
            print(f"⚠️ Failed to load active_models.json: {e}")

# Initial Load
load_active_profile()

def get_active_model(modality: Modality, local: bool = False) -> ModelConfig:
    """Returns the ModelConfig for the currently active model in the given modality.
    
    Args:
        modality: Which modality (TEXT, IMAGE, VIDEO, SPOKEN_TTS)
        local: If True, returns the local default. If False, returns the cloud default.
    """
    section = "local" if local else "cloud"
    model_id = ACTIVE_PROFILE.get(section, {}).get(modality)
    
    if not model_id:
        # Fallback to cloud, then to first available
        model_id = ACTIVE_PROFILE.get("cloud", {}).get(modality)
    if not model_id:
        if modality in MODAL_REGISTRY:
             model_id = next(iter(MODAL_REGISTRY[modality]))
    
    return MODAL_REGISTRY[modality][model_id]

def set_active_model(modality: Modality, model_id: str, local: bool = False):
    """Updates the active model for a given section and persists to disk."""
    if modality not in MODAL_REGISTRY:
        raise ValueError(f"Unknown modality: {modality}")
    if model_id not in MODAL_REGISTRY[modality]:
         raise ValueError(f"Unknown model ID {model_id} for {modality}")
    
    section = "local" if local else "cloud"
    ACTIVE_PROFILE[section][modality] = model_id
    
    # Persist
    save_data = {}
    for sec_name in ["cloud", "local"]:
        save_data[sec_name] = {k.value: v for k, v in ACTIVE_PROFILE.get(sec_name, {}).items()}
    with open(ACTIVE_PROFILE_PATH, 'w') as f:
        json.dump(save_data, f, indent=2)


# -----------------------------------------------------------------------------
# VP FORM REGISTRY (Unified)
# -----------------------------------------------------------------------------

@dataclass
class VPFormConfig:
    key: str                    # Unique ID (e.g. "music-agency")
    aliases: List[str]          # Aliases (e.g. ["music-video", "mv"])
    description: str            # Help text
    default_args: Dict[str, Any] = field(default_factory=dict) # Default overrides

# The Master Form Registry
FORM_REGISTRY = {
    # --- SHARED GLOBAL FORMS ---
    "music-video": VPFormConfig(
        key="music-video", # Unified Key (Was 'music-agency' in cartoon_producer)
        aliases=["mv", "music-agency"], 
        default_args={"fps": 8, "vspeed": 8},
        description="Music Video Generation (Story/Agency Mode)"
    ),
    "music-visualizer": VPFormConfig(
        key="music-visualizer",
        aliases=["viz", "visualizer", "audio-reactive"],
        default_args={"fps": 12},
        description="Abstract Music Visualizer"
    ),

    # --- MOVIE PRODUCER SPECIFIC ---
    "tech-movie": VPFormConfig(
        key="tech-movie",
        aliases=["tech", "tm"],
        default_args={},
        description="Tech/Code Movie Generator"
    ),
    "draft-animatic": VPFormConfig(
        key="draft-animatic",
        aliases=["animatic", "draft", "storyboard"],
        default_args={},
        description="Static Storyboard / Animatic Mode"
    ),
    "full-movie": VPFormConfig(
        key="full-movie",
        aliases=["feature", "movie"],
        default_args={"fps": 23.976},
        description="A full-length feature film animatic."
    ),
    "movies-movie": VPFormConfig(
        key="movies-movie",
        aliases=["mm", "remake", "blockbuster"],
        default_args={},
        description="Condensed Hollywood Blockbuster Remake (Cloud/Veo)."
    ),
    "parody-movie": VPFormConfig(
        key="parody-movie",
        aliases=["pm", "spoof", "parody"],
        default_args={},
        description="Direct Parody/Spoof of a Movie (Cloud/Veo)."
    ),
    "parody-video": VPFormConfig(
        key="parody-video",
        aliases=["pv", "music-parody"],
        default_args={"vm": "L"},
        description="Music-Synced Parody Video (Veo 2.0 / L-Tier). Treats prompt as Movie Title."
    ),

    # --- CONTENT PRODUCER SPECIFIC ---
    "thax-douglas": VPFormConfig(
        key="thax-douglas",
        aliases=["thax", "td"],
        default_args={},
        description="Thax Douglas Spoken Word Generator"
    ),
    "gahd-podcast": VPFormConfig(
        key="gahd-podcast",
        aliases=["gahd", "god", "history"],
        default_args={},
        description="Great Moments in History Podcast"
    ),
    "24-podcast": VPFormConfig(
        key="24-podcast",
        aliases=["24", "news"],
        default_args={},
        description="The Around The Entire World In 24 Minutes Or So By William, Maggie, Francis, and Anne Tailored Podcast"
    ),
     "10-podcast": VPFormConfig(
        key="10-podcast",
        aliases=["10", "tech-news"],
        default_args={},
        description="The Vibes Only Who Are You Maybe Cringe Always Topical Totally Random Except Not Chaos Unpacking Podcast"
    ),
    "fullmovie-still": VPFormConfig(
        key="fullmovie-still",
        aliases=["fms", "slideshow"],
        default_args={"fps": 0.5, "local": True}, # Low FPS for slideshow
        description="Ingest XMVP XML and generate a Frame+Audio slideshow (Pre-viz for Wan)."
    ),
    "cartoon-video": VPFormConfig(
        key="cartoon-video",
        aliases=["cv", "vid2vid", "rotoscope"],
        default_args={"fps": 4, "vspeed": 4, "local": True}, # Default to local for Img2Img control
        description="Frame-by-Frame Video Restyling (Img2Img) @ 4FPS. Ingests video, restyles frames, muxes audio."
    ),
    "cartoon-color": VPFormConfig(
        key="cartoon-color",
        aliases=["cc", "colorize", "color"],
        default_args={"fps": 4, "local": True},
        description="Intelligent B&W/Low-Color Video Colorization via Unicode Art. Brightness-to-palette mapping."
    ),
    "color-video": VPFormConfig(
        key="color-video",
        aliases=["cv-cloud", "diff-color", "colorizer"],
        default_args={"fps": 4, "cloud": True, "model_id": "gemini-2.5-flash-image"},
        description="High-Quality B&W Video Colorization via Gemini 2.5 Flash Cloud API."
    ),
    "route66-podcast": VPFormConfig(
        key="route66-podcast",
        aliases=["r66", "route66"],
        default_args={},
        description="6-Person Improv Narrative (66 Minutes)"
    ),
    "3d-movie": VPFormConfig(
        key="3d-movie",
        aliases=["3d", "blender", "cgi"],
        default_args={"fps": 24, "local": True},
        description="3D Animated Movie via Blender/bpy."
    ),
    "black-box": VPFormConfig(
        key="black-box",
        aliases=["bb", "theater", "stage", "min"],
        default_args={},
        description="Minimalist Theater/Black Box Mode"
    ),
    "audio-play": VPFormConfig(
        key="audio-play",
        aliases=["ap", "audioplay", "play"],
        default_args={"local": True},
        description="Audio-Only Play Generator (MP3 Output)"
    ),
    "audio-movie": VPFormConfig(
        key="audio-movie",
        aliases=["am", "a2v", "audiomovie"],
        default_args={"local": True},
        description="Audio-to-Video Workflow (SkyReels A2V). Ingests Master Audio + XMVP XML."
    ),
    "element-47": VPFormConfig(
        key="element-47",
        aliases=["e47", "element47"],
        default_args={"local": True},
        description="Element 47 Audio Podcast (Audio + SFX + Static Visual)"
    ),
    "ansi-video": VPFormConfig(
        key="ansi-video",
        aliases=["ansi", "ascii", "pixel-art", "blocks"],
        default_args={"fps": 4, "w": 60, "h": 40, "local": True},
        description="ANSI Block Character Animation. LLM 'draws' each frame using █▓▒░ characters."
    ),
    "ansi-redraw": VPFormConfig(
        key="ansi-redraw",
        aliases=["ansi-trace", "ascii-redraw", "block-trace"],
        default_args={"fps": 4, "w": 120, "h": 80, "local": True},
        description="ANSI Frame Redraw. LLM redraws each video frame as block character art."
    ),
    "clip-video": VPFormConfig(
        key="clip-video",
        aliases=["clip", "montage", "cuts"],
        default_args={"local": True},
        description="Smart Beat-Matched Montage. Scans a video folder (--f), cuts clips to audio energy (--mu)."
    ),
}

def resolve_vpform(input_string: str) -> Optional[VPFormConfig]:
    """
    Resolves an input string (key or alias) to a VPFormConfig.
    Returns the CONFIG object or None if not found.
    """
    if not input_string: return None
    s = input_string.lower().strip()
    
    # 1. Direct Key Match (High Priority)
    if s in FORM_REGISTRY:
        return FORM_REGISTRY[s]
    
    # 2. Exact Alias Match
    for form in FORM_REGISTRY.values():
        if s in form.aliases:
            return form
            
    return None

def add_global_vpform_args(parser: argparse.ArgumentParser):
    """Adds the standard positional 'cli_args' to a parser."""
    parser.add_argument("cli_args", nargs="*", help="Global Positional Args (VPForm Alias, Commands)")

def parse_global_vpform(args, current_default: str = None) -> str:
    """
    Extracts and resolves the VPForm from args.cli_args or args.vpform.
    Returns the RESOLVED canonical key (e.g. 'music-agency').
    """
    # 1. Check Explicit Flag
    if getattr(args, "vpform", None):
        res = resolve_vpform(args.vpform)
        if res: 
            logging.info(f"🔎 CLI: Explicit --vpform '{args.vpform}' -> '{res.key}'")
            return res.key
        
    # 2. Check Positional
    if getattr(args, "cli_args", None):
        for val in args.cli_args:
            if val.lower() == "run": continue # Ignore command
            res = resolve_vpform(val)
            if res:
                logging.info(f"🔎 CLI: Positional Alias '{val}' -> '{res.key}'")
                return res.key
    
    if current_default:
        logging.info(f"🔎 CLI: No VPForm found. Defaulting to '{current_default}'")
    return current_default
