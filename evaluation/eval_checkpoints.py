"""Shared CLIP loading and dataset limits for eval_TGA."""
from __future__ import annotations

import os
import sys
import argparse
import glob
import json
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# ── open_clip / transformers fallback ──────────────────────────────────
try:
    import open_clip
    _USE_OPEN_CLIP = True
except ImportError:
    _USE_OPEN_CLIP = False

if not _USE_OPEN_CLIP:
    try:
        from transformers import CLIPModel
        _USE_HF_CLIP = True
    except ImportError:
        raise ImportError("pip install open_clip_torch  or  pip install transformers")
else:
    _USE_HF_CLIP = False

from utils import (
    parse_eval_datasets,
    get_dataset_split,
    get_dataset_display_name,
    get_dataset,
    get_class_names,
    align_class_names,
    safe_collate,
    get_templates_for_dataset,
    get_text_features,
)

# ── helpers ────────────────────────────────────────────────────────────

def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value}")


def limit_dataset_for_eval(name: str, dataset, args):
    fraction = float(getattr(args, "eval_fraction", 0.0))
    fraction_samples = (
        max(1, int(round(len(dataset) * fraction)))
        if 0.0 < fraction < 1.0
        else 0
    )
    if name == "tiny_imagenet":
        max_samples = int(args.tinyimagenet_max_samples)
    elif name == "sun397":
        max_samples = int(args.sun397_max_samples)
    else:
        max_samples = 0
    if fraction_samples > 0:
        max_samples = (
            min(max_samples, fraction_samples)
            if max_samples > 0
            else fraction_samples
        )
    if max_samples <= 0 or len(dataset) <= max_samples:
        return dataset
    generator = torch.Generator().manual_seed(args.dataset_seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    print(f"  {get_dataset_display_name(name)}: using {len(indices)}/{len(dataset)} fixed-seed samples for faster eval")
    subset = Subset(dataset, indices)
    for attr in ("classes", "categories", "class_to_idx"):
        if hasattr(dataset, attr):
            setattr(subset, attr, getattr(dataset, attr))
    return subset


CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)


def extract_normalize_stats(preprocess) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    for transform in getattr(preprocess, "transforms", []):
        mean = getattr(transform, "mean", None)
        std = getattr(transform, "std", None)
        if mean is not None and std is not None:
            return tuple(float(v) for v in mean), tuple(float(v) for v in std)
    return CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD


def attach_image_normalization(module: nn.Module, mean, std, device: str, enabled: bool) -> None:
    if not enabled:
        module.input_mean = None
        module.input_std = None
        return
    module.input_mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    module.input_std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)


def normalize_for_module(module: nn.Module, images: torch.Tensor) -> torch.Tensor:
    mean = getattr(module, "input_mean", None)
    std = getattr(module, "input_std", None)
    if mean is None or std is None:
        return images
    return (images - mean) / std


def load_model(
    device: str,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    local_model_path: Optional[str] = None,
):
    """Load CLIP model + tokenizer. Returns model, vision encoder, tokenizer, mean, std."""
    image_mean = CLIP_DEFAULT_MEAN
    image_std = CLIP_DEFAULT_STD
    if _USE_OPEN_CLIP:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=None if local_model_path else pretrained)
        image_mean, image_std = extract_normalize_stats(preprocess)

        if local_model_path:
            if not os.path.exists(local_model_path):
                raise FileNotFoundError(f"local CLIP weights not found: {local_model_path}")
            if local_model_path.endswith(".safetensors"):
                from safetensors import safe_open

                state_dict = {}
                with safe_open(local_model_path, framework="pt", device=device) as f:
                    for k in f.keys():
                        state_dict[k] = f.get_tensor(k)
            else:
                state_dict = torch.load(local_model_path, map_location=device, weights_only=True)
                if isinstance(state_dict, dict) and "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)

        tokenizer = open_clip.get_tokenizer(model_name)
        model = model.to(device)
        model.eval()
        vision_encoder = model.visual
        for name, param in model.named_parameters():
            if not name.startswith("visual."):
                param.requires_grad = False
    else:
        from transformers import CLIPModel as HFModel, CLIPTokenizer
        hf_name = "openai/clip-vit-base-patch32"
        model = HFModel.from_pretrained(hf_name).to(device)
        model.eval()
        for name, param in model.named_parameters():
            if not (name.startswith("vision_model.") or name.startswith("visual_projection.")):
                param.requires_grad = False

        class VisionEncoderWrapper(nn.Module):
            def __init__(self, vm, vp):
                super().__init__()
                self.vision_model = vm
                self.visual_projection = vp
            def forward(self, x):
                out = self.vision_model(pixel_values=x)
                return self.visual_projection(out[1])
            def encode_image(self, x):
                return self.forward(x)

        vision_encoder = VisionEncoderWrapper(
            model.vision_model, model.visual_projection).to(device)

        class TokenizerWrapper:
            def __init__(self, tok):
                self.tok = tok
            def __call__(self, texts):
                return self.tok(texts, return_tensors="pt", padding=True, truncation=True).input_ids
        tokenizer = TokenizerWrapper(CLIPTokenizer.from_pretrained(hf_name))

        class TextEnc:
            def __init__(self, m):
                self.m = m
            def encode_text(self, ids):
                return self.m.get_text_features(input_ids=ids)
        model.encode_text = TextEnc(model).encode_text
        model.encode_image = vision_encoder.encode_image
        if not hasattr(model, "logit_scale"):
            model.logit_scale = nn.Parameter(torch.tensor(4.6052))

    return model, vision_encoder, tokenizer, image_mean, image_std


def default_local_model_path() -> str:
    return os.environ.get(
        "LOCAL_CLIP_PATH",
        "./models/clip/open_clip_model.safetensors",
    )
