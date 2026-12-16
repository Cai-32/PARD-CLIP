"""Evaluate checkpoints with testing code extracted from TGA-ZSR-main.

Extracted sources:
- TGA-ZSR-main/TGA-ZSR.py: validate()
- TGA-ZSR-main/attacks.py: attack_pgd(), attack_CW(), attack_auto()
- TGA-ZSR-main/models/model.py: clip_img_preprocessing(), multiGPU_CLIP()
- TGA-ZSR-main/utils.py: accuracy(), AverageMeter, ProgressMeter, refine_classname()

The original TGA-ZSR-main files are left unchanged. Dataset/model/checkpoint
loading is adapted to this project so the script can be launched from eval.sh.
"""

from __future__ import annotations

import argparse
import functools
import glob
import os
import pickle
import sys
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

from eval_checkpoints import default_local_model_path, limit_dataset_for_eval, load_model
from utils import (
    align_class_names,
    get_class_names,
    get_dataset,
    get_dataset_display_name,
    get_dataset_split,
    get_text_features,
    get_templates_for_dataset,
    normalize_dataset_name,
    parse_eval_datasets,
    safe_collate,
)


IMAGENET_MEAN = (0.48145466, 0.4578275, 0.40821073)


class FeatureSeparator(nn.Module):
    """Checkpoint-compatible RSD separator used only for semantic-head eval."""

    def __init__(self, input_dim: int = 512, proj_dim: int = 512,
                 hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.clean_residual = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim),
        )
        self.adv_head = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, features: torch.Tensor):
        return features + self.clean_residual(features), self.adv_head(features)


class FTResidualSemanticDecomposition(nn.Module):
    """RSD architecture stored by the FT.py checkpoints.

    The FT training path predates ``FeatureSeparator`` and uses two full-width
    MLP branches.  Keeping this small compatibility module here prevents a
    silent partial load when evaluating those checkpoints.
    """

    def __init__(self, dim: int = 512):
        super().__init__()
        self.semantic_residual = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.perturbation_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(self, features: torch.Tensor):
        return (
            features + self.semantic_residual(features),
            self.perturbation_head(features),
        )


def build_separator_from_state(separator_state: dict[str, torch.Tensor]) -> nn.Module:
    """Instantiate the exact RSD family encoded in a checkpoint."""
    keys = set(separator_state)
    if any(key.startswith("semantic_residual.") for key in keys):
        return FTResidualSemanticDecomposition()
    if any(key.startswith("clean_residual.") for key in keys):
        return FeatureSeparator()
    raise KeyError(
        "Unsupported separator_state_dict layout; expected semantic_residual "
        "(FT.py) or clean_residual (zero_shot.py) keys."
    )


class SemanticHeadWrapper(nn.Module):
    """Expose RSD semantic logits through the exact TGA attack interface."""

    def __init__(self, clip_model: nn.Module, separator: nn.Module):
        super().__init__()
        self.clip_model = clip_model
        self.separator = separator

    @property
    def logit_scale(self):
        return self.clip_model.logit_scale

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        features = F.normalize(self.clip_model.encode_image(images), dim=-1)
        semantic = self.separator(features)[0]
        return F.normalize(semantic, dim=-1)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        return self.clip_model.encode_text(text_tokens)
IMAGENET_STD = (0.26862954, 0.26130258, 0.27577711)
LOWER_LIMIT, UPPER_LIMIT = 0.0, 1.0


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value}")


# ---------------------------------------------------------------------------
# Extracted from TGA-ZSR-main/utils.py
# ---------------------------------------------------------------------------


def refine_classname(class_names):
    for i, class_name in enumerate(class_names):
        class_names[i] = class_name.lower().replace("_", " ").replace("-", " ").replace("/", " ")
    return class_names


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class AverageMeter(object):
    """Computes and stores the average and current value."""

    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))
        return entries

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


def one_hot_embedding(labels, num_classes, device):
    y = torch.eye(num_classes).to(device)
    return y[labels]


TGA_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
TGA_PREPROCESS224 = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


def get_tga_transform(dataset_name: str):
    key = dataset_name.lower()
    if key in {"cifar10", "cifar100", "stl10"}:
        return TGA_PREPROCESS
    return TGA_PREPROCESS224


def load_imagenet_folder2name(path):
    dict_imagenet_folder2name = {}
    with open(path) as f:
        line = f.readline()
        while line:
            split_name = line.strip().split()
            cat_name = split_name[2]
            class_id = split_name[0]
            dict_imagenet_folder2name[class_id] = cat_name
            line = f.readline()
    return dict_imagenet_folder2name


# ---------------------------------------------------------------------------
# Extracted/adapted from TGA-ZSR-main/models/model.py
# ---------------------------------------------------------------------------


def normalize(images, device, args):
    mean = torch.tensor(args.clip_mean, dtype=images.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(args.clip_std, dtype=images.dtype, device=device).view(1, 3, 1, 1)
    return (images - mean) / std


def clip_img_preprocessing(images, device, args):
    img_size = 224
    images = F.interpolate(images, size=(img_size, img_size), mode="bicubic", align_corners=False).to(device)
    images = normalize(images, device, args)
    return images


def multiGPU_CLIP_image_logits(images, model, text_tokens, target, device, prompter=None, add_prompter=None, args=None):
    image_tokens = clip_img_preprocessing(images, device, args)
    prompt_token = None if add_prompter is None else add_prompter()
    if prompter is not None:
        image_tokens = prompter(image_tokens)
    return multiGPU_CLIP(model, image_tokens, text_tokens, target, device, args, prompt_token=prompt_token)[0]


def multiGPU_CLIP(clip_model, images, text_tokens, target, device, args, prompt_token=None):
    # The original TGA-ZSR model may accept prompt_token and return scaled text
    # embeddings directly. This project uses open_clip, so we reproduce the same
    # logits contract with encode_image/encode_text.
    image_features = clip_model.encode_image(images)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    scale_text_embed = clip_model.logit_scale.exp() * text_features
    logits_per_image = image_features @ scale_text_embed.t()
    logits_per_text = scale_text_embed @ image_features.t()
    return logits_per_image, logits_per_text, scale_text_embed


def multiGPU_CLIP_with_text_features(clip_model, images, text_features, target, device, args):
    # Use precomputed text features (from prompt ensemble)
    image_features = clip_model.encode_image(images)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    scale_text_embed = clip_model.logit_scale.exp() * text_features
    logits_per_image = image_features @ scale_text_embed.t()
    logits_per_text = scale_text_embed @ image_features.t()
    return logits_per_image, logits_per_text, scale_text_embed


# ---------------------------------------------------------------------------
# Extracted from TGA-ZSR-main/attacks.py
# ---------------------------------------------------------------------------


def clamp(images, lower_limit, upper_limit):
    return torch.max(torch.min(images, upper_limit), lower_limit)


def attack_CW(
    prompter,
    model,
    add_prompter,
    images,
    target,
    text_tokens,
    alpha,
    attack_iters,
    norm,
    device,
    args,
    restarts=1,
    early_stop=True,
    epsilon=0,
):
    delta = torch.zeros_like(images).to(device)
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, LOWER_LIMIT - images, UPPER_LIMIT - images)
    delta.requires_grad = True
    for _ in range(attack_iters):
        _images = clip_img_preprocessing(images + delta, device, args)
        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images

        prompt_token = add_prompter() if add_prompter is not None else None
        output, _, _ = multiGPU_CLIP(model, prompted_images, text_tokens, target, device, args, prompt_token)
        num_class = output.size(1)
        label_mask = one_hot_embedding(target, num_class, device)

        correct_logit = torch.sum(label_mask * output, dim=1)
        wrong_logit, _ = torch.max((1 - label_mask) * output - 1e4 * label_mask, axis=1)
        loss = -torch.sum(F.relu(correct_logit - wrong_logit + 50))

        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = images[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
        d = clamp(d, LOWER_LIMIT - x, UPPER_LIMIT - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()
    return delta


def attack_pgd(
    prompter,
    model,
    add_prompter,
    images,
    target,
    text_tokens,
    alpha,
    attack_iters,
    norm,
    device,
    args,
    restarts=1,
    early_stop=True,
    epsilon=0,
):
    delta = torch.zeros_like(images).to(device)
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, LOWER_LIMIT - images, UPPER_LIMIT - images)
    delta.requires_grad = True
    for _ in range(attack_iters):
        _images = clip_img_preprocessing(images + delta, device, args)
        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images
        prompt_token = add_prompter() if add_prompter is not None else None

        output, _, _ = multiGPU_CLIP(model, prompted_images, text_tokens, target, device, args, prompt_token)
        cross_entropy_loss = torch.nn.CrossEntropyLoss().to(device)
        loss = cross_entropy_loss(output, target)
        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = images[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
        d = clamp(d, LOWER_LIMIT - x, UPPER_LIMIT - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()
    return delta


def attack_auto(
    model,
    images,
    target,
    text_tokens,
    prompter,
    add_prompter,
    device,
    args,
    attacks_to_run=None,
    epsilon=0,
):
    try:
        from autoattack import AutoAttack
    except ImportError as exc:
        raise ImportError(
            "AutoAttack is not installed. Install requirements.txt or "
            "pip install git+https://github.com/fra31/auto-attack.git"
        ) from exc

    forward_pass = functools.partial(
        multiGPU_CLIP_image_logits,
        model=model,
        text_tokens=text_tokens,
        target=target,
        device=device,
        prompter=None,
        add_prompter=None,
        args=args,
    )
    adversary = AutoAttack(
        forward_pass, norm="Linf", eps=epsilon,
        version=args.autoattack_version, verbose=False, device=device,
    )
    if attacks_to_run is not None:
        adversary.attacks_to_run = attacks_to_run
    x_adv = adversary.run_standard_evaluation(images, target, bs=images.shape[0])
    return x_adv


# ---------------------------------------------------------------------------
# Extracted from TGA-ZSR-main/TGA-ZSR.py: validate()
# ---------------------------------------------------------------------------


def validate(
    val_loader_list,
    val_dataset_name,
    texts_list,
    model,
    frozen_model,
    optimizer,
    device,
    prompter,
    add_prompter,
    args,
):
    dataset_num = len(val_loader_list)
    acc_all = []
    rows = []
    test_stepsize = args.test_stepsize

    for cnt in range(dataset_num):
        val_loader = val_loader_list[cnt]
        texts = texts_list[cnt]
        dataset_name = val_dataset_name[cnt]

        binary = ["PCAM", "hateful_memes"]
        attacks_to_run = None
        if args.autoattack_attacks == "tga":
            attacks_to_run = ["apgd-ce", "apgd-dlr"]
            if dataset_name in binary:
                attacks_to_run = ["apgd-ce"]

        batch_time = AverageMeter("Time", ":6.3f")
        losses = AverageMeter("Loss", ":.4e")
        top1_org = AverageMeter("Original Acc@1", ":6.2f")
        top1_adv_org = AverageMeter("Adv Original Acc@1", ":6.2f")

        progress = ProgressMeter(
            len(val_loader),
            [batch_time, losses, top1_org, top1_adv_org],
            prefix=dataset_name + "_Validate: ",
        )

        model.eval()
        model.zero_grad()
        if frozen_model is not None:
            frozen_model.eval()

        end = time.time()
        for i, (images, target) in enumerate(tqdm(val_loader)):
            images = images.to(device)
            target = target.to(device)
            text_tokens = args.tokenizer(texts).to(device)

            autocast_enabled = str(device).startswith("cuda")
            with torch.amp.autocast("cuda", enabled=autocast_enabled):
                with torch.no_grad():
                    output_org = multiGPU_CLIP(
                        model,
                        clip_img_preprocessing(images, device, args),
                        text_tokens,
                        target,
                        device,
                        args,
                        None,
                    )[0]
                    acc1 = accuracy(output_org, target, topk=(1,))
                    top1_org.update(acc1[0].item(), images.size(0))

                if args.attack == "CW":
                    delta_noprompt = attack_CW(
                        None,
                        model,
                        None,
                        images,
                        target,
                        text_tokens,
                        test_stepsize,
                        args.test_numsteps,
                        "l_inf",
                        device,
                        args,
                        epsilon=args.test_eps,
                    )
                    attacked_images = images + delta_noprompt
                elif args.attack == "pgd":
                    delta_noprompt = attack_pgd(
                        None,
                        model,
                        None,
                        images,
                        target,
                        text_tokens,
                        test_stepsize,
                        args.test_numsteps,
                        "l_inf",
                        device,
                        args,
                        epsilon=args.test_eps,
                    )
                    attacked_images = images + delta_noprompt
                else:
                    # Standard AutoAttack maintains attack-state tensors
                    # across several algorithms.  Running this state machine
                    # under AMP can mix Half and Float buffers (notably in
                    # Square Attack), so keep the complete attack in FP32.
                    with torch.amp.autocast(
                        "cuda", enabled=False
                    ):
                        attacked_images = attack_auto(
                            model,
                            images.float(),
                            target,
                            text_tokens,
                            None,
                            None,
                            device,
                            args,
                            attacks_to_run=attacks_to_run,
                            epsilon=args.test_eps,
                        )

                with torch.no_grad():
                    output_org_adv, logits_text, _ = multiGPU_CLIP(
                        model,
                        clip_img_preprocessing(attacked_images, device, args),
                        text_tokens,
                        target,
                        device,
                        args,
                        None,
                    )
                    acc1 = accuracy(output_org_adv, target, topk=(1,))
                    top1_adv_org.update(acc1[0].item(), images.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)
                if args.debug:
                    break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            dataset_name + " * Adv Original Acc@1 {top1_adv_org.avg:.3f}"
            "* Original Acc@1 {top1_org.avg:.3f}".format(
                top1_adv_org=top1_adv_org, top1_org=top1_org
            )
        )

        acc_all.append(top1_adv_org.avg)
        rows.append((dataset_name, top1_org.avg / 100.0, top1_adv_org.avg / 100.0))
    return sum(acc_all) / len(acc_all) if acc_all else 0.0, rows


# ---------------------------------------------------------------------------
# Project adaptation layer
# ---------------------------------------------------------------------------


TGA_NAME_ALIASES = {
    "tiny_imagenet": "tinyImageNet",
    "tinyimagenet": "tinyImageNet",
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "stl10": "STL10",
    "sun397": "SUN397",
    "food101": "Food101",
    "oxford_pets": "oxfordpet",
    "flowers102": "flowers102",
    "dtd": "dtd",
    "eurosat": "EuroSAT",
    "fgvc_aircraft": "fgvc_aircraft",
    "imagenet": "ImageNet",
    "caltech101": "Caltech101",
    "caltech256": "Caltech256",
    "stanford_cars": "StanfordCars",
    "pcam": "PCAM",
}


def tga_dataset_name(project_name: str) -> str:
    return TGA_NAME_ALIASES.get(project_name, get_dataset_display_name(project_name))


def build_texts(tga_name: str, class_names: list[str], template: str) -> list[str]:
    if tga_name in {"ImageNet", "ImageNet-A", "ImageNet-R", "ImageNet-O"}:
        mapping_path = os.path.join(os.path.dirname(__file__), "..", "metadata", "imagenet_classes_names.txt")
        if os.path.exists(mapping_path):
            folder2name = load_imagenet_folder2name(mapping_path)
            class_names = [folder2name.get(name, name) for name in class_names]
    elif tga_name == "tinyImageNet":
        mapping_path = os.path.join(os.path.dirname(__file__), "..", "metadata", "tinyimagenet_classes_name.txt")
        if os.path.exists(mapping_path):
            folder2name = load_imagenet_folder2name(mapping_path)
            class_names = [folder2name.get(name, name) for name in class_names]
    class_names = refine_classname(list(class_names))
    return [template.format(label) for label in class_names]


def build_eval_inputs(args):
    dataset_names = parse_eval_datasets(args.eval_datasets)
    loaders = []
    tga_names = []
    texts_list = []

    for ds_name in dataset_names:
        split = get_dataset_split(ds_name)
        dataset = get_dataset(
            ds_name,
            args.data_root,
            split=split,
            transform=get_tga_transform(ds_name),
        )
        if dataset is None:
            print(f"{get_dataset_display_name(ds_name)}: dataset unavailable, skip")
            continue
        dataset = limit_dataset_for_eval(ds_name, dataset, args)
        class_names = align_class_names(get_class_names(ds_name, dataset), dataset)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=safe_collate,
            drop_last=False,
        )
        loaders.append(loader)
        tga_name = tga_dataset_name(ds_name)
        tga_names.append(tga_name)
        texts_list.append(build_texts(tga_name, class_names, args.tga_template))
    return loaders, tga_names, texts_list


def print_markdown(title: str, rows: list[tuple[str, float, float]]) -> None:
    print(f"\n## {title}")
    print("| 数据集 | Original Acc@1 | Adv Original Acc@1 |")
    print("| :--- | :--- | :--- |")
    for dataset_name, clean_acc, adv_acc in rows:
        print(f"| {dataset_name} | {clean_acc * 100:.3f}% | {adv_acc * 100:.3f}% |")
    if rows:
        avg_clean = sum(r[1] for r in rows) / len(rows)
        avg_adv = sum(r[2] for r in rows) / len(rows)
        print(f"| Average | {avg_clean * 100:.3f}% | {avg_adv * 100:.3f}% |")


def resolve_test_params(args, attack: str, eps: float):
    # TGA-ZSR parser defaults are --test_numsteps 40 and --test_stepsize eps/4,
    # then both eps and stepsize are divided by 255 in main().
    raw_steps = getattr(args, "raw_test_numsteps", args.test_numsteps)
    raw_stepsize = getattr(args, "raw_test_stepsize", args.test_stepsize)
    steps = raw_steps if raw_steps is not None else 40
    stepsize = raw_stepsize / 255.0 if raw_stepsize is not None else eps / 4.0
    return steps, stepsize


def build_attack_specs():
    return [
        ("pgd", "PGD epsilon=1/255", 1 / 255.0),
        ("pgd", "PGD epsilon=2/255", 2 / 255.0),
        ("pgd", "PGD epsilon=4/255", 4 / 255.0),
        ("CW", "CW epsilon=1/255", 1 / 255.0),
        ("autoattack", "AutoAttack epsilon=1/255", 1 / 255.0),
    ]


def find_checkpoints(args):
    if args.checkpoint_path:
        return [args.checkpoint_path]
    pattern = (
        os.path.join(args.checkpoint_dir, "**", "best_model.pt")
        if args.recursive
        else os.path.join(args.checkpoint_dir, "*best_model*.pt")
    )
    return sorted(glob.glob(pattern, recursive=args.recursive))


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoints with extracted TGA-ZSR test code")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--checkpoint_dir", type=str, default="./run")
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--recursive", type=str2bool, default=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--model_name", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--local_model_path", type=str, default=default_local_model_path())
    parser.add_argument("--eval_official", type=str2bool, default=False)
    parser.add_argument("--head", choices=["raw", "semantic"], default="raw",
                        help="Prediction head to attack and evaluate. Semantic uses checkpoint RSD weights.")
    parser.add_argument("--official_preprocess", type=str2bool, default=True)
    parser.add_argument("--prompt_ensemble", type=str2bool, default=True)
    parser.add_argument("--dataset_templates", type=str2bool, default=True)
    parser.add_argument("--sun397_max_samples", type=int, default=1000)
    parser.add_argument("--tinyimagenet_max_samples", type=int, default=0,
                        help="Use a fixed random subset of TinyImageNet validation; 0 evaluates all samples.")
    parser.add_argument(
        "--eval_fraction",
        type=float,
        default=0.0,
        help="Fixed-seed fraction used for every evaluation dataset; 0 evaluates all samples.",
    )
    parser.add_argument("--dataset_seed", type=int, default=0)
    parser.add_argument("--pgd_steps", type=int, default=100)
    parser.add_argument("--pgd_alpha_divisor", type=float, default=1.0)
    parser.add_argument("--cw_steps", type=int, default=100)
    parser.add_argument("--cw_alpha_divisor", type=float, default=1.0)
    parser.add_argument("--test_numsteps", type=int, default=None)
    parser.add_argument("--test_stepsize", type=float, default=None)
    parser.add_argument("--autoattack_version", type=str, default="standard")
    parser.add_argument(
        "--autoattack_attacks", choices=["standard", "tga"],
        default="standard",
        help=("standard keeps AutoAttack's complete version-defined attack "
              "suite; tga reproduces the APGD-CE/APGD-DLR subset"),
    )
    parser.add_argument(
        "--attacks", type=str, default="pgd_eps1,pgd_eps2,pgd_eps4",
        help="Comma-separated attacks: pgd_eps1,pgd_eps2,pgd_eps4,cw,aa; or 'all'.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--tga_template", type=str, default="This is a photo of a {}")
    parser.add_argument(
        "--eval_datasets",
        "--eval-datasets",
        type=str,
        default="all",
        help="Comma-separated eval datasets, or 'all' for the 16-dataset suite.",
    )
    args = parser.parse_args()
    args.raw_test_numsteps = args.test_numsteps
    args.raw_test_stepsize = args.test_stepsize

    device = args.device if torch.cuda.is_available() else "cpu"
    ckpt_files = find_checkpoints(args)
    if args.checkpoint_path and not os.path.exists(args.checkpoint_path):
        print(f"checkpoint 不存在: {args.checkpoint_path}")
        sys.exit(1)
    if not ckpt_files:
        print("未找到 best_model.pt")
        sys.exit(1)

    print("\n加载 CLIP 模型...")
    model, vision_encoder, tokenizer, image_mean, image_std = load_model(
        device,
        model_name=args.model_name,
        pretrained=args.pretrained,
        local_model_path=args.local_model_path or None,
    )
    args.tokenizer = tokenizer
    args.clip_mean = tuple(float(v) for v in image_mean)
    args.clip_std = tuple(float(v) for v in image_std)
    print(
        f"TGA extracted eval: mean={tuple(round(v, 6) for v in args.clip_mean)}, "
        f"std={tuple(round(v, 6) for v in args.clip_std)}, template={args.tga_template!r}"
    )

    loaders, tga_names, texts_list = build_eval_inputs(args)
    if not loaders:
        print("没有可评测的数据集。")
        sys.exit(1)

    attack_specs = build_attack_specs()
    if args.attacks.strip().lower() != "all":
        requested = {x.strip().lower() for x in args.attacks.split(",") if x.strip()}
        spec_keys = ["pgd_eps1", "pgd_eps2", "pgd_eps4", "cw", "aa"]
        unknown = requested - set(spec_keys)
        if unknown:
            raise ValueError(f"Unknown attacks: {sorted(unknown)}")
        attack_specs = [
            spec for spec, key in zip(attack_specs, spec_keys) if key in requested
        ]

    if args.eval_official:
        print("\n评测官方模型（extracted TGA-ZSR validate）...")
        for attack, title, eps in attack_specs:
            args.attack = attack
            args.test_eps = eps
            args.test_numsteps, args.test_stepsize = resolve_test_params(args, attack, eps)
            _, rows = validate(loaders, tga_names, texts_list, model, None, None, device, None, None, args)
            print_markdown(f"官方模型 {title}", rows)
    else:
        print("\n跳过官方模型评测（eval_official=False）。")

    for ckpt_path in ckpt_files:
        print(f"\n{'=' * 72}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"{'=' * 72}")
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        except pickle.UnpicklingError:
            # Official TGA checkpoints store trusted optimizer metadata that
            # PyTorch's weights-only loader intentionally rejects.  The
            # checkpoint path is supplied locally by the user; model weights
            # are still loaded only from its vision_encoder_state_dict.
            print("Falling back to trusted checkpoint metadata loading.")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "vision_encoder_state_dict" not in ckpt:
            raise KeyError("checkpoint 中缺少 vision_encoder_state_dict，无法按项目格式加载。")
        missing, unexpected = vision_encoder.load_state_dict(ckpt["vision_encoder_state_dict"], strict=False)
        print(f"Loaded vision encoder. missing={len(missing)}, unexpected={len(unexpected)}")
        model.eval()
        vision_encoder.eval()
        eval_model = model
        if args.head == "semantic":
            separator_state = ckpt.get("separator_state_dict", {})
            if not separator_state:
                raise KeyError(
                    "Semantic-head evaluation requires separator_state_dict in the checkpoint."
                )
            separator = build_separator_from_state(separator_state).to(device)
            missing_sep, unexpected_sep = separator.load_state_dict(separator_state, strict=False)
            print(
                f"Loaded RSD separator. missing={len(missing_sep)}, "
                f"unexpected={len(unexpected_sep)}"
            )
            missing_trainable = [
                key for key in missing_sep
                if key in dict(separator.named_parameters())
            ]
            unexpected_trainable = [
                key for key in unexpected_sep
                if not key.startswith("mcni_ref_")
            ]
            if missing_trainable or unexpected_trainable:
                raise RuntimeError(
                    "RSD checkpoint is not architecture-compatible: "
                    f"missing_trainable={missing_trainable}, "
                    f"unexpected={unexpected_trainable}"
                )
            separator.eval()
            eval_model = SemanticHeadWrapper(model, separator).to(device).eval()

        for attack, title, eps in attack_specs:
            args.attack = attack
            args.test_eps = eps
            args.test_numsteps, args.test_stepsize = resolve_test_params(args, attack, eps)
            _, rows = validate(loaders, tga_names, texts_list, eval_model, None, None, device, None, None, args)
            print_markdown(f"训练后模型 {title}", rows)

    print("\n全部完成。")


if __name__ == "__main__":
    main()
