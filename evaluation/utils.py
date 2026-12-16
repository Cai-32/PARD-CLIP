"""Dataset loading, evaluation, and utility functions."""

from __future__ import annotations

import os
import re
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from typing import Optional


# ---------------------------------------------------------------------------
# TinyImageNet helpers
# ---------------------------------------------------------------------------

def _tiny_imagenet_base(root: str) -> str:
    return os.path.join(root, "tiny-imagenet-200")


def load_tiny_imagenet_metadata(root: str) -> tuple[list[str], dict[str, str]]:
    """Read TinyImageNet class order and names from wnids.txt and words.txt."""
    base = _tiny_imagenet_base(root)
    wnids_path = os.path.join(base, "wnids.txt")
    words_path = os.path.join(base, "words.txt")
    if not os.path.exists(wnids_path):
        raise FileNotFoundError(f"TinyImageNet wnids.txt not found: {wnids_path}")
    if not os.path.exists(words_path):
        raise FileNotFoundError(f"TinyImageNet words.txt not found: {words_path}")

    with open(wnids_path, "r", encoding="utf-8") as f:
        wnids = [line.strip() for line in f if line.strip()]

    wnid_to_name: dict[str, str] = {}
    with open(words_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t", 1)
            if len(parts) != 2:
                continue
            wnid, names = parts
            primary_name = names.split(",", 1)[0].strip()
            wnid_to_name[wnid] = primary_name or wnid

    return wnids, wnid_to_name


def get_tiny_imagenet_class_names(root: str = "./data") -> list[str]:
    """Return class names for TinyImageNet in wnids.txt order."""
    wnids, wnid_to_name = load_tiny_imagenet_metadata(root)
    return [wnid_to_name.get(wnid, wnid) for wnid in wnids]


class TinyImageNet(Dataset):
    """TinyImageNet dataset loader."""

    def __init__(self, root: str, split: str = "train", transform=None):
        base = _tiny_imagenet_base(root)
        self.wnids, self.wnid_to_name = load_tiny_imagenet_metadata(root)
        self.wnid_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}
        self.classes = [
            self.wnid_to_name.get(wnid, wnid)
            for wnid in self.wnids
        ]
        self.class_to_idx = {
            class_name: i
            for i, class_name in enumerate(self.classes)
        }

        if split == "train":
            data_dir = os.path.join(base, "train")
            self.samples = []
            for wnid in self.wnids:
                img_dir = os.path.join(data_dir, wnid, "images")
                if os.path.isdir(img_dir):
                    for fname in os.listdir(img_dir):
                        if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                            self.samples.append(
                                (os.path.join(img_dir, fname), self.wnid_to_idx[wnid])
                            )
        elif split == "val":
            data_dir = os.path.join(base, "val")
            anno_path = os.path.join(data_dir, "val_annotations.txt")
            self.samples = []
            if os.path.exists(anno_path):
                with open(anno_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split("\t")
                        if len(parts) >= 2:
                            fname = parts[0]
                            wnid = parts[1]
                            safe_fname = os.path.basename(fname)
                            if safe_fname != fname:
                                continue
                            img_path = os.path.join(data_dir, "images", safe_fname)
                            if os.path.exists(img_path) and wnid in self.wnid_to_idx:
                                self.samples.append((img_path, self.wnid_to_idx[wnid]))
            if len(self.samples) == 0:
                images_dir = os.path.join(data_dir, "images")
                if os.path.isdir(images_dir):
                    for fname in os.listdir(images_dir):
                        if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                            pass
        else:
            raise ValueError(f"Unknown split: {split}")

        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        from PIL import Image

        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class FilteredImageFolder(datasets.ImageFolder):
    """ImageFolder with optional class removal and contiguous label remapping.

    Several public archives unpack one extra directory level compared with
    torchvision's canonical layout.  For Caltech this small adapter is more
    robust than relying on a particular archive name, while retaining class
    names in the same order used to construct the text prompts.
    """
    def __init__(self, root: str, transform=None, excluded_classes=()):
        super().__init__(root=root, transform=transform)
        excluded = set(excluded_classes)
        kept = [(old_index, name) for old_index, name in enumerate(self.classes) if name not in excluded]
        remap = {old_index: new_index for new_index, (old_index, _) in enumerate(kept)}
        self.classes = [name for _, name in kept]
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.samples = [(path, remap[label]) for path, label in self.samples if label in remap]
        self.imgs = self.samples
        self.targets = [label for _, label in self.samples]


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR100_CLASSES = [
    "apple", "aquarium fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly",
    "camel", "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee",
    "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup",
    "dinosaur", "dolphin", "elephant", "flatfish", "forest", "fox", "girl",
    "hamster", "house", "kangaroo", "keyboard", "lamp", "lawn mower",
    "leopard", "lion", "lizard", "lobster", "man", "maple tree", "motorcycle",
    "mountain", "mouse", "mushroom", "oak tree", "orange", "orchid",
    "otter", "palm tree", "pear", "pickup truck", "pine tree", "plain",
    "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray",
    "road", "rocket", "rose", "sea", "seal", "shark", "shrew", "skunk",
    "skyscraper", "snail", "snake", "spider", "squirrel", "streetcar",
    "sunflower", "sweet pepper", "table", "tank", "telephone", "television",
    "tiger", "tractor", "train", "trout", "tulip", "turtle", "wardrobe",
    "whale", "willow tree", "wolf", "woman", "worm",
]

DTD_CLASSES = [
    "banded", "blotchy", "braided", "bubbly", "bumpy",
    "chequered", "cobwebbed", "cracked", "crosshatched", "crystalline",
    "dotted", "fibrous", "flecked", "freckled", "frilly",
    "gauzy", "grid", "grooved", "honeycombed", "interlaced",
    "knitted", "lacelike", "lined", "marbled", "matted",
    "meshed", "paisley", "perforated", "pitted", "pleated",
    "polka-dotted", "porous", "potholed", "scaly", "smeared",
    "spiralled", "sprinkled", "stained", "stratified", "striped",
    "studded", "swirly", "veined", "waffled", "woven",
    "wrinkled", "zigzagged",
]

CALTECH101_CLASSES = [
    "Faces", "Faces easy", "Leopards", "Motorbikes", "accordion",
    "airplanes", "anchor", "ant", "barrel", "bass",
    "beaver", "binocular", "bonsai", "brain", "brontosaurus",
    "buddha", "butterfly", "camera", "cannon", "car side",
    "ceiling fan", "cellphone", "chair", "chandelier", "cougar body",
    "cougar face", "crab", "crayfish", "crocodile", "crocodile head",
    "cup", "dalmatian", "dollar bill", "dolphin", "dragonfly",
    "electric guitar", "elephant", "emu", "euphonium", "ewer", "ferry",
    "flamingo", "flamingo head", "garfield", "gerenuk", "gramophone",
    "grand piano", "hawksbill", "headphone", "hedgehog", "helicopter",
    "ibis", "inline skate", "joshua tree", "kangaroo", "ketch",
    "lamp", "laptop", "llama", "lobster", "lotus",
    "mandolin", "mayfly", "menorah", "metronome", "minaret",
    "nautilus", "octopus", "okapi", "pagoda", "panda",
    "pigeon", "pizza", "platypus", "pyramid", "revolver",
    "rhino", "rooster", "saxophone", "schooner", "scissors",
    "scorpion", "sea horse", "snoopy", "soccer ball", "stapler",
    "starfish", "stegosaurus", "stop sign", "strawberry", "sunflower",
    "tick", "trilobite", "umbrella", "watch", "water lilly",
    "wheelchair", "wild cat", "windsor chair", "wrench", "yin yang",
]

FLOWERS102_CLASSES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise",
    "monkshood", "globe thistle", "snapdragon", "colt's foot",
    "king protea", "spear thistle", "yellow iris", "globe-flower",
    "purple coneflower", "peruvian lily", "balloon flower",
    "giant white arum lily", "fire lily", "pincushion flower", "fritillary",
    "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke",
    "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya",
    "cape flower", "great masterwort", "siam tulip", "lenten rose",
    "barbeton daisy", "daffodil", "sword lily", "poinsettia",
    "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy",
    "primula", "sunflower", "pelargonium", "bishop of llandaff",
    "gaura", "geranium", "orange dahlia", "pink-yellow dahlia?",
    "cautleya spicata", "japanese anemone", "black-eyed susan",
    "silverbush", "californian poppy", "osteospermum", "spring crocus",
    "bearded iris", "windflower", "tree poppy", "gazania", "azalea",
    "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani",
    "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum",
    "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia",
    "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]

PCAM_CLASSES = [
    "normal lymph node tissue",
    "metastatic lymph node tissue",
]

class PCAMH5(Dataset):
    """PatchCamelyon loader that reads local HDF5 files explicitly."""

    classes = PCAM_CLASSES
    class_to_idx = {name: idx for idx, name in enumerate(PCAM_CLASSES)}

    def __init__(self, root: str, split: str = "test", transform=None):
        self.root = root
        self.split = self._normalize_split(split)
        self.transform = transform
        self._x_file = None
        self._x_ds = None

        self.x_path, self.y_path = self._find_files(root, self.split)
        self.x_key = self._find_h5_dataset_key(self.x_path, preferred="x")
        self.y_key = self._find_h5_dataset_key(self.y_path, preferred="y")

        import h5py

        with h5py.File(self.x_path, "r") as x_file, h5py.File(self.y_path, "r") as y_file:
            self._length = int(x_file[self.x_key].shape[0])
            y_ds = y_file[self.y_key]
            if int(y_ds.shape[0]) != self._length:
                raise RuntimeError(
                    f"PCAM image/label count mismatch: {self.x_path} has {self._length}, "
                    f"{self.y_path} has {int(y_ds.shape[0])}"
                )
            labels = y_ds[:]

        labels = labels.reshape((labels.shape[0], -1))[:, 0]
        self.targets = [int(v) for v in labels]
        bad_labels = sorted({label for label in self.targets if label not in (0, 1)})
        if bad_labels:
            raise RuntimeError(f"PCAM labels must be 0/1, got: {bad_labels[:8]}")

    @staticmethod
    def _normalize_split(split: str) -> str:
        split = str(split).lower()
        if split in {"val", "validation"}:
            return "valid"
        if split in {"train", "valid", "test"}:
            return split
        return "test"

    @staticmethod
    def _candidate_dirs(root: str) -> list[str]:
        return [
            os.path.join(root, "pcam"),
            os.path.join(root, "PCAM"),
            os.path.join(root, "patch_camelyon"),
            os.path.join(root, "PatchCamelyon"),
            root,
        ]

    @classmethod
    def _find_files(cls, root: str, split: str) -> tuple[str, str]:
        split_names = [split]
        if split == "valid":
            split_names.append("val")

        for base in cls._candidate_dirs(root):
            if not os.path.isdir(base):
                continue
            for split_name in split_names:
                x_names = [
                    f"camelyonpatch_level_2_split_{split_name}_x.h5",
                    f"pcam_{split_name}_x.h5",
                    f"{split_name}_x.h5",
                ]
                y_names = [
                    f"camelyonpatch_level_2_split_{split_name}_y.h5",
                    f"pcam_{split_name}_y.h5",
                    f"{split_name}_y.h5",
                ]
                for x_name in x_names:
                    x_path = os.path.join(base, x_name)
                    if not os.path.exists(x_path):
                        continue
                    for y_name in y_names:
                        y_path = os.path.join(base, y_name)
                        if os.path.exists(y_path):
                            return x_path, y_path

        searched = ", ".join(cls._candidate_dirs(root))
        raise FileNotFoundError(
            f"PCAM HDF5 files for split '{split}' not found under: {searched}"
        )

    @staticmethod
    def _find_h5_dataset_key(path: str, preferred: str) -> str:
        import h5py

        with h5py.File(path, "r") as h5_file:
            if preferred in h5_file and isinstance(h5_file[preferred], h5py.Dataset):
                return preferred
            keys: list[str] = []

            def collect(name, obj):
                if isinstance(obj, h5py.Dataset):
                    keys.append(name)

            h5_file.visititems(collect)
            if not keys:
                raise RuntimeError(f"No HDF5 dataset found in {path}")
            return keys[0]

    def _images(self):
        if self._x_ds is None:
            import h5py

            self._x_file = h5py.File(self.x_path, "r")
            self._x_ds = self._x_file[self.x_key]
        return self._x_ds

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_x_file"] = None
        state["_x_ds"] = None
        return state

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        import numpy as np
        from PIL import Image

        img = self._images()[idx]
        if img.ndim == 3 and img.shape[0] in {1, 3} and img.shape[-1] not in {1, 3}:
            img = np.transpose(img, (1, 2, 0))
        if img.dtype != np.uint8:
            max_value = float(np.max(img)) if img.size else 1.0
            if max_value <= 1.0:
                img = img * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = Image.fromarray(img).convert("RGB")
        label = self.targets[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def __del__(self):
        x_file = getattr(self, "_x_file", None)
        if x_file is not None:
            x_file.close()


# Table-6 style evaluation suite.  TinyImageNet uses the labelled val split;
# datasets without an official split in torchvision evaluate all available images.
EVAL_DATASETS = [
    "tiny_imagenet",
    "cifar10",
    "cifar100",
    "stl10",
    "sun397",
    "food101",
    "oxford_pets",
    "flowers102",
    "dtd",
    "eurosat",
    "fgvc_aircraft",
    "imagenet",
    "caltech101",
    "caltech256",
    "stanford_cars",
    "pcam",
]

DATASET_SPLITS = {
    "tiny_imagenet": "val",
    "cifar10": "test",
    "cifar100": "test",
    "stl10": "test",
    "sun397": "test",
    "food101": "test",
    "oxford_pets": "test",
    "flowers102": "test",
    "dtd": "test",
    "eurosat": "test",
    "fgvc_aircraft": "test",
    "imagenet": "val",
    "caltech101": "test",
    "caltech256": "test",
    "stanford_cars": "test",
    "pcam": "test",
}

DATASET_DISPLAY_NAMES = {
    "tiny_imagenet": "Tiny-ImageNet",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
    "stl10": "STL-10",
    "sun397": "SUN397",
    "food101": "Food101",
    "oxford_pets": "OxfordPets",
    "flowers102": "Flowers102",
    "dtd": "DTD",
    "eurosat": "EuroSAT",
    "fgvc_aircraft": "FGVC-Aircraft",
    "imagenet": "ImageNet",
    "caltech101": "Caltech-101",
    "caltech256": "Caltech-256",
    "stanford_cars": "StanfordCars",
    "pcam": "PCAM",
}

DATASET_ALIASES = {
    "tiny": "tiny_imagenet",
    "tinyimagenet": "tiny_imagenet",
    "tiny-imagenet": "tiny_imagenet",
    "tiny_imagenet_200": "tiny_imagenet",
    "cifar-10": "cifar10",
    "cifar_10": "cifar10",
    "cifar-100": "cifar100",
    "cifar_100": "cifar100",
    "stl-10": "stl10",
    "stl_10": "stl10",
    "sun": "sun397",
    "oxfordpets": "oxford_pets",
    "oxford-pets": "oxford_pets",
    "oxford_iiit_pet": "oxford_pets",
    "oxford-iiit-pet": "oxford_pets",
    "flowers": "flowers102",
    "flowers-102": "flowers102",
    "flowers_102": "flowers102",
    "fgvc": "fgvc_aircraft",
    "fgvcaircraft": "fgvc_aircraft",
    "fgvc-aircraft": "fgvc_aircraft",
    "aircraft": "fgvc_aircraft",
    "imagenet1k": "imagenet",
    "imagenet-1k": "imagenet",
    "ilsvrc2012": "imagenet",
    "caltech-101": "caltech101",
    "caltech_101": "caltech101",
    "caltech-256": "caltech256",
    "caltech_256": "caltech256",
    "stanfordcars": "stanford_cars",
    "stanford-cars": "stanford_cars",
    "cars": "stanford_cars",
}


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower().replace(" ", "_")
    return DATASET_ALIASES.get(key, key)


def parse_eval_datasets(value: Optional[str]) -> list[str]:
    if value is None or value.strip().lower() in {"", "all"}:
        return list(EVAL_DATASETS)
    parsed = []
    for raw_name in value.split(","):
        name = normalize_dataset_name(raw_name)
        if name not in EVAL_DATASETS:
            raise ValueError(f"Unknown eval dataset: {raw_name}")
        if name not in parsed:
            parsed.append(name)
    return parsed


def get_dataset_split(name: str, default: str = "test") -> str:
    return DATASET_SPLITS.get(normalize_dataset_name(name), default)


def get_dataset_display_name(name: str) -> str:
    key = normalize_dataset_name(name)
    return DATASET_DISPLAY_NAMES.get(key, key)


def _clean_class_name(name) -> str:
    if isinstance(name, (tuple, list)):
        name = name[0] if len(name) > 0 else ""
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="ignore")
    name = str(name).strip().lstrip("/")
    name = re.sub(r"^\d{3}\.", "", name)
    name = name.replace("_", " ").replace("/", " ")
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def _class_names_from_dataset(dataset) -> Optional[list[str]]:
    for attr in ("classes", "categories"):
        if hasattr(dataset, attr):
            raw_names = getattr(dataset, attr)
            if isinstance(raw_names, dict):
                raw_names = [name for name, _ in sorted(raw_names.items(), key=lambda kv: kv[1])]
            names = [_clean_class_name(name) for name in list(raw_names)]
            if names:
                return names
    if hasattr(dataset, "class_to_idx"):
        items = sorted(getattr(dataset, "class_to_idx").items(), key=lambda kv: kv[1])
        names = [_clean_class_name(name) for name, _ in items]
        if names:
            return names
    return None


def _find_imagenet_root(root: str, split: str) -> Optional[str]:
    candidates = [
        root,
        os.path.join(root, "ImageNet"),
        os.path.join(root, "imagenet"),
        os.path.join(root, "imagenet-1k"),
        os.path.join(root, "ILSVRC2012"),
    ]
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, split)):
            return candidate
    return None


def _load_imagenet_wnid_to_classes(root: str) -> Optional[dict[str, tuple[str, ...]]]:
    try:
        from torchvision.datasets.imagenet import load_meta_file
        return load_meta_file(root)[0]
    except Exception:
        pass

    meta_paths = [
        os.path.join(root, "devkit", "data", "meta.mat"),
        os.path.join(root, "devkit", "ILSVRC2012_devkit_t12", "data", "meta.mat"),
        os.path.join(root, "ILSVRC2012_devkit_t12", "data", "meta.mat"),
    ]
    meta_path = next((path for path in meta_paths if os.path.exists(path)), None)
    if meta_path is None:
        return None

    try:
        import scipy.io as sio

        meta = sio.loadmat(meta_path, squeeze_me=True)["synsets"]
        nums_children = list(zip(*meta))[4]
        leaf_nodes = [meta[idx] for idx, num_children in enumerate(nums_children) if num_children == 0]
        wnids, classes = list(zip(*leaf_nodes))[1:3]
        return {
            wnid: tuple(str(cls).split(", "))
            for wnid, cls in zip(wnids, classes)
        }
    except Exception:
        return None


def _load_imagenet_val_wnids(root: str) -> Optional[list[str]]:
    try:
        from torchvision.datasets.imagenet import load_meta_file
        return load_meta_file(root)[1]
    except Exception:
        pass

    meta_paths = [
        os.path.join(root, "devkit", "data", "meta.mat"),
        os.path.join(root, "devkit", "ILSVRC2012_devkit_t12", "data", "meta.mat"),
        os.path.join(root, "ILSVRC2012_devkit_t12", "data", "meta.mat"),
    ]
    gt_paths = [
        os.path.join(root, "devkit", "data", "ILSVRC2012_validation_ground_truth.txt"),
        os.path.join(
            root,
            "devkit",
            "ILSVRC2012_devkit_t12",
            "data",
            "ILSVRC2012_validation_ground_truth.txt",
        ),
        os.path.join(
            root,
            "ILSVRC2012_devkit_t12",
            "data",
            "ILSVRC2012_validation_ground_truth.txt",
        ),
    ]
    meta_path = next((path for path in meta_paths if os.path.exists(path)), None)
    gt_path = next((path for path in gt_paths if os.path.exists(path)), None)
    if meta_path is None or gt_path is None:
        return None

    try:
        import scipy.io as sio

        meta = sio.loadmat(meta_path, squeeze_me=True)["synsets"]
        nums_children = list(zip(*meta))[4]
        leaf_nodes = [meta[idx] for idx, num_children in enumerate(nums_children) if num_children == 0]
        idcs, wnids = list(zip(*leaf_nodes))[:2]
        idx_to_wnid = {int(idx): str(wnid) for idx, wnid in zip(idcs, wnids)}
        with open(gt_path, "r") as f:
            val_ids = [int(line.strip()) for line in f if line.strip()]
        return [idx_to_wnid[idx] for idx in val_ids]
    except Exception:
        return None


class ImageNetFolder(datasets.ImageFolder):
    """ImageNet loader for already-extracted train/val/devkit directories."""

    def __init__(self, root: str, split: str = "val", transform=None):
        split_dir = os.path.join(root, split)
        super().__init__(split_dir, transform=transform)
        self.imagenet_root = root
        self.split = split
        self.wnids = list(self.classes)
        self.wnid_to_idx = dict(self.class_to_idx)

        wnid_to_classes = _load_imagenet_wnid_to_classes(root)
        if wnid_to_classes is None:
            return

        self.classes = [
            wnid_to_classes.get(wnid, (wnid,))
            for wnid in self.wnids
        ]
        self.class_to_idx = {
            cls: idx
            for idx, names in enumerate(self.classes)
            for cls in names
        }


class ImageNetFlatVal(Dataset):
    """ImageNet val loader for flat ILSVRC2012_val_*.JPEG plus extracted devkit."""

    def __init__(self, root: str, transform=None):
        self.root = root
        self.transform = transform
        self.split = "val"
        val_dir = os.path.join(root, "val")
        if not os.path.isdir(val_dir):
            raise RuntimeError("ImageNet val directory not found")

        wnid_to_classes = _load_imagenet_wnid_to_classes(root)
        val_wnids = _load_imagenet_val_wnids(root)
        if wnid_to_classes is None or val_wnids is None:
            raise RuntimeError("ImageNet devkit metadata not found")

        self.wnids = sorted(wnid_to_classes.keys())
        self.wnid_to_idx = {wnid: idx for idx, wnid in enumerate(self.wnids)}
        self.classes = [wnid_to_classes[wnid] for wnid in self.wnids]
        self.class_to_idx = {
            cls: idx
            for idx, names in enumerate(self.classes)
            for cls in names
        }

        image_files = sorted(
            os.path.join(val_dir, fname)
            for fname in os.listdir(val_dir)
            if fname.lower().endswith((".jpeg", ".jpg", ".png"))
        )
        if len(image_files) == 0:
            raise RuntimeError("ImageNet flat val directory has no images")
        if len(image_files) != len(val_wnids):
            raise RuntimeError(
                f"ImageNet val image count ({len(image_files)}) does not match devkit labels ({len(val_wnids)})"
            )
        self.samples = [
            (path, self.wnid_to_idx[wnid])
            for path, wnid in zip(image_files, val_wnids)
            if wnid in self.wnid_to_idx
        ]
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image

        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _safe_rgb(img, fallback_size=224):
    from PIL import Image
    try:
        if img.mode == "RGB":
            return img
        return img.convert("RGB")
    except Exception:
        return Image.new("RGB", (fallback_size, fallback_size), (0, 0, 0))


def safe_collate(batch):
    clean = []
    for item in batch:
        if item is None:
            continue
        if isinstance(item, (tuple, list)) and len(item) == 2:
            img, lbl = item
            if img is None:
                continue
            if isinstance(img, torch.Tensor) and img.dim() == 3 and img.size(0) == 3:
                clean.append((img, lbl))
        else:
            clean.append(item)
    if len(clean) == 0:
        return torch.zeros(0, 3, 224, 224), torch.zeros(0, dtype=torch.long)
    return torch.utils.data.dataloader.default_collate(clean)


def get_transform(
    is_train: bool = True,
    size: int = 224,
    official_clip_preprocess: bool = False,
):
    if official_clip_preprocess:
        base = [
            transforms.Lambda(lambda img: _safe_rgb(img, fallback_size=size)),
            transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
        ]
        if is_train:
            base.insert(1, transforms.RandomHorizontalFlip())
        return transforms.Compose(base)

    base = [
        transforms.Lambda(lambda img: _safe_rgb(img, fallback_size=size)),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ]
    if is_train:
        base.insert(1, transforms.RandomHorizontalFlip())
    return transforms.Compose(base)


def get_dataset(
    name: str,
    root: str,
    split: str = "test",
    size: int = 224,
    transform=None,
    official_clip_preprocess: bool = False,
):
    if transform is None:
        transform = get_transform(
            is_train=(split == "train"),
            size=size,
            official_clip_preprocess=official_clip_preprocess,
        )
    name_lower = normalize_dataset_name(name)

    try:
        if name_lower == "cifar10":
            train = split == "train"
            ds = datasets.CIFAR10(root=root, train=train, download=False, transform=transform)
        elif name_lower == "cifar100":
            train = split == "train"
            ds = datasets.CIFAR100(root=root, train=train, download=False, transform=transform)
        elif name_lower == "stl10":
            split_name = "train" if split == "train" else "test"
            ds = datasets.STL10(root=root, split=split_name, download=False, transform=transform)
        elif name_lower == "sun397":
            # Some archives unpack as root/SUN397/SUN397/<letter>/<class>,
            # whereas torchvision expects root/SUN397/<letter>/<class>.
            # Select the parent that makes its internal data directory point
            # directly at the folder containing the letter directories.
            nested_root = os.path.join(root, "SUN397")
            sun_root = nested_root if os.path.isdir(os.path.join(nested_root, "SUN397")) else root
            ds = datasets.SUN397(root=sun_root, download=False, transform=transform)
        elif name_lower == "food101":
            split_name = "train" if split == "train" else "test"
            ds = datasets.Food101(root=root, split=split_name, download=False, transform=transform)
        elif name_lower == "oxford_pets":
            split_name = "trainval" if split in {"train", "val", "trainval"} else "test"
            ds = datasets.OxfordIIITPet(
                root=root, split=split_name, target_types="category",
                download=False, transform=transform,
            )
        elif name_lower == "flowers102":
            split_name = split if split in {"train", "val", "test"} else "test"
            ds = datasets.Flowers102(root=root, split=split_name, download=False, transform=transform)
        elif name_lower == "dtd":
            split_name = split if split in {"train", "val", "test"} else "test"
            ds = datasets.DTD(root=root, split=split_name, download=False, transform=transform)
        elif name_lower == "eurosat":
            ds = datasets.EuroSAT(root=root, download=False, transform=transform)
        elif name_lower == "fgvc_aircraft":
            split_name = "trainval" if split in {"train", "val", "trainval"} else "test"
            ds = datasets.FGVCAircraft(
                root=root, split=split_name, annotation_level="variant",
                download=False, transform=transform,
            )
        elif name_lower == "imagenet":
            split_name = "train" if split == "train" else "val"
            imagenet_root = _find_imagenet_root(root, split_name)
            if imagenet_root is None:
                return None
            try:
                ds = datasets.ImageNet(root=imagenet_root, split=split_name, transform=transform)
            except Exception:
                try:
                    ds = ImageNetFolder(root=imagenet_root, split=split_name, transform=transform)
                except Exception:
                    if split_name != "val":
                        return None
                    ds = ImageNetFlatVal(root=imagenet_root, transform=transform)
        elif name_lower == "caltech101":
            candidates = [
                os.path.join(root, "caltech101", "101_ObjectCategories"),
                os.path.join(root, "caltech101", "caltech-101", "101_ObjectCategories"),
                os.path.join(root, "101_ObjectCategories"),
            ]
            caltech_dir = next((path for path in candidates if os.path.isdir(path)), None)
            if caltech_dir is None:
                return None
            # The official archive includes BACKGROUND_Google, which is not one
            # of the 101 evaluation classes.  Drop it and remap labels.
            ds = FilteredImageFolder(
                caltech_dir, transform=transform, excluded_classes=("BACKGROUND_Google",)
            )
        elif name_lower == "caltech256":
            candidates = [
                os.path.join(root, "caltech256", "256_ObjectCategories"),
                os.path.join(root, "256_ObjectCategories"),
            ]
            caltech_dir = next((path for path in candidates if os.path.isdir(path)), None)
            if caltech_dir is None:
                return None
            ds = FilteredImageFolder(caltech_dir, transform=transform)
        elif name_lower == "stanford_cars":
            split_name = "train" if split == "train" else "test"
            ds = datasets.StanfordCars(root=root, split=split_name, download=False, transform=transform)
        elif name_lower == "pcam":
            split_name = split if split in {"train", "val", "test"} else "test"
            ds = PCAMH5(root=root, split=split_name, transform=transform)
        elif name_lower == "tiny_imagenet":
            tiny_dir = os.path.join(root, "tiny-imagenet-200")
            if os.path.isdir(tiny_dir):
                tiny_split = "train" if split == "train" else "val"
                ds = TinyImageNet(root=root, split=tiny_split, transform=transform)
            else:
                return None
        else:
            raise ValueError(f"未知数据集: {name}")
    except Exception:
        return None

    return ds


def get_class_names(name: str, dataset=None, root: Optional[str] = None) -> list[str]:
    if dataset is not None:
        dataset_names = _class_names_from_dataset(dataset)
        if dataset_names is not None:
            return dataset_names

    key = normalize_dataset_name(name)
    if key == "tiny_imagenet":
        return get_tiny_imagenet_class_names(root or "./data")

    mapping = {
        "cifar10": CIFAR10_CLASSES,
        "cifar100": CIFAR100_CLASSES,
        "caltech101": CALTECH101_CLASSES,
        "dtd": DTD_CLASSES,
        "flowers102": FLOWERS102_CLASSES,
        "pcam": PCAM_CLASSES,
    }
    if key not in mapping:
        raise ValueError(f"Unknown dataset or missing dataset-derived class names: {name}")
    names = mapping[key]
    if not names:
        raise ValueError(f"Missing class names for dataset: {name}")
    return names


def align_class_names(class_names: list[str], dataset) -> list[str]:
    if dataset is None:
        return class_names
    actual = None
    for attr in ("categories", "classes", "class_to_idx"):
        if hasattr(dataset, attr):
            val = getattr(dataset, attr)
            actual = len(val)
            break
    if actual is not None and 0 < actual < len(class_names):
        return class_names[:actual]
    return class_names


# ---------------------------------------------------------------------------
# Text feature helpers
# ---------------------------------------------------------------------------

CLIP_TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of many {}.",
    "a photo of the large {}.",
    "a photo of the small {}.",
    "a photo of a clean {}.",
    "a bright photo of a {}.",
    "a dark photo of a {}.",
    "a close-up photo of a {}.",
]


DATASET_TEMPLATES = {
    "food101": [
        "a photo of {}, a type of food.",
        "a close-up photo of {}, a type of food.",
    ],
    "oxford_pets": [
        "a photo of a {}, a type of pet.",
        "a photo of the {}, a type of pet.",
    ],
    "flowers102": [
        "a photo of a {}, a type of flower.",
        "a close-up photo of a {}, a type of flower.",
    ],
    "dtd": [
        "a photo of a {} texture.",
        "a close-up photo of a {} texture.",
        "a photo of a {} pattern.",
    ],
    "eurosat": [
        "a centered satellite photo of {}.",
        "a satellite photo of {}.",
    ],
    "fgvc_aircraft": [
        "a photo of a {}, a type of aircraft.",
        "a photo of the {}, a type of aircraft.",
    ],
    "stanford_cars": [
        "a photo of a {}.",
        "a photo of the {}.",
    ],
    "sun397": [
        "a photo of a {} scene.",
        "a photo of the {} scene.",
    ],
    "pcam": [
        "a histopathology image of {}.",
        "a pathology slide image of {}.",
    ],
}


def get_openai_imagenet_templates() -> list:
    try:
        import open_clip.zero_shot_metadata as metadata

        templates = getattr(metadata, "OPENAI_IMAGENET_TEMPLATES", None)
        if templates:
            return list(templates)
    except Exception:
        pass
    return CLIP_TEMPLATES


def get_templates_for_dataset(
    name: str,
    use_dataset_templates: bool = True,
    use_openai_templates: bool = True,
) -> list[str]:
    key = normalize_dataset_name(name)
    if use_dataset_templates and key in DATASET_TEMPLATES:
        return DATASET_TEMPLATES[key]
    if use_openai_templates:
        return get_openai_imagenet_templates()
    return CLIP_TEMPLATES


def _render_prompt(template, class_name: str) -> str:
    class_name = class_name.strip().replace("  ", " ")
    if callable(template):
        return str(template(class_name))
    return str(template).format(class_name)


def get_text_features(
    model,
    tokenizer,
    class_names: list[str],
    templates: Optional[list] = None,
    device: str = "cuda",
) -> torch.Tensor:
    if templates is None:
        templates = CLIP_TEMPLATES

    model.eval()
    all_features = []

    # Detect actual vocab size — open_clip may store embedding at either path
    vocab_size = 49408
    for attr in ("token_embedding", "transformer"):
        emb = getattr(model, attr, None)
        if emb is not None and hasattr(emb, "token_embedding"):
            emb = emb.token_embedding
        if emb is not None and hasattr(emb, "weight"):
            vocab_size = emb.weight.size(0)
            break

    with torch.no_grad():
        for template in templates:
            prompts = [
                _render_prompt(template, name)
                for name in class_names
            ]
            prompts = [p[:100] for p in prompts]
            tokens = tokenizer(prompts)
            tokens = tokens.clamp(0, vocab_size - 1)
            tokens = tokens.to(device)
            features = model.encode_text(tokens)
            features = F.normalize(features, dim=-1)
            all_features.append(features)

    text_features = torch.stack(all_features, dim=0).mean(dim=0)
    text_features = F.normalize(text_features, dim=-1)
    return text_features


# ---------------------------------------------------------------------------
# Evaluation (Robust implementations with label bounds checking)
# ---------------------------------------------------------------------------

def normalize_for_encoder(module, images: torch.Tensor) -> torch.Tensor:
    """Apply CLIP normalization attached to a model/encoder.

    Dataset tensors and adversarial examples stay in [0, 1]. Normalization is
    applied exactly once, immediately before the CLIP visual forward. Modules
    without attached statistics keep the previous identity behavior.
    """
    mean = getattr(module, "input_mean", None)
    std = getattr(module, "input_std", None)
    if mean is None or std is None:
        return images
    return (images - mean.to(device=images.device, dtype=images.dtype)) / std.to(
        device=images.device, dtype=images.dtype
    )

@torch.no_grad()
def evaluate(
    model,
    text_features: torch.Tensor,
    dataloader: DataLoader,
    device: str = "cuda",
    desc: str = "eval",
) -> float:
    from tqdm import tqdm as _tqdm

    model.eval()
    correct = 0
    total = 0
    max_class_id = text_features.size(0)

    for images, labels in _tqdm(dataloader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if images.size(0) == 0:
            continue
        valid_mask = (labels >= 0) & (labels < max_class_id)
        if not valid_mask.any():
            continue
        images = images[valid_mask]
        labels = labels[valid_mask]

        img_features = model.encode_image(normalize_for_encoder(model, images))
        img_features = F.normalize(img_features, dim=-1)

        logits = img_features @ text_features.T
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    return acc


def evaluate_adv(
    model,
    text_features: torch.Tensor,
    dataloader: DataLoader,
    attack,
    device: str = "cuda",
    desc: str = "eval_adv",
) -> float:
    from tqdm import tqdm as _tqdm

    model.eval()
    correct = 0
    total = 0
    max_class_id = text_features.size(0)

    for images, labels in _tqdm(dataloader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if images.size(0) == 0:
            continue
        valid_mask = (labels >= 0) & (labels < max_class_id)
        if not valid_mask.any():
            continue
        images = images[valid_mask]
        labels = labels[valid_mask]

        batch_text = text_features[labels]

        with torch.enable_grad():
            adv_images = attack.perturb(images, batch_text)

        with torch.no_grad():
            img_features = model.encode_image(normalize_for_encoder(model, adv_images))
            img_features = F.normalize(img_features, dim=-1)
            logits = img_features @ text_features.T
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    return acc


# ---------------------------------------------------------------------------
# Metrics tracking
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_sep(
    vision_encoder,
    separator,
    text_features: torch.Tensor,
    dataloader: DataLoader,
    device: str = "cuda",
    desc: str = "eval_sep",
) -> float:
    """Zero-shot accuracy using Separator-processed features.

    Uses separator.clean_head (z_c) to extract robust features, then
    compares them against text prototypes.  This must be used during
    final evaluation so the training and test topologies are aligned.
    """
    from tqdm import tqdm as _tqdm

    vision_encoder.eval()
    separator.eval()
    correct = 0
    total = 0
    max_class_id = text_features.size(0)

    for images, labels in _tqdm(dataloader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if images.size(0) == 0:
            continue
        valid_mask = (labels >= 0) & (labels < max_class_id)
        if not valid_mask.any():
            continue
        images = images[valid_mask]
        labels = labels[valid_mask]

        f = F.normalize(
            vision_encoder(normalize_for_encoder(vision_encoder, images)), dim=-1
        )
        z_c, _ = separator(f)
        img_features = F.normalize(z_c, dim=-1)

        logits = img_features @ text_features.T
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    return acc


def evaluate_adv_sep(
    vision_encoder,
    separator,
    text_features: torch.Tensor,
    dataloader: DataLoader,
    attack,
    device: str = "cuda",
    desc: str = "eval_adv_sep",
) -> float:
    """Adversarial accuracy using Separator-processed features."""
    from tqdm import tqdm as _tqdm

    vision_encoder.eval()
    separator.eval()
    correct = 0
    total = 0
    max_class_id = text_features.size(0)

    for images, labels in _tqdm(dataloader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if images.size(0) == 0:
            continue
        valid_mask = (labels >= 0) & (labels < max_class_id)
        if not valid_mask.any():
            continue
        images = images[valid_mask]
        labels = labels[valid_mask]

        batch_text = text_features[labels]

        with torch.enable_grad():
            adv_images = attack.perturb(images, batch_text)

        f = F.normalize(
            vision_encoder(normalize_for_encoder(vision_encoder, adv_images)), dim=-1
        )
        z_c, _ = separator(f)
        img_features = F.normalize(z_c, dim=-1)

        logits = img_features @ text_features.T
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    return acc


class AverageMeter:
    """Running average tracker."""

    def __init__(self, name: str = "", fmt: str = ".4f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0

    def __str__(self):
        return f"{self.name} {self.val:{self.fmt}} (avg {self.avg:{self.fmt}})"

