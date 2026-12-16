# Expected dataset layout

Set `DATA_ROOT` to a directory containing the datasets below. Torchvision
datasets may download themselves when their licenses and providers permit it.
Datasets requiring registration or manual acceptance must be downloaded by the
user.

```text
DATA_ROOT/
  tiny-imagenet-200/
    train/
    val/
      images/
      val_annotations.txt
    wnids.txt
    words.txt
  cifar-10-batches-py/
  cifar-100-python/
  stl10_binary/
  SUN397/
  food-101/
  oxford-iiit-pet/
  flowers-102/
  dtd/
  eurosat/
  fgvc-aircraft-2013b/
  imagenet/
    val/
  caltech-101/
  caltech-256/
  stanford-cars/
  pcam/
```

Minor naming differences can be handled by `evaluation/utils.py`. The smoke test checks only the source directory.

The evaluation suite contains:

1. Tiny-ImageNet (source)
2. CIFAR-10
3. CIFAR-100
4. STL-10
5. SUN397
6. Food101
7. Oxford-IIIT Pets
8. Flowers102
9. DTD
10. EuroSAT
11. FGVC-Aircraft
12. ImageNet
13. Caltech-101
14. Caltech-256
15. Stanford Cars
16. PatchCamelyon (PCAM)

