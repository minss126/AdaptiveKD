import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    "tinyimagenet": ("tiny-imagenet-200", 200, 100000, 10000),
    "imagenet100_64": ("imagenet100_resized_64_png", 100, 0, 0),
}
IMAGE_EXTS = frozenset(".jpg .jpeg .png .ppm .bmp .pgm .tif .tiff .webp".split())

def snapshot(root, content=False):
    if content:
        from PIL import Image
    result = {}
    for split in ("train", "val"):
        base = root / split
        classes = {}
        order = hashlib.sha256()
        pixels = hashlib.sha256()
        for folder in sorted(p for p in base.iterdir() if p.is_dir()):
            count = 0
            for parent, _, files in sorted(os.walk(folder, followlinks=True)):
                for file in sorted(files):
                    path = Path(parent, file)
                    if path.suffix.lower() not in IMAGE_EXTS:
                        continue
                    count += 1
                    order.update(f"{folder.name}/{file}\n".encode())
                    if content:
                        with Image.open(path) as image:
                            rgb = image.convert("RGB")
                            pixels.update(f"{rgb.width}x{rgb.height}:".encode())
                            pixels.update(rgb.tobytes())
            classes[folder.name] = count
        result[split] = {"classes": classes, "sample_order_sha256": order.hexdigest()}
        if content:
            result[split]["rgb_sha256"] = pixels.hexdigest()
    return result

def locate(dataset, data_root, tiny=None, imagenet=None, *, content=False):
    if dataset.startswith("cifar"):
        sub = "cifar-10-batches-py" if dataset == "cifar10" else "cifar-100-python"
        names = ([f"data_batch_{i}" for i in range(1, 6)] + ["test_batch", "batches.meta"]
                 if dataset == "cifar10" else ["train", "test", "meta"])
        if not all((data_root / sub / name).is_file() for name in names):
            raise ValueError(f"Extract the official {dataset} Python archive into {data_root}")
        return data_root
    name, nc, ntrain, nval = FOLDERS[dataset]
    root = (tiny if dataset == "tinyimagenet" else imagenet) or data_root / name
    try:
        actual = snapshot(root, content=content)
    except OSError as exc:
        raise ValueError(f"{dataset} requires {root}/train and {root}/val, both class-folder organized") from exc
    expected_file = ROOT / "reference" / f"{dataset}_data.json"
    expected = json.loads(expected_file.read_text()) if expected_file.is_file() else None
    for split, count in (("train", ntrain), ("val", nval)):
        classes = actual[split]["classes"]
        if len(classes) != nc or not all(classes.values()) or (count and sum(classes.values()) != count):
            raise ValueError(f"{dataset}/{split} is incomplete or not organized by class")
        if expected:
            for key, val in actual[split].items():
                if val != expected[split][key]:
                    raise ValueError(f"{dataset}/{split}: {key} differs from the paper dataset")
    if actual["train"]["classes"].keys() != actual["val"]["classes"].keys():
        raise ValueError(f"{dataset}: train/val class IDs differ")
    return root

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check the benchmark image layout.")
    p.add_argument("root", type=Path)
    p.add_argument("--pixels", action="store_true")
    a = p.parse_args()
    print(json.dumps(snapshot(a.root, a.pixels), indent=2))
