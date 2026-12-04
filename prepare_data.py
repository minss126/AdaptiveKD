import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageOps

from data_layout import ROOT, locate

def tiny(source, output):
    annotations = source / "val/val_annotations.txt"
    if not (source / "train").is_dir() or not annotations.is_file():
        raise ValueError("Expected the unmodified TinyImageNet release archive")
    rows = [line.split()[:2] for line in annotations.read_text().splitlines()]
    output.mkdir(parents=True)
    (output / "train").symlink_to(source / "train", target_is_directory=True)
    for filename, cls in rows:
        original = source / "val/images" / filename
        if not original.is_file():
            raise FileNotFoundError(original)
        target = output / "val" / cls / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(original)
    locate("tinyimagenet",output.parent,tiny=output,content=True)

def transform(im, method, rgb_first, orient):
    if orient:
        im = ImageOps.exif_transpose(im)
    if rgb_first:
        im = im.convert("RGB")
    return im.resize((64,64), Image.Resampling[method]).convert("RGB")

def original_for(source, rel):
    p = source / rel
    for ext in (".JPEG",".jpeg",".JPG",".jpg",".PNG",".png"):
        candidate = p.with_suffix(ext)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No original for {rel}; originals must use the ImageNet filenames")

def imagenet(source, output):
    expected = json.loads((ROOT / "reference/imagenet100_64_data.json").read_text())
    probes = json.loads((ROOT / "reference/imagenet100_64_resize_probes.json").read_text())
    candidates = [(r.name,rgb,orient) for r in Image.Resampling for rgb in (True,False) for orient in (False,True)]
    for row in probes:
        with Image.open(original_for(source, Path(row["filename"]))) as image:
            candidates = [c for c in candidates if
                          hashlib.sha256(transform(image,*c).tobytes()).hexdigest() == row["sha256"]]
        if not candidates:
            raise ValueError("No supported resize pipeline matches the reference probes. Use a verified copy of the prepared PNG dataset.")
    if len(candidates) > 1:
        print(f"{len(candidates)} resize pipelines match the probes; the full RGB hash will decide.")
    output.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for pipeline in candidates:
        with tempfile.TemporaryDirectory(prefix="imagenet-prepare-", dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            for split in ("train","val"):
                for cls, count in expected[split]["classes"].items():
                    sub = source / split / cls
                    if not sub.is_dir():
                        raise FileNotFoundError(f"Missing class folder: {sub}")
                    paths = sorted(p for p in sub.iterdir() if p.is_file() and
                                   p.suffix.lower() in {".jpeg",".jpg",".png"})
                    if len(paths) != count:
                        raise ValueError(f"{split}/{cls}: expected {count} source images, found {len(paths)}")
                    dest = staging / split / cls
                    dest.mkdir(parents=True)
                    for p in paths:
                        with Image.open(p) as im:
                            transform(im,*pipeline).save(dest / (p.stem+".png"))
            try:
                locate("imagenet100_64",staging.parent,imagenet=staging,content=True)
            except ValueError as exc:
                last_error = exc
                continue
            os.rename(staging,output)
            print("Verified complete ImageNet100-64 dataset (sample order and pixel hashes).")
            return
    raise ValueError(f"No matching resize pipeline passed the full fingerprint: {last_error}. "
                     "Use a verified copy of the prepared PNG dataset.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare the paper's image datasets.")
    p.add_argument("dataset",choices=("tinyimagenet","imagenet100_64"))
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        p.error("The output must not exist (source data will not be modified).")
    (tiny if a.dataset == "tinyimagenet" else imagenet)(a.source.resolve(),a.output.resolve())
