"""
Data preparation.

    python scripts/prepare_data.py splits  [--config my.yaml]
        raw videos -> <splits_dir>/raw/{train,val,test}.json

    python scripts/prepare_data.py augment [--config my.yaml] [--splits train val test]
        rotated copies (90cw / 90ccw / 180) of every frame+mask -> <augmented_dir>/,
        <splits_dir>/augmented/{split}.json and <splits_dir>/merged/{split}.json
        (original + rotated, what training reads by default)

    python scripts/prepare_data.py remap a.json b.json --map /content/data=/home/me/data [--out-dir DIR]
        rewrite frame/mask path prefixes in existing JSONs (e.g. made on Colab)

    python scripts/prepare_data.py stats   [--config my.yaml]
        keypoint visibility and occlusion-flag counts per split

Most videos (except trachea_4) show the needle in a bottom-half U orientation,
hence the offline rotations; small random affines are added during training.
"""

from __future__ import annotations

import collections
import json
import shutil
import warnings
from pathlib import Path

import cv2
import numpy as np

import argparse

from curved_needle_tracking.config import add_config_args, Config
from curved_needle_tracking.dataset import keypoint_validity, load_annotations, save_annotations

SPLITS = ("train", "val", "test")
ROTATIONS = {  # suffix -> cv2 rotation code
    "_90cw": cv2.ROTATE_90_CLOCKWISE,
    "_90ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "_180": cv2.ROTATE_180,
}


# ---- splits --------------------------------------------------------------------
def _occlusion_flag(kp: dict, name: str, video: str, frame_id: str):
    """Flags are stored as "needle_tip" (trachea_4) or "tip" (most others); try both."""
    occ = kp.get("occluded") or {}
    for key in (f"needle_{name}", name):
        if key in occ:
            return occ[key]
    raise KeyError(f"No occlusion flag for '{name}' in {video}/{frame_id}. If this video has "
                   f"no occlusion annotations, add it to force_visible_videos.")


def build_video_splits(cfg: Config, split: str) -> list[dict]:
    data_root = Path(cfg.data_root)
    force_visible = set(cfg.force_visible_videos)
    data = []
    for video in cfg.split_videos[split]:
        # masks must be named frame_xxxxxx_needle_mask.png so sorted order matches frames
        frames = sorted((data_root / video / "frames").glob("*.jpg"))
        masks = sorted((data_root / video / "masks").glob("*.png"))
        if len(frames) != len(masks):
            warnings.warn(f"{video}: {len(frames)} frames but {len(masks)} masks; "
                          f"pairing by sorted order may be wrong.")
        step = cfg.every_nframes if split == "train" else 1
        frames, masks = frames[::step], masks[::step]

        kp_source = data_root / video / "keypoints.json"
        with open(kp_source) as f:
            keypoints = json.load(f)["frames"]

        print(f"[{split}] {video}: {len(frames)} frames")
        for frame_path, mask_path in zip(frames, masks):
            fid = frame_path.stem
            kp = keypoints[fid]
            if video in force_visible:
                tail_occ = tip_occ = False
            else:
                tail_occ = _occlusion_flag(kp, "tail", video, fid)
                tip_occ = _occlusion_flag(kp, "tip", video, fid)
            data.append({
                "video_name": video, "frame_id": fid, "type": "original",
                "frame_path": str(frame_path), "mask_path": str(mask_path), "kp_source": str(kp_source),
                "tail_coords": kp["needle_tail"], "tip_coords": kp["needle_tip"],
                "tail_occluded": tail_occ, "tip_occluded": tip_occ,
            })
    return data


def cmd_splits(cfg: Config, args) -> None:
    for split in cfg.split_videos:
        data = build_video_splits(cfg, split)
        path = Path(cfg.splits_dir) / "raw" / f"{split}.json"
        save_annotations(data, path)
        print(f"wrote {len(data)} annotations -> {path}")


# ---- offline rotation augmentation ----------------------------------------------
def rotate_keypoint(kp, W: int, H: int, suffix: str):
    if kp is None:
        return None
    x, y = kp
    if suffix == "_90cw":
        return [H - y, x]
    if suffix == "_90ccw":
        return [y, W - x]
    if suffix == "_180":
        return [W - x, H - y]
    return list(kp)


def _imread(path: str, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"Could not read {path} (if the JSON was made elsewhere, set path_remap)")
    return img


def _save_rotated(image, original_path: str, suffix: str, out_dir: Path) -> str:
    p = Path(original_path)
    out = out_dir / f"{p.stem}{suffix}{p.suffix}"
    if not cv2.imwrite(str(out), image):
        raise IOError(f"Failed to write {out}")
    return str(out)


def augment_annotations(annotations: list[dict], augmented_dir: Path) -> list[dict]:
    out = []
    for i, ann in enumerate(annotations):
        frame = _imread(ann["frame_path"])
        mask = _imread(ann["mask_path"], cv2.IMREAD_GRAYSCALE)
        H, W = frame.shape[:2]
        frames_dir = augmented_dir / ann["video_name"] / "frames"
        masks_dir = augmented_dir / ann["video_name"] / "masks"
        frames_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        for suffix, code in ROTATIONS.items():
            out.append({
                "video_name": ann["video_name"],
                "frame_id": ann["frame_id"] + suffix,
                "type": suffix,
                "frame_path": _save_rotated(cv2.rotate(frame, code), ann["frame_path"], suffix, frames_dir),
                "mask_path": _save_rotated(cv2.rotate(mask, code), ann["mask_path"], suffix, masks_dir),
                "tail_coords": rotate_keypoint(ann.get("tail_coords"), W, H, suffix),
                "tip_coords": rotate_keypoint(ann.get("tip_coords"), W, H, suffix),
                "tail_occluded": ann.get("tail_occluded"),
                "tip_occluded": ann.get("tip_occluded"),
            })
        if (i + 1) % 200 == 0:
            print(f"  augmented {i + 1}/{len(annotations)}")
    return out


def cmd_augment(cfg: Config, args) -> None:
    splits_dir = Path(cfg.splits_dir)
    for split in args.splits:
        raw = splits_dir / "raw" / f"{split}.json"
        if not raw.exists():
            print(f"skipping {split}: {raw} not found")
            continue
        original = load_annotations(raw, cfg.path_remap)
        print(f"[{split}] augmenting {len(original)} frames")
        augmented = augment_annotations(original, Path(cfg.augmented_dir))
        save_annotations(augmented, splits_dir / "augmented" / f"{split}.json")
        merged = splits_dir / "merged" / f"{split}.json"
        save_annotations(original + augmented, merged)
        print(f"[{split}] {len(original)} original + {len(augmented)} rotated -> {merged}")


# ---- path remapping --------------------------------------------------------------
def cmd_remap(cfg: Config, args) -> None:
    remap = dict(m.split("=", 1) for m in args.maps)
    for src in map(Path, args.json_files):
        anns = load_annotations(src, remap)
        if args.out_dir:
            dst = Path(args.out_dir) / src.name
        else:
            shutil.copy2(src, src.with_suffix(src.suffix + ".bak"))
            dst = src
        save_annotations(anns, dst)
        missing = sum(not Path(a[k]).exists() for a in anns for k in ("frame_path", "mask_path"))
        print(f"{src} -> {dst} ({len(anns)} annotations, missing files: {missing})")


# ---- label statistics ------------------------------------------------------------
def cmd_stats(cfg: Config, args) -> None:
    for name, path in {"train": cfg.train_json, "val": cfg.val_json, "test": cfg.test_json}.items():
        if not Path(path).exists():
            print(f"{name}: {path} not found")
            continue
        anns = load_annotations(path)
        v = np.array([keypoint_validity(a) for a in anns], dtype=float).reshape(-1, 2)
        print(f"{name} ({path}): n={len(anns)}")
        if len(anns):
            print(f"  usable keypoints: tail={v[:, 0].mean():.3f} tip={v[:, 1].mean():.3f}")
        print("  tail_occluded:", dict(collections.Counter(a.get("tail_occluded") for a in anns)))
        print("  tip_occluded: ", dict(collections.Counter(a.get("tip_occluded") for a in anns)))
        print("  tail_coords None:", sum(a.get("tail_coords") is None for a in anns),
              "| tip_coords None:", sum(a.get("tip_coords") is None for a in anns))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    subs = {name: sub.add_parser(name) for name in ("splits", "augment", "remap", "stats")}
    for sp in subs.values():
        add_config_args(sp)
    subs["augment"].add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    subs["remap"].add_argument("json_files", nargs="+")
    subs["remap"].add_argument("--map", dest="maps", action="append", required=True, metavar="OLD=NEW")
    subs["remap"].add_argument("--out-dir", default=None,
                               help="Default: rewrite in place, keeping a .bak copy.")

    args = parser.parse_args()
    cfg = Config.load(args.config, args.overrides)
    {"splits": cmd_splits, "augment": cmd_augment, "remap": cmd_remap, "stats": cmd_stats}[args.command](cfg, args)


if __name__ == "__main__":
    main()
