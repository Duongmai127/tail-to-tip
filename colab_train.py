# =====================================================================================
# Ordered visible-shaft study: train ONE arm x ONE seed on Colab, then evaluate it on val.
#
# Paste the whole file into one Colab cell (GPU runtime: L4 or A100; E2 needs ~18 GB at batch 16,
# so a 16-GB T4 is too small) and run it. It drives the repo's own scripts/train.py and
# scripts/evaluate.py with the study's base config (configs/example_polyline.yaml) and the
# launcher's arm overrides and evaluation settings, so a Colab run is the same experiment as a
# run of scripts/launch_polyline.sh (docs/ordered_shaft/README.md).
#
# Needs, on Google Drive (CFG["drive_tars"]):
#     needle_data.tar           frames + raw masks + keypoints.json   -> data/
#     needle_masks.tar          filtered masks (<= 3 pieces)          -> masks_filtered/
#     needle_splits_pieces.tar  splits/{eligible,final}_pieces/*.json (dense centerline pieces)
#     needle_code.tar           the code (CFG["code_tar"]), from the repo root:
#         git archive --format=tar -o /tmp/needle_code.tar HEAD && git rev-parse --short HEAD > /tmp/COMMIT \
#           && tar rf /tmp/needle_code.tar -C /tmp COMMIT \
#           && rclone copy /tmp/needle_code.tar eric-gdrive:surturing_perception/needle-dataset/
# Without that tar the repo is cloned from GitHub (CFG["repo_url"], CFG["branch"]); for a private
# repo that needs a GitHub token as a Colab secret (key icon) named CFG["github_token_secret"].
#
# Results (on Drive, survive a disconnect): CFG["runs_dir"]/<arm>_s<seed>/
#     best_model.pt, last_model.pt, history.csv, config.yaml, train.log
#     val_eval/, val_sequences/, val_eval.log      (final rule: heatmap peak > 0.3, 5-frame majority)
# A run whose history.csv already has `epochs` rows is not retrained (only evaluated); an
# unfinished one is moved aside (<run>.incomplete.<date>) and retrained from scratch (train.py
# cannot resume).
#
# Speed (none of these change what the model sees):
#   * data unpacked once to the local disk (not read through the Drive mount);
#   * frame cache: the training frames are resized to img_size once and stored as BMP, with the
#     labels scaled to match; the loaders then skip the 1080-px PNG decode + resize (~20 ms per
#     sample -> ~1 ms). Same pixels as resizing on the fly (cv2 INTER_LINEAR, masks INTER_NEAREST).
#     ~1.8 MB per frame, ~10 GB for train + val at frame_stride 2;
#   * the repo's target rendering (heatmaps, shaft fields) only computes the non-zero window:
#     bit-identical maps, ~5x faster;
#   * one data-loader worker per CPU, channels_last, cuDNN benchmark, mixed precision (base config);
#   * optional torch.compile (CFG["compile_model"], off: ~1-2 min warm-up, not tested on these heads).
# =====================================================================================

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

CFG = dict(
    arm="E2",  # "baseline" (mask + tail/tip heatmaps) | "E2" (+ shaft fields + polyline head) | "E1" | "E4"
    seed=29,
    epochs=40,
    # ---- code: the tar on Drive if it exists (no GitHub access needed), else a git clone ----
    code_tar="needle_code.tar",  # in drive_tars; made with `git archive` (docs/ordered_shaft/README.md)
    repo_url="https://github.com/ALISS-ARPAH/suture-needle-tracking-training.git",
    branch="ordered-shaft",
    github_token_secret="GH_TOKEN",  # Colab secret with a GitHub token ("" = public repo, no token)
    repo_dir="/content/repo",
    # ---- data / results ---------------------------------------------------------------
    drive_tars="/content/drive/MyDrive/surturing_perception/needle-dataset",
    work_dir="/content/needle",  # local disk
    runs_dir="/content/drive/MyDrive/needle_runs/polyline",
    # ---- speed ------------------------------------------------------------------------
    frame_cache=True,
    num_workers=None,  # None = one per CPU
    compile_model=False,
    # ---- after training ---------------------------------------------------------------
    evaluate=True,
    # ---- debugging --------------------------------------------------------------------
    smoke_test=False,  # True: 1 epoch on 96 train / 48 val frames, run dir <arm>_s<seed>_smoke
)

ARMS = {  # = scripts/launch_polyline.sh
    "baseline": ["shaft_fields=false", "polyline_head=false"],
    "E1": ["polyline_head=false"],
    "E2": [],
    "E4": ["shaft_fields=false"],
}
EVAL_SET = [  # = EVAL_SET of scripts/launch_polyline.sh (val = splits/final_pieces)
    "presence_source=heatmap", "presence_thresh=0.3", "visibility_smoothing=majority", "majority_window=5",
    "metric_ref_size=768", "kp_tol_px=[9.0,6.0]", "id_near_px=22.5",
]
TARS = (("needle_data.tar", "data"), ("needle_masks.tar", "masks_filtered"),
        ("needle_splits_pieces.tar", "splits/eligible_pieces"))
OLD_ROOTS = {  # absolute prefixes inside the split JSONs (server paths) -> folders under work_dir
    "/cranberry-2/ARPA-H/Vanderbilt/Suturing Task 3.7/Annotated Suturing Perception Training Data/Data for Training": "data",
    "/home/maix1/curved-needle-tracking/outputs/mask_pieces/masks": "masks_filtered",
}
COORD_KEYS = ("tail_coords", "tip_coords")


# =====================================================================================
# 1. Colab setup: Drive, code, packages, data
# =====================================================================================
def sh(*cmd, **kw):
    subprocess.run(list(cmd), check=True, **kw)


def mount_drive(cfg):
    if any(str(cfg[k]).startswith("/content/drive") for k in ("drive_tars", "runs_dir")) \
            and not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")


def get_code(cfg):
    repo = Path(cfg["repo_dir"])
    code_tar = Path(cfg["drive_tars"]) / cfg["code_tar"] if cfg["code_tar"] else None
    if code_tar is not None and code_tar.exists():  # no GitHub access needed
        shutil.rmtree(repo, ignore_errors=True)
        repo.mkdir(parents=True)
        with tarfile.open(code_tar) as tf:
            try:
                tf.extractall(repo, filter="data")
            except TypeError:
                tf.extractall(repo)
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(code_tar.stat().st_mtime))
        commit = (repo / "COMMIT").read_text().strip() if (repo / "COMMIT").exists() else "?"
        print(f"code: {code_tar.name} (uploaded {stamp}, commit {commit})")
        return repo
    url = cfg["repo_url"]
    if cfg["github_token_secret"]:
        try:
            from google.colab import userdata
            token = userdata.get(cfg["github_token_secret"])
            url = url.replace("https://", f"https://x-access-token:{token}@")
        except Exception as e:  # secret missing / no notebook access: try without (public repo)
            print(f"no GitHub token ({type(e).__name__}); cloning without one")
    try:  # errors are re-raised without the command line, which holds the token
        if not (repo / ".git").is_dir():
            sh("git", "clone", "-q", "--depth", "1", "-b", cfg["branch"], url, str(repo))
        else:  # newest commit of the branch, local changes dropped
            sh("git", "-C", str(repo), "fetch", "-q", "--depth", "1", url, cfg["branch"])
            sh("git", "-C", str(repo), "checkout", "-q", "-B", cfg["branch"], "FETCH_HEAD")
    except subprocess.CalledProcessError:
        raise RuntimeError(f"git could not get branch {cfg['branch']!r} of {cfg['repo_url']} (private repo: "
                           f"is the Colab secret {cfg['github_token_secret']!r} set, with notebook access?)") from None
    sh("git", "-C", str(repo), "remote", "set-url", "origin", cfg["repo_url"])  # no token left in .git/config
    head = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    print(f"code: {cfg['branch']} @ {head.stdout.strip()}")
    return repo


def install(repo):
    """The repo's pinned versions of the pure-Python packages; Colab's torch / numpy / scipy / pandas.
    cv2.ximgproc (thinning) needs an opencv *contrib* build owning the shared cv2/ folder."""
    want = {"albumentations": "2.0.8", "albucore": "0.0.24", "segmentation-models-pytorch": "0.5.0"}

    def ver(pkg):
        try:
            return version(pkg)
        except Exception:
            return None

    need = [f"{p}=={v}" for p, v in want.items() if ver(p) != v]
    if need:
        if "albumentations" in sys.modules:
            raise RuntimeError("albumentations is already imported here: Runtime > Restart session, then rerun")
        sh(sys.executable, "-m", "pip", "install", "-q", *need)
    check = "import cv2; cv2.ximgproc.thinning"
    if subprocess.run([sys.executable, "-c", check], capture_output=True).returncode != 0:
        v = ver("opencv-python-headless") or ver("opencv-python") or ver("opencv-contrib-python")
        pkg = f"opencv-contrib-python-headless=={v}" if v else "opencv-contrib-python-headless"
        print(f"cv2.ximgproc missing: installing {pkg} over the cv2/ folder")
        sh(sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", pkg)
        sh(sys.executable, "-c", check)
    sys.path.insert(0, str(repo / "src"))  # the cache step imports the repo's dataset module


def get_data(cfg):
    root = Path(cfg["work_dir"])
    root.mkdir(parents=True, exist_ok=True)
    for tar_name, folder in TARS:
        if (root / folder).is_dir():
            continue
        src = Path(cfg["drive_tars"]) / tar_name
        print(f"unpacking {src} -> {root} ...", flush=True)
        t = time.time()
        with tarfile.open(src) as tf:
            try:
                tf.extractall(root, filter="data")
            except TypeError:  # Python without extraction filters
                tf.extractall(root)
        print(f"  {time.time() - t:.0f} s")
    return root


# =====================================================================================
# 2. frame cache: training frames at img_size, labels scaled to match
# =====================================================================================
def _scaled(ann, sx, sy):
    a = dict(ann)
    for k in COORD_KEYS:
        if a.get(k) is not None:
            a[k] = [a[k][0] * sx, a[k][1] * sy]
    if a.get("centerline_points"):
        a["centerline_points"] = [[x * sx, y * sy] for x, y in a["centerline_points"]]
    if a.get("centerline_pieces"):
        a["centerline_pieces"] = [[[x * sx, y * sy] for x, y in pc] for pc in a["centerline_pieces"]]
    if abs(sx - sy) < 1e-9:  # unused by training; kept consistent
        for k in ("half_width_px", "centerline_length_px"):
            if isinstance(a.get(k), (int, float)):
                a[k] = a[k] * sx
    a["frame_cache_scale"] = [sx, sy]
    return a


def cache_split(json_in, json_out, root, cache, remap, size, stride, limit=None, workers=8):
    """Write json_out = json_in with the records the loader reads (every stride-th frame per video)
    pointing at img_size copies (frame BMP, mask PNG) and their labels scaled; the other records are
    unchanged (original frames, original px), so the JSON stays valid for any frame_stride."""
    import cv2
    from curved_needle_tracking.dataset import load_annotations, subsample_frames

    data = load_annotations(json_in, remap)
    if limit:
        data = data[:limit]
    used = {id(a) for a in subsample_frames(data, stride)}

    def one(a):
        if id(a) not in used:
            return a
        rel_f = Path(a["frame_path"]).relative_to(root)
        rel_m = Path(a["mask_path"]).relative_to(root)
        f_out, m_out = (cache / rel_f).with_suffix(".bmp"), (cache / rel_m).with_suffix(".png")
        img = None
        if not f_out.exists():
            img = cv2.imread(a["frame_path"])
            if img is None:
                raise FileNotFoundError(a["frame_path"])
            f_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(f_out), cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR))
        if not m_out.exists():
            m = cv2.imread(a["mask_path"], cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(a["mask_path"])
            m_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(m_out), cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST))
        if img is None:  # cached earlier: original size from the frame header
            h, w = _image_size(a["frame_path"])
        else:
            h, w = img.shape[:2]
        out = _scaled(a, size / w, size / h)
        out.update(frame_path=str(f_out), mask_path=str(m_out))
        return out

    with ThreadPoolExecutor(workers) as ex:  # cv2 releases the GIL
        out = list(ex.map(one, data))
    Path(json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(json_out).write_text(json.dumps(out))
    return len(used), len(data)


def _image_size(path):
    """(height, width) of a PNG / JPEG without decoding the pixels."""
    with open(path, "rb") as f:
        head = f.read(32)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return int.from_bytes(head[20:24], "big"), int.from_bytes(head[16:20], "big")
    import cv2
    h, w = cv2.imread(path).shape[:2]
    return h, w


# =====================================================================================
# 3. train + evaluate
# =====================================================================================
def run_logged(cmd, log, cwd, env):
    """Run cmd, showing its output in the cell and appending it to log (on Drive)."""
    with open(log, "ab") as f, subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT) as p:
        for chunk in iter(lambda: p.stdout.read1(65536), b""):
            f.write(chunk)
            sys.stdout.write(chunk.decode(errors="replace"))
            sys.stdout.flush()
    return p.returncode


def finished(run, epochs):
    h = run / "history.csv"
    return h.exists() and len(h.read_text().strip().splitlines()) - 1 >= epochs


def main(cfg):
    import torch
    import yaml

    assert cfg["arm"] in ARMS, f"arm must be one of {list(ARMS)}"
    assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > GPU"
    gpu = torch.cuda.get_device_properties(0)
    gb = gpu.total_memory / 2**30
    print(f"GPU {gpu.name} ({gb:.0f} GB), {os.cpu_count()} CPUs")
    if gb < (15 if cfg["arm"] == "baseline" else 21):
        print(f"WARNING: {cfg['arm']} at batch 16 / 768 px may not fit in {gb:.0f} GB (use an L4 or A100 runtime)")

    mount_drive(cfg)
    repo = get_code(cfg)
    install(repo)
    root = get_data(cfg)
    smoke = cfg["smoke_test"]
    epochs = 1 if smoke else cfg["epochs"]
    name = f"{cfg['arm']}_s{cfg['seed']}" + ("_smoke" if smoke else "")
    run = Path(cfg["runs_dir"]) / name
    workers = cfg["num_workers"] or os.cpu_count() or 2
    remap = {old: str(root / new) for old, new in OLD_ROOTS.items()}

    base = yaml.safe_load((repo / "configs/example_polyline.yaml").read_text())
    splits = root / "splits"
    train_json, val_json = splits / "eligible_pieces/train.json", splits / "eligible_pieces/val.json"
    eval_json = splits / "final_pieces/val.json"
    limit = (96, 48) if smoke else (None, None)
    if smoke:  # small original-frame val set for the evaluation step
        sub = root / "smoke"
        sub.mkdir(exist_ok=True)
        eval_json_s = sub / "final_val.json"
        eval_json_s.write_text(json.dumps(json.loads(eval_json.read_text())[:48]))
        eval_json = eval_json_s
    if cfg["frame_cache"]:
        n_used = len(json.loads(train_json.read_text())) // base["frame_stride"] + \
                 len(json.loads(val_json.read_text())) // base["frame_stride"]
        need = n_used * 3 * base["img_size"] ** 2 / 2**30 + 2
        free = shutil.disk_usage(root).free / 2**30
        if free < need:
            print(f"frame cache off: needs ~{need:.0f} GB, {free:.0f} GB free on the local disk")
            cfg = {**cfg, "frame_cache": False}
    if cfg["frame_cache"] or smoke:
        cache = root / f"cache{base['img_size']}"
        tag = "smoke" if smoke else "full"
        t = time.time()
        jsons = []
        for src, lim in ((train_json, limit[0]), (val_json, limit[1])):
            dst = cache / "splits" / tag / src.parent.name / src.name
            if cfg["frame_cache"]:
                n, total = cache_split(src, dst, root, cache, remap, base["img_size"], base["frame_stride"],
                                       lim, workers=max(4, workers))
                print(f"frame cache: {src.parent.name}/{src.name}: {n} of {total} frames at {base['img_size']} px")
            else:  # smoke test without the cache: a subset of the original JSON
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(json.dumps(json.loads(src.read_text())[:lim]))
            jsons.append(dst)
        train_json, val_json = jsons
        print(f"  {time.time() - t:.0f} s")

    run_cfg = dict(base)
    run_cfg.update(output_dir=str(run), train_json=str(train_json), val_json=str(val_json),
                   test_json=str(splits / "final_pieces/test.json"), path_remap=remap, num_workers=workers,
                   seed=cfg["seed"], epochs=epochs, compile_model=cfg["compile_model"])
    cfg_path = Path("/content/configs") / f"{name}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "PYTHONUNBUFFERED": "1"}

    if finished(run, epochs):
        print(f"{run} already trained ({epochs} epochs): evaluating only")
    else:
        if run.exists():
            aside = run.with_name(f"{run.name}.incomplete.{time.strftime('%m%d_%H%M')}")
            run.rename(aside)
            print(f"unfinished run moved aside -> {aside}")
        run.mkdir(parents=True)
        cmd = [sys.executable, "scripts/train.py", "--config", str(cfg_path), "--set", *ARMS[cfg["arm"]]]
        print(f"training {name} -> {run}\n  {' '.join(cmd)}", flush=True)
        t = time.time()
        rc = run_logged(cmd, run / "train.log", repo, env)
        if rc != 0 or not finished(run, epochs):
            raise RuntimeError(f"training failed (exit {rc}): see {run / 'train.log'}")
        print(f"trained in {(time.time() - t) / 3600:.2f} h")

    if cfg["evaluate"]:
        cmd = [sys.executable, "scripts/evaluate.py", "--config", str(run / "config.yaml"), "--split", "val",
               "--no-figures", "--out", str(run), "--set", *EVAL_SET,
               f"train_json={splits / 'final_pieces/train.json'}", f"val_json={eval_json}",
               f"test_json={splits / 'final_pieces/test.json'}", f"checkpoint={run / 'best_model.pt'}",
               f"num_workers={workers}"]
        print(f"evaluating {name} on val (final rule)", flush=True)
        rc = run_logged(cmd, run / "val_eval.log", repo, env)
        if rc != 0:
            raise RuntimeError(f"evaluation failed (exit {rc}): see {run / 'val_eval.log'}")
        summary = run / "val_eval/summary_metrics.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            keys = [k for k in ("dice", "tail_f1", "tip_f1", "poly_curve_f1@5", "post_curve_f1@5",
                                "poly_break_f1", "post_break_f1", "poly_curv_mae_per_kpx",
                                "post_curv_mae_per_kpx") if k in s]
            print("  " + "  ".join(f"{k}={s[k]:.4f}" for k in keys))
        print(f"results -> {run}")


if os.environ.get("COLAB_TRAIN_NO_RUN") != "1":
    main(CFG)
