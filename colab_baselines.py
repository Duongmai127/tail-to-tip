# =====================================================================================
# External baselines on Colab (L4 / A100), one run per execution, scored like the study's arms.
#
#   approach="nnunet"  baseline 1: nnU-Net 2D (classes needle / tail disk / tip disk) + the repo's
#                      mask + heatmap post-processing         -> compare as nnunet:post
#   approach="hrnet"   baseline 2: HRNet-W32, the 16 ordered shaft points as 16 pose-style
#                      heatmaps                                -> compare as hrnet:poly
#
# Paste into one Colab cell and run. Same Drive files as colab_train.py (needle_data.tar,
# needle_masks.tar, needle_splits_pieces.tar, needle_code.tar); same frames (768 px, frame cache),
# same train / val split and the same val evaluation (scripts/evaluate.py: heatmap peak > 0.3,
# 5-frame majority, metrics in px of the 768-px input). Results: CFG["runs_dir"]/<approach>_s<seed>/
# (val_eval/, val_sequences/, logs), next to the arms, so on the server:
#     uv run python scripts/compare_polyline_val.py --root outputs/polyline \
#         --runs baseline:post E2:poly nnunet:post hrnet:poly --ref baseline:post
# Details: scripts/baseline_nnunet.py, scripts/baseline_hrnet.py.
#
# nnU-Net: raw + preprocessed data on the local disk (~30 GB), checkpoints on Drive
# (CFG["nnunet_results"]); rerunning the cell after a disconnect continues training (--c).
# HRNet: 40 epochs like the arms; cannot resume (an unfinished run is moved aside).
# =====================================================================================

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

CFG = dict(
    approach="nnunet",  # "nnunet" | "hrnet"
    seed=29,  # hrnet: training seed; nnunet: only names the run (nnU-Net is not seeded)
    hrnet_epochs=40,
    nnunet_trainer="nnUNetTrainer_100epochs",  # 100 x 250 iterations
    nnunet_compile=True,  # nnU-Net's torch.compile; set False if it errors
    # ---- paths ------------------------------------------------------------------------
    drive_tars="/content/drive/MyDrive/surturing_perception/needle-dataset",
    code_tar="needle_code.tar",
    repo_dir="/content/repo",
    work_dir="/content/needle",
    runs_dir="/content/drive/MyDrive/needle_runs/polyline",
    nnunet_dir="/content/nnunet",  # nnUNet_raw / nnUNet_preprocessed (local disk)
    nnunet_results="/content/drive/MyDrive/needle_runs/nnUNet_results",
    num_workers=None,  # None = one per CPU
    smoke_test=False,  # True: 96 train / 48 val frames, 1 epoch (nnU-Net: nnUNetTrainer_1epoch)
)
EVAL_JSON = "splits/final_pieces/val.json"  # val of the study, every frame, original frames


def bootstrap(cfg):
    """Drive + the code tar -> the repo; returns colab_train.py's helpers (install, data, frame cache)."""
    if not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    tar, repo = Path(cfg["drive_tars"]) / cfg["code_tar"], Path(cfg["repo_dir"])
    if not tar.exists():
        raise FileNotFoundError(f"{tar}: upload the code tar (see the top of colab_train.py)")
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    with tarfile.open(tar) as tf:
        tf.extractall(repo)
    commit = (repo / "COMMIT").read_text().strip() if (repo / "COMMIT").exists() else "?"
    print(f"code: {tar.name} (commit {commit})")
    os.environ["COLAB_TRAIN_NO_RUN"] = "1"
    spec = importlib.util.spec_from_file_location("colab_train", repo / "colab_train.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    return ct, repo


def main(cfg):
    import yaml

    approach, smoke = cfg["approach"], cfg["smoke_test"]
    assert approach in ("nnunet", "hrnet"), approach
    ct, repo = bootstrap(cfg)
    ct.install(repo)
    if approach == "nnunet" and subprocess.run([sys.executable, "-c", "import nnunetv2"]).returncode != 0:
        ct.sh(sys.executable, "-m", "pip", "install", "-q", "nnunetv2")
    root = ct.get_data({**ct.CFG, **cfg})
    workers = cfg["num_workers"] or os.cpu_count() or 2
    remap = {old: str(root / new) for old, new in ct.OLD_ROOTS.items()}
    base = yaml.safe_load((repo / "configs/example_polyline.yaml").read_text())
    name = f"{approach}_s{cfg['seed']}" + ("_smoke" if smoke else "")
    run = Path(cfg["runs_dir"]) / name
    run.mkdir(parents=True, exist_ok=True)

    # training frames at 768 px (frame cache), labels scaled to match
    tag, lim = ("smoke", (96, 48)) if smoke else ("full", (None, None))
    jsons = []
    for js, n in (("splits/eligible_pieces/train.json", lim[0]), ("splits/eligible_pieces/val.json", lim[1])):
        dst = root / f"cache{base['img_size']}/splits/{tag}" / js.split("/", 1)[1]
        used, total = ct.cache_split(root / js, dst, root, root / f"cache{base['img_size']}", remap,
                                     base["img_size"], base["frame_stride"], n, workers=max(4, workers))
        print(f"frame cache: {js}: {used} of {total} frames")
        jsons.append(dst)
    eval_json = root / EVAL_JSON
    if smoke:
        eval_json = root / "smoke_final_val.json"
        eval_json.write_text(json.dumps(json.loads((root / EVAL_JSON).read_text())[:48]))

    run_cfg = dict(base)
    run_cfg.update(output_dir=str(run), train_json=str(jsons[0]), val_json=str(jsons[1]),
                   test_json=str(root / "splits/final_pieces/test.json"), path_remap=remap, num_workers=workers,
                   seed=cfg["seed"], epochs=1 if smoke else cfg["hrnet_epochs"])
    cfg_path = root / "configs" / f"{name}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "PYTHONUNBUFFERED": "1"}
    eval_set = [*ct.EVAL_SET, f"val_json={eval_json}", f"num_workers={workers}"]

    def step(cmd, log):
        print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
        rc = ct.run_logged([str(c) for c in cmd], run / log, repo, env)
        if rc != 0:
            raise RuntimeError(f"failed (exit {rc}): see {run / log}")

    if approach == "hrnet":
        script = "scripts/baseline_hrnet.py"
        if ct.finished(run, run_cfg["epochs"]):
            print(f"{run} already trained: evaluating only")
        else:
            for f in ("history.csv", "best_model.pt", "last_model.pt"):
                (run / f).unlink(missing_ok=True)
            step([sys.executable, script, "train", "--config", cfg_path], "train.log")
        step([sys.executable, script, "evaluate", "--config", run / "config.yaml", "--out", run, "--set", *eval_set],
             "val_eval.log")
    else:
        did = 599 if smoke else 501
        dname = f"Dataset{did}_NeedleShaft"
        trainer = "nnUNetTrainer_1epoch" if smoke else cfg["nnunet_trainer"]
        nn_raw, nn_pre = Path(cfg["nnunet_dir"]) / "raw", Path(cfg["nnunet_dir"]) / "preprocessed"
        nn_res = Path(cfg["nnunet_results"])
        env.update(nnUNet_raw=str(nn_raw), nnUNet_preprocessed=str(nn_pre), nnUNet_results=str(nn_res),
                   nnUNet_n_proc_DA=str(workers), nnUNet_compile="t" if cfg["nnunet_compile"] else "f")
        folder = nn_res / dname / f"{trainer}__nnUNetPlans__2d"
        if not (folder / "fold_0/checkpoint_final.pth").exists():
            if not (nn_raw / dname / "dataset.json").exists():
                step([sys.executable, "scripts/baseline_nnunet.py", "export", "--config", cfg_path, "--raw", nn_raw,
                      "--dataset-id", did, "--workers", max(4, workers)], "nnunet_export.log")
            if not (nn_pre / dname / "nnUNetPlans.json").exists():
                free = shutil.disk_usage(cfg["nnunet_dir"] if Path(cfg["nnunet_dir"]).exists() else "/content").free
                print(f"preprocessing (local disk free: {free / 2**30:.0f} GB; needs ~30 GB)")
                step(["nnUNetv2_plan_and_preprocess", "-d", did, "-c", "2d", "--verify_dataset_integrity",
                      "-np", min(8, workers)], "nnunet_preprocess.log")
            shutil.copy(nn_raw / dname / "splits_final.json", nn_pre / dname / "splits_final.json")
            resume = ["--c"] if (folder / "fold_0/checkpoint_latest.pth").exists() else []
            step(["nnUNetv2_train", did, "2d", 0, "-tr", trainer, *resume], "train.log")
        else:
            print(f"{folder} already trained: evaluating only")
        step([sys.executable, "scripts/baseline_nnunet.py", "evaluate", "--config", cfg_path, "--model-dir", folder,
              "--out", run, "--set", *eval_set], "val_eval.log")

    s = json.loads((run / "val_eval/summary_metrics.json").read_text())
    src = "post_" if approach == "nnunet" else "poly_"
    keys = (["dice", "tail_f1", "tip_f1"] if approach == "nnunet" else []) + \
           [f"{src}{k}" for k in ("curve_f1@5", "break_f1", "curv_mae_per_kpx", "turn_err_deg")]
    print("\n" + "  ".join(f"{k}={s[k]:.4f}" for k in keys if k in s))
    print(f"results -> {run}")


if os.environ.get("COLAB_BASELINES_NO_RUN") != "1":
    main(CFG)
