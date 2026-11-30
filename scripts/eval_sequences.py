"""
Sequence-level evaluation only (per_frame.csv, per_sequence.csv, summary.json, sweeps) in
<output_dir>/<split>_sequences. Same pipeline and numbers as scripts/evaluate.py, which writes
these files too; this only skips <split>_eval and the figures.

    python scripts/eval_sequences.py --config configs/local/final.yaml --split val

Temporal measures (consecutive frame numbers only):
  identity episodes   runs of consecutive frames with an identity error
  jitter_px           |(pred_t - pred_t-1) - (gt_t - gt_t-1)| for a keypoint visible and
                      predicted in both frames
  presence toggles    changes of the decided visibility per 100 frame pairs, next to the GT
"""

from __future__ import annotations

from pathlib import Path

from curved_needle_tracking.config import Config, config_parser
from evaluate import checkpoint_path, run_evaluation


def main():
    parser = config_parser(__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--out", default=None, help="results directory (default <output_dir>/<split>_sequences)")
    args = parser.parse_args()
    cfg = Config.load(args.config, args.overrides)
    out = Path(args.out) if args.out else Path(cfg.output_dir) / f"{args.split}_sequences"
    run_evaluation(cfg, args.split, checkpoint_path(cfg, args.checkpoint), None, out, figures=False)


if __name__ == "__main__":
    main()
