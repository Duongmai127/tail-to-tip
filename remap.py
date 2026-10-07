"""
Replace the Colab data prefix in split JSONs with a local one (in place, keeps a .bak copy).

    python remap_split_paths.py splits/*.json
"""

import json
import shutil
import sys
from pathlib import Path

OLD = "/content/data/"
NEW = "/home/maix1/data/needle/"
KEYS = ("frame_path", "mask_path", "kp_source")

for src in map(Path, sys.argv[1:]):
    with open(src) as f:
        anns = json.load(f)

    changed = 0
    for ann in anns:
        for key in KEYS:
            if isinstance(ann.get(key), str) and ann[key].startswith(OLD):
                ann[key] = NEW + ann[key][len(OLD):]
                changed += 1

    shutil.copy2(src, src.with_suffix(src.suffix + ".bak"))
    with open(src, "w") as f:
        json.dump(anns, f, indent=4)

    missing = sum(not Path(a[k]).exists() for a in anns for k in ("frame_path", "mask_path") if a.get(k))
    print(f"{src}: {len(anns)} annotations, {changed} paths rewritten, {missing} files missing")