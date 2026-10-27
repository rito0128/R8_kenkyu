"""
【試験】比較用の一覧画像を作る。モーションごとに1枚、行 = カメラ。
    --set a  : 列 = 現行 / A-1 / A-1+B-2 / A-1+B-2+B-1 → contact_sheets/
    --set b  : 列 = 現行 / B-2 / B-2+B-1 / A-1+B-2+B-1（参考）→ contact_sheets_b/

使い方:
    python contact_sheet.py --root generate_dataset/blender_file/realism_trial/samples [--set a] [--tile 400]
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import cv2
import numpy as np

COLUMN_SETS = {
    "a": ("contact_sheets", [("baseline", "current (judo_v1)"), ("hdri", "A-1 HDRI light"),
                             ("harmonized", "A-1 + B-2 color match"), ("degraded", "A-1 + B-2 + B-1 camera degrade")]),
    "b": ("contact_sheets_b", [("baseline", "current (judo_v1)"), ("baseline_harmonized", "B-2 color match"),
                               ("baseline_degraded", "B-2 + B-1 camera degrade"),
                               ("degraded", "(ref) A-1 + B-2 + B-1")]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--set", default="a", choices=sorted(COLUMN_SETS))
    args = ap.parse_args()
    sheet_dir, columns = COLUMN_SETS[args.set]
    t = args.tile
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.root, "hdri", "*.jpg"))):
        name = os.path.splitext(os.path.basename(path))[0]
        motion = re.sub(r"_Camera\d+_\d+$", "", name)
        groups[motion].append(name)
    out_dir = os.path.join(args.root, sheet_dir)
    os.makedirs(out_dir, exist_ok=True)
    head = 36
    for motion, names in groups.items():
        names.sort(key=lambda n: int(re.search(r"_Camera(\d+)_", n).group(1)))
        sheet = np.full((head + t * len(names), t * len(columns), 3), 255, np.uint8)
        for j, (_, label) in enumerate(columns):
            cv2.putText(sheet, label, (j * t + 8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        for i, name in enumerate(names):
            for j, (folder, _) in enumerate(columns):
                img = cv2.imread(os.path.join(args.root, folder, name + ".jpg"))
                if img is None:
                    continue
                sheet[head + i * t:head + (i + 1) * t, j * t:(j + 1) * t] = cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA)
        path = os.path.join(out_dir, f"{motion}.jpg")
        cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"🗂 {path}")


if __name__ == "__main__":
    main()
