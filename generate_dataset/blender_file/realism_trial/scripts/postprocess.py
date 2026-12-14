"""
【試験】レンダリング後の画像加工（画素の位置を変えない加工だけ。キーポイントの正解座標はそのまま使える）。

    B-2 色合わせ  : アバターの色味・明るさを背景に寄せる（Lab 空間で平均・標準偏差を部分的に合わせる、Reinhard 法）
                    ＋ 輪郭に背景の光を少しにじませる（ライトラップ。切り抜いて貼った感じを減らす）
                    アバターの範囲は render_hdri_trial.py --mask の不透明度マスクを使う
    B-1 劣化の再現: 露出・ホワイトバランスのずれ、ピンぼけ・手ぶれ、色収差、周辺減光、センサーノイズ、JPEG 圧縮。
                    画像ごとに乱数で強さを決め、値を params.json に残す

入力:  <root>/<src>/*.jpg（既定 hdri）, <root>/mask/*.png
出力:  <root>/<prefix>harmonized/*.jpg（B-2）, <root>/<prefix>degraded/*.jpg（B-2 → B-1）, params.json
       --src baseline のときの prefix は "baseline_"（現行の judo_v1 画像に B-2・B-1 だけをかける）。
       マスクはポーズ・カメラ・フレームだけで決まり照明に依存しないため、hdri 用のものをそのまま使う。
       同じ --seed なら画像ごとの B-1 の強さは src によらず同じ（比較しやすい）

使い方:
    python postprocess.py --root generate_dataset/blender_file/realism_trial/samples [--seed 0] [--strength 0.6]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

# 加工の本体はデータセット用と共通（generate_dataset/my_scripts/realism_postprocess.py）
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "my_scripts")))
from realism_postprocess import degrade, harmonize, sample_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=0.6, help="B-2 の色合わせの強さ（0〜1）")
    ap.add_argument("--wrap", type=float, default=0.35, help="B-2 のライトラップの強さ（0〜1）")
    ap.add_argument("--src", default="hdri", help="入力画像のフォルダ（hdri / baseline）")
    args = ap.parse_args()
    prefix = "" if args.src == "hdri" else f"{args.src}_"
    harm_dir = os.path.join(args.root, prefix + "harmonized")
    deg_dir = os.path.join(args.root, prefix + "degraded")
    rng = np.random.default_rng(args.seed)
    for d in (harm_dir, deg_dir):
        os.makedirs(d, exist_ok=True)
    params = {}
    for path in sorted(glob.glob(os.path.join(args.root, args.src, "*.jpg"))):
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path).astype(np.float32) / 255
        mask = cv2.imread(os.path.join(args.root, "mask", name + ".png"), cv2.IMREAD_UNCHANGED)
        alpha = mask[..., 3].astype(np.float32) / 255
        harm = harmonize(img, alpha, args.strength, args.wrap)
        cv2.imwrite(os.path.join(harm_dir, name + ".jpg"), (harm * 255 + 0.5).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        p = sample_params(rng)
        _, buf = degrade(harm, p, rng)
        with open(os.path.join(deg_dir, name + ".jpg"), "wb") as f:
            f.write(buf.tobytes())  # 指定の JPEG 品質のまま保存（再圧縮しない）
        params[name] = p
        print(f"✅ {name}")
    with open(os.path.join(deg_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


if __name__ == "__main__":
    main()
