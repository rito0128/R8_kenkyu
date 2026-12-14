"""
加工前のデータセット（例: judo_v1）とアバターのマスクから、画像加工済みのデータセットを作る。
加工の本体は realism_postprocess.py（B-2 色合わせ → B-1 劣化の再現）。画素の位置を変えないので、アノテーションはそのまま使う。

処理:
    - 各モーションフォルダの画像（2D CSV の filename 列）ごとに、マスクを使って B-2 → B-1 をかけ、同じ名前で保存する
    - 2D/3D CSV と完了マーカー _done.json はそのままコピーする
    - 乱数は「--seed + 画像名」から作る（並列処理の順番や途中再開に関係なく、同じ画像には同じ加工がかかる）
    - 画像ごとの B-1 の強さを <out>/postprocess_params.csv に、加工の設定を <out>/postprocess.json に書く
    - マスクが欠けている画像があればエラーで止める
    - 途中再開: 出力側に _post_done.json があるモーションは飛ばす（--force で作り直し）

このあと <out> に対して build_judo_dataset.py → convert_csv_to_json.py → convert_csv_to_npz.py
→ inspect_judo_dataset.py → run_judo_dataset.py readme を実行する（画像パスはルートからの相対パスなので、加工前と同じ手順でよい）。

使い方:
    python generate_dataset/my_scripts/postprocess_dataset.py --src D:/judo_dataset/judo_v1 \
        [--mask D:/judo_dataset/judo_v1_mask] [--out D:/judo_dataset/judo_v1_post] [--seed 0] \
        [--strength 0.6] [--wrap 0.35] [--no-degrade] [--workers 8] [--only <フォルダ名,...>] [--force] [--allow-partial]
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realism_postprocess import B1_PARAM_NAMES, degrade, harmonize, sample_params  # noqa: E402

IMAGE_EXT = ".jpg"
MASK_EXT = ".png"
DONE_MARKER = "_done.json"            # レンダリングの完了マーカー（加工前からコピー）
POST_DONE_MARKER = "_post_done.json"  # このスクリプトの完了マーカー
FOLDER_PARAMS = "_postprocess_params.csv"
NO_DEGRADE_QUALITY = 95               # B-1 を使わないときの JPEG 品質（加工前と同じ）


def image_rng(seed, name):
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode("utf-8"))]))


def process_one(job):
    """1枚を加工して保存し、B-1 の強さを返す（並列処理の単位）"""
    src_path, mask_path, out_path, name, opts = job
    cv2.setNumThreads(1)
    img = cv2.imread(src_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise RuntimeError(f"読み込めません: {src_path if img is None else mask_path}")
    if mask.shape != img.shape[:2]:
        raise RuntimeError(f"マスクと画像の大きさが違います: {name} {mask.shape} {img.shape[:2]}")
    out = harmonize(img.astype(np.float32) / 255, mask.astype(np.float32) / 255, opts["strength"], opts["wrap"])
    if opts["degrade"]:
        rng = image_rng(opts["seed"], name)
        params = sample_params(rng)
        _, buf = degrade(out, params, rng)
    else:
        params = {}
        _, buf = cv2.imencode(IMAGE_EXT, (out * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, NO_DEGRADE_QUALITY])
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())  # JPEG の品質は B-1 で決めた値のまま（再圧縮しない）
    os.replace(tmp, out_path)
    return name, params


def motion_folders(src, only, allow_partial):
    folders = []
    for d in sorted(glob.glob(os.path.join(src, "*", ""))):
        stem = os.path.basename(os.path.normpath(d))
        if not os.path.exists(os.path.join(d, f"{stem}_2d_annotation.csv")):
            continue  # inspection/ や logs/ など
        if only and stem not in only:
            continue
        if not allow_partial and not os.path.exists(os.path.join(d, DONE_MARKER)):
            sys.exit(f"❌ レンダリングが完了していません（{DONE_MARKER} が無い）: {stem}。試験なら --allow-partial")
        folders.append(stem)
    return folders


def read_filenames(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [row["filename"] for row in csv.DictReader(f)]


def process_folder(stem, args, opts, pool):
    src_dir = os.path.join(args.src, stem)
    mask_dir = os.path.join(args.mask, stem)
    out_dir = os.path.join(args.out, stem)
    names = read_filenames(os.path.join(src_dir, f"{stem}_2d_annotation.csv"))
    missing = [n for n in names if not os.path.exists(os.path.join(mask_dir, n + MASK_EXT))]
    if missing:
        sys.exit(f"❌ マスクがありません: {stem} の {len(missing)} 枚（例: {missing[0]}{MASK_EXT}）。先に run_judo_dataset.py mask を実行")
    os.makedirs(out_dir, exist_ok=True)
    post_done = os.path.join(out_dir, POST_DONE_MARKER)
    if os.path.exists(post_done):
        os.remove(post_done)

    t0 = time.time()
    jobs = [(os.path.join(src_dir, n + IMAGE_EXT), os.path.join(mask_dir, n + MASK_EXT),
             os.path.join(out_dir, n + IMAGE_EXT), n, opts) for n in names]
    results = dict(pool.map(process_one, jobs, chunksize=8))
    with open(os.path.join(out_dir, FOLDER_PARAMS), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path"] + (B1_PARAM_NAMES if opts["degrade"] else []))
        for n in names:
            p = results[n]
            w.writerow([f"{stem}/{n}{IMAGE_EXT}"] + [p[k] for k in B1_PARAM_NAMES if k in p])
    for suffix in ("_2d_annotation.csv", "_3d_annotation.csv"):
        shutil.copy2(os.path.join(src_dir, stem + suffix), os.path.join(out_dir, stem + suffix))
    if os.path.exists(os.path.join(src_dir, DONE_MARKER)):
        shutil.copy2(os.path.join(src_dir, DONE_MARKER), os.path.join(out_dir, DONE_MARKER))
    elapsed = time.time() - t0
    with open(post_done, "w", encoding="utf-8") as f:
        json.dump({"images": len(names), "seconds": round(elapsed, 1),
                   "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    print(f"  ✅ {stem}: {len(names)} 枚, {elapsed:.1f} 秒 ({elapsed / max(len(names), 1):.3f} 秒/枚)")


def write_summary(args, opts):
    """全モーションの画像ごとのパラメータを1つの CSV にまとめ、加工の設定を JSON に残す"""
    rows, header = [], None
    for path in sorted(glob.glob(os.path.join(args.out, "*", FOLDER_PARAMS))):
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            header = next(r)
            rows.extend(r)
    with open(os.path.join(args.out, "postprocess_params.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header or ["image_path"])
        w.writerows(rows)
    settings = {
        "source": os.path.abspath(args.src), "mask": os.path.abspath(args.mask),
        "processing": ["B-2 color harmonization"] + (["B-1 camera degradation"] if opts["degrade"] else []),
        "seed": opts["seed"], "harmonize_strength": opts["strength"], "light_wrap": opts["wrap"],
        "degrade": opts["degrade"], "images": len(rows),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "postprocess.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    print(f"📝 postprocess_params.csv: {len(rows)} 行, postprocess.json")


def main():
    parser = argparse.ArgumentParser(description="データセットの画像に B-2 色合わせ・B-1 劣化の再現をかける")
    parser.add_argument("--src", required=True, help="加工前のデータセットのルート（例: D:/judo_dataset/judo_v1）")
    parser.add_argument("--mask", help="マスクのルート（既定: <src>_mask）")
    parser.add_argument("--out", help="加工済みデータセットの出力ルート（既定: <src>_post）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strength", type=float, default=0.6, help="B-2 の色合わせの強さ（0〜1）")
    parser.add_argument("--wrap", type=float, default=0.35, help="B-2 のライトラップの強さ（0〜1）")
    parser.add_argument("--no-degrade", action="store_true", help="B-1 をかけない（B-2 だけ）")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--only", help="処理するモーションフォルダ名をカンマ区切りで指定")
    parser.add_argument("--force", action="store_true", help="完了済みのモーションも作り直す")
    parser.add_argument("--allow-partial", action="store_true", help="レンダリング未完了（試験）のフォルダも処理する")
    args = parser.parse_args()
    args.src = os.path.abspath(args.src)
    args.mask = os.path.abspath(args.mask or args.src.rstrip("\\/") + "_mask")
    args.out = os.path.abspath(args.out or args.src.rstrip("\\/") + "_post")
    if args.out == args.src:
        sys.exit("❌ 出力先が加工前のデータセットと同じです")
    opts = {"seed": args.seed, "strength": args.strength, "wrap": args.wrap, "degrade": not args.no_degrade}
    only = set(args.only.split(",")) if args.only else None

    folders = motion_folders(args.src, only, args.allow_partial)
    todo = [s for s in folders if args.force or not os.path.exists(os.path.join(args.out, s, POST_DONE_MARKER))]
    print(f"🎨 {args.src} → {args.out}（マスク {args.mask}）: {len(folders)} フォルダ中 {len(todo)} を処理, "
          f"並列 {args.workers}, B-1 {'あり' if opts['degrade'] else 'なし'}, seed {args.seed}")
    os.makedirs(args.out, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stem in todo:
            process_folder(stem, args, opts, pool)
    write_summary(args, opts)
    print("✅ 完了")


if __name__ == "__main__":
    main()
