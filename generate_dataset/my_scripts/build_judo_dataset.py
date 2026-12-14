"""
柔道データセット(judo_v1)のモーションごとのCSVを、judo_split.csv の割り当てに従って train/val/test に結合する。

入力:
    <root>/<avatar>_<motion>/<avatar>_<motion>_{2d,3d}_annotation.csv   （generate_anotation_ver5.py の出力）
    motion_apply/judo_split.csv   列: motion, frames(参考), split ∈ {train, val, test, exclude}
出力:
    <root>/{train,val,test}_{2d,3d}_annotation.csv
    元の列 + split, image_path（<root> からの相対パス, 例: base_model_Crawling/base_model_Crawling_Camera1_0001.jpg）

実行:
    python generate_dataset/my_scripts/build_judo_dataset.py --root D:/judo_dataset/judo_v1
"""
import argparse
import glob
import os
import sys

import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SPLIT_CSV = os.path.join(REPO_DIR, "motion_apply", "judo_split.csv")

SPLITS = ["train", "val", "test"]
VALID_SPLITS = set(SPLITS) | {"exclude"}
DONE_MARKER = "_done.json"
IMAGE_EXT = ".jpg"

sys.stdout.reconfigure(errors="replace")


def read_split(path):
    df = pd.read_csv(path, dtype=str).fillna("")
    df["split"] = df["split"].str.strip().str.lower()
    blank = df.loc[df["split"] == "", "motion"].tolist()
    invalid = df.loc[(df["split"] != "") & ~df["split"].isin(VALID_SPLITS), ["motion", "split"]].values.tolist()
    if blank or invalid:
        msg = [f"❌ {path} の split 列に不備があります（train / val / test / exclude のいずれかを記入）"]
        if blank:
            msg.append(f"   未記入: {blank}")
        if invalid:
            msg.append(f"   不正な値: {invalid}")
        sys.exit("\n".join(msg))
    return dict(zip(df["motion"], df["split"]))


def load_motion_folder(folder):
    """1モーション分の 2D/3D CSV を読み、行の対応を確認して返す"""
    stem = os.path.basename(folder)
    df2 = pd.read_csv(os.path.join(folder, f"{stem}_2d_annotation.csv"))
    df3 = pd.read_csv(os.path.join(folder, f"{stem}_3d_annotation.csv"))
    if len(df2) != len(df3) or not (df2["filename"].values == df3["filename"].values).all():
        sys.exit(f"❌ {stem}: 2D と 3D の行が対応していません（2D {len(df2)} 行, 3D {len(df3)} 行）")
    motions = df2["motion"].unique().tolist()
    if len(motions) != 1:
        sys.exit(f"❌ {stem}: motion 列が1種類ではありません: {motions}")
    image_path = stem + "/" + df2["filename"] + IMAGE_EXT
    return motions[0], df2.assign(image_path=image_path), df3.assign(image_path=image_path)


def main():
    parser = argparse.ArgumentParser(description="judo_split.csv に従ってモーションごとのCSVを分割単位に結合する")
    parser.add_argument("--root", required=True, help="データセットのルート（例: D:/judo_dataset/judo_v1）")
    parser.add_argument("--split", default=DEFAULT_SPLIT_CSV, help="分割指定CSV")
    parser.add_argument("--allow-partial", action="store_true",
                        help="完了マーカーの無い（部分実行の）フォルダも含める（試験用）")
    args = parser.parse_args()

    split_of = read_split(args.split)
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "*", "*_2d_annotation.csv")))
    if not folders:
        sys.exit(f"❌ {args.root} にモーションのフォルダがありません")

    incomplete = [os.path.basename(f) for f in folders if not os.path.exists(os.path.join(f, DONE_MARKER))]
    if incomplete and not args.allow_partial:
        sys.exit(f"❌ 生成が完了していないフォルダがあります（render を再実行してください）: {incomplete}")

    parts = {s: ([], []) for s in SPLITS}
    unassigned, excluded, summary = [], [], []
    for folder in folders:
        motion, df2, df3 = load_motion_folder(folder)
        split = split_of.get(motion)
        if split is None:
            unassigned.append(f"{os.path.basename(folder)} (motion='{motion}')")
            continue
        if split == "exclude":
            excluded.append(os.path.basename(folder))
            continue
        parts[split][0].append(df2.assign(split=split))
        parts[split][1].append(df3.assign(split=split))
        summary.append((os.path.basename(folder), split, len(df2)))
    if unassigned:
        sys.exit(f"❌ judo_split.csv に無いモーションのフォルダがあります: {unassigned}")

    for split in SPLITS:
        for dim, frames in zip(("2d", "3d"), parts[split]):
            out_path = os.path.join(args.root, f"{split}_{dim}_annotation.csv")
            if frames:
                merged = pd.concat(frames, ignore_index=True)
                if merged["filename"].duplicated().any():
                    sys.exit(f"❌ {split}: filename が重複しています")
                merged.to_csv(out_path, index=False, encoding="utf-8")
            elif os.path.exists(out_path):
                os.remove(out_path)  # 前回の結果が残らないようにする

    print(f"{'フォルダ':<45} {'分割':<6} 行数")
    for name, split, n in summary:
        print(f"{name:<45} {split:<6} {n}")
    if excluded:
        print(f"\n除外（exclude）: {excluded}")
    print()
    for split in SPLITS:
        n = sum(len(df) for df in parts[split][0])
        motions = sum(1 for _, s, _ in summary if s == split)
        print(f"✅ {split:<5}: {motions:>3} モーション, {n:>7,} 行" + ("" if n else "（データなし・ファイル未作成）"))


if __name__ == "__main__":
    main()
