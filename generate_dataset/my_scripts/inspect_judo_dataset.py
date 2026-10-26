"""
柔道データセット(judo_v1)の検査。件数・命名・分割・画面外率・visibility分布を調べ、確認用の描画画像を抜き出す。

実行:
    python generate_dataset/my_scripts/inspect_judo_dataset.py --root D:/judo_dataset/judo_v1

出力（<root>/inspection/）:
    summary.md                  検査結果のまとめ（完了条件のチェック結果つき）
    folder_summary.csv          モーションフォルダごとの件数・画面外率・bbox端接触率
    visibility_by_motion.csv    モーションごとの visibility 0/1/2 の割合（既存テストデータとの比較行つき）
    out_of_frame_by_camera.csv  カメラごとのキーポイント画面外率
    samples/*.jpg               キーポイント・骨格・bbox を描画した抜き取り画像
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_REFERENCE = os.path.join(REPO_DIR, "zikkenn2", "motion_00x_test_2d_annotation.csv")

N_JOINTS = 19
N_CAMERAS = 12
RESOLUTION = 1000
SPLITS = ["train", "val", "test"]
DONE_MARKER = "_done.json"
IMAGE_EXT = ".jpg"

# 描画用の骨格（19点定義）
SKELETON = [(0, 18), (18, 17), (17, 16), (16, 15), (15, 14), (14, 13),
            (18, 1), (1, 3), (3, 5), (18, 2), (2, 4), (4, 6),
            (13, 7), (7, 9), (9, 11), (13, 8), (8, 10), (10, 12)]
# visibility ごとの色 (BGR)。ver4 の描画と同じ配色
VIS_COLORS = {2: (255, 0, 0), 1: (0, 255, 0), 0: (0, 165, 255)}

sys.stdout.reconfigure(errors="replace")


def joint_arrays(df):
    xs = df[[f"J{j}_x" for j in range(N_JOINTS)]].to_numpy(float)
    ys = df[[f"J{j}_y" for j in range(N_JOINTS)]].to_numpy(float)
    vis = df[[f"J{j}_visibility" for j in range(N_JOINTS)]].to_numpy(int)
    return xs, ys, vis


def out_of_frame(xs, ys):
    return (xs < 0) | (xs > RESOLUTION) | (ys < 0) | (ys > RESOLUTION)


def bbox_on_edge(df, margin=1.0):
    """bbox が画像の端に接している（体が切れている可能性がある）、または bbox が無い"""
    b = df[["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]].to_numpy(float)
    empty = np.isnan(b).any(axis=1)
    edge = (b[:, 0] <= margin) | (b[:, 1] <= margin) | (b[:, 2] >= RESOLUTION - margin) | (b[:, 3] >= RESOLUTION - margin)
    return empty | edge


def vis_ratio(vis):
    total = vis.size
    return {f"vis{v}": (vis == v).sum() / total for v in (0, 1, 2)}


def draw_sample(image_path, row, out_path):
    img = cv2.imread(image_path)
    if img is None:
        return False
    pts = [(row[f"J{j}_x"], row[f"J{j}_y"], int(row[f"J{j}_visibility"])) for j in range(N_JOINTS)]
    for a, b in SKELETON:
        cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), (200, 200, 200), 1, cv2.LINE_AA)
    for j, (x, y, v) in enumerate(pts):
        cv2.circle(img, (int(x), int(y)), 4, VIS_COLORS[v], -1)
        cv2.putText(img, str(j), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, VIS_COLORS[v], 1, cv2.LINE_AA)
    if not pd.isna(row["bbox_xmin"]):
        cv2.rectangle(img, (int(row["bbox_xmin"]), int(row["bbox_ymin"])),
                      (int(row["bbox_xmax"]), int(row["bbox_ymax"])), (0, 0, 255), 2)
    cv2.putText(img, f"{row['filename']}  vis: blue=2 green=1 orange=0", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    return True


def main():
    parser = argparse.ArgumentParser(description="柔道データセットの検査")
    parser.add_argument("--root", required=True, help="データセットのルート")
    parser.add_argument("--samples", type=int, default=3, help="モーションごとの抜き取り画像の枚数")
    parser.add_argument("--reference", default=DEFAULT_REFERENCE, help="visibility分布を比較する既存の2D CSV")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = os.path.join(args.root, "inspection")
    sample_dir = os.path.join(out_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "*", "*_2d_annotation.csv")))
    if not folders:
        sys.exit(f"❌ {args.root} にモーションのフォルダがありません")

    folder_rows, vis_rows, cam_frames, all_filenames = [], [], [], []
    n_samples = 0
    for folder in folders:
        stem = os.path.basename(folder)
        df = pd.read_csv(os.path.join(folder, f"{stem}_2d_annotation.csv"))
        df3_rows = sum(1 for _ in open(os.path.join(folder, f"{stem}_3d_annotation.csv"), encoding="utf-8")) - 1
        done = None
        if os.path.exists(os.path.join(folder, DONE_MARKER)):
            with open(os.path.join(folder, DONE_MARKER), encoding="utf-8") as f:
                done = json.load(f)
        n_frames_expected = done["frame_end"] - done["frame_start"] + 1 if done else None
        images = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(folder, f"*{IMAGE_EXT}"))}
        missing_images = set(df["filename"]) - images

        xs, ys, vis = joint_arrays(df)
        oof = out_of_frame(xs, ys)
        edge = bbox_on_edge(df)
        all_filenames.extend(df["filename"].tolist())
        folder_rows.append({
            "folder": stem, "avatar": df["avatar"].iloc[0], "motion": df["motion"].iloc[0],
            "done": done is not None,
            "rows_2d": len(df), "rows_3d": df3_rows,
            "cameras": df["camera"].nunique(), "frames": df["frame"].nunique(),
            "expected_rows": n_frames_expected * N_CAMERAS if n_frames_expected else None,
            "images": len(images), "missing_images": len(missing_images),
            "out_of_frame_ratio": oof.mean(), "bbox_edge_ratio": edge.mean(),
            **vis_ratio(vis),
        })
        vis_rows.append({"motion": df["motion"].iloc[0], "folder": stem, **vis_ratio(vis)})
        for cam, g in df.groupby("camera"):
            gx, gy, _ = joint_arrays(g)
            cam_frames.append({"folder": stem, "camera": cam, "out_of_frame_ratio": out_of_frame(gx, gy).mean(),
                               "bbox_edge_ratio": bbox_on_edge(g).mean()})

        # 抜き取り画像（画像のあるフレームからランダムに）
        candidates = df[~df["filename"].isin(missing_images)]
        for idx in rng.choice(len(candidates), size=min(args.samples, len(candidates)), replace=False):
            row = candidates.iloc[idx]
            if draw_sample(os.path.join(folder, row["filename"] + IMAGE_EXT), row,
                           os.path.join(sample_dir, row["filename"] + IMAGE_EXT)):
                n_samples += 1

    folders_df = pd.DataFrame(folder_rows)
    folders_df.to_csv(os.path.join(out_dir, "folder_summary.csv"), index=False, encoding="utf-8")
    pd.DataFrame(cam_frames).groupby("camera", sort=False)[["out_of_frame_ratio", "bbox_edge_ratio"]].mean() \
        .to_csv(os.path.join(out_dir, "out_of_frame_by_camera.csv"), encoding="utf-8")

    # visibility 分布（全体 + 既存テストデータとの比較）
    total_vis = vis_ratio(np.concatenate([joint_arrays(pd.read_csv(os.path.join(f, f"{os.path.basename(f)}_2d_annotation.csv")))[2]
                                          for f in folders]))
    vis_df = pd.DataFrame(vis_rows + [{"motion": "【柔道データ全体】", "folder": "", **total_vis}])
    if os.path.exists(args.reference):
        ref_vis = vis_ratio(joint_arrays(pd.read_csv(args.reference))[2])
        vis_df = pd.concat([vis_df, pd.DataFrame([{"motion": "【既存テストデータ】",
                                                   "folder": os.path.relpath(args.reference, REPO_DIR), **ref_vis}])])
    else:
        ref_vis = None
    vis_df.to_csv(os.path.join(out_dir, "visibility_by_motion.csv"), index=False, encoding="utf-8")

    # ---- 完了条件のチェック ----
    checks = []
    bad_count = folders_df[(folders_df["expected_rows"].isna()) | (folders_df["rows_2d"] != folders_df["expected_rows"])
                           | (folders_df["rows_3d"] != folders_df["rows_2d"]) | (folders_df["cameras"] != N_CAMERAS)]
    checks.append(("各モーションの CSV 行数 = フレーム数 × 12（2D/3D一致・完了マーカーあり）", bad_count.empty,
                   ", ".join(bad_count["folder"]) or "-"))
    bad_img = folders_df[(folders_df["missing_images"] > 0) | (folders_df["images"] != folders_df["rows_2d"])]
    checks.append(("画像数 = CSV 行数（画像の欠けなし）", bad_img.empty, ", ".join(bad_img["folder"]) or "-"))
    dup = pd.Series(all_filenames)[pd.Series(all_filenames).duplicated()].unique()
    checks.append(("画像名の重複が0件", len(dup) == 0, f"{len(dup)} 件"))

    split_counts, motion_splits = {}, {}
    for split in SPLITS:
        p = os.path.join(args.root, f"{split}_2d_annotation.csv")
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p, usecols=["motion", "image_path"])
        split_counts[split] = {"csv": len(s)}
        for m in s["motion"].unique():
            motion_splits.setdefault(m, set()).add(split)
        coco = os.path.join(args.root, f"{split}_coco.json")
        if os.path.exists(coco):
            with open(coco, encoding="utf-8") as f:
                c = json.load(f)
            split_counts[split]["coco_images"] = len(c["images"])
            split_counts[split]["coco_annotations"] = len(c["annotations"])
        npz = os.path.join(args.root, f"{split}.npz")
        if os.path.exists(npz):
            split_counts[split]["npz"] = len(np.load(npz)["S"])
    if split_counts:
        cross = [m for m, s in motion_splits.items() if len(s) > 1]
        checks.append(("複数の分割にまたがるモーションが0件", not cross, ", ".join(cross) or "-"))
        mismatch = [s for s, c in split_counts.items()
                    if c.get("coco_images") != c["csv"] or c.get("npz") != c["csv"]]
        checks.append(("COCO JSON・npz の件数 = 分割ごとの CSV 行数", not mismatch, ", ".join(mismatch) or "-"))
    else:
        checks.append(("分割（build_judo_dataset.py）", False, "結合CSVがまだありません"))

    # ---- summary.md ----
    lines = [f"# 検査結果: {args.root}", "", "## 完了条件", "", "| 項目 | 結果 | 該当 |", "|---|---|---|"]
    lines += [f"| {name} | {'✅' if ok else '❌'} | {detail} |" for name, ok, detail in checks]
    lines += ["", f"- 抜き取り確認画像: `inspection/samples/`（{n_samples} 枚）→ キーポイントが体の正しい位置にあるか目視で確認",
              "", "## 件数", "",
              f"- モーションフォルダ: {len(folders_df)}（完了 {int(folders_df['done'].sum())}）",
              f"- 画像・アノテーション: {int(folders_df['rows_2d'].sum()):,}"]
    if split_counts:
        lines += ["", "| 分割 | CSV | COCO images | npz |", "|---|---|---|---|"]
        lines += [f"| {s} | {c['csv']:,} | {c.get('coco_images', '-')} | {c.get('npz', '-')} |" for s, c in split_counts.items()]
    lines += ["", "## visibility の割合", "", "| データ | 0（見えない・画面外） | 1（一部遮蔽） | 2（見える） |", "|---|---|---|---|",
              f"| 柔道データ全体 | {total_vis['vis0']:.1%} | {total_vis['vis1']:.1%} | {total_vis['vis2']:.1%} |"]
    if ref_vis:
        lines.append(f"| 既存テストデータ（motion_00x_test） | {ref_vis['vis0']:.1%} | {ref_vis['vis1']:.1%} | {ref_vis['vis2']:.1%} |")
    lines += ["", "モーション別は `visibility_by_motion.csv`。", "",
              "## 画面外・見切れ", "",
              f"- キーポイント画面外率（全体）: {folders_df['out_of_frame_ratio'].mean():.2%}",
              f"- bbox が画像端に接する（体が切れている可能性）フレーム率（全体）: {folders_df['bbox_edge_ratio'].mean():.2%}",
              "", "| フォルダ | 画面外率 | bbox端接触率 |", "|---|---|---|"]
    lines += [f"| {r.folder} | {r.out_of_frame_ratio:.2%} | {r.bbox_edge_ratio:.2%} |"
              for r in folders_df.sort_values("bbox_edge_ratio", ascending=False).itertuples()]
    lines += ["", "カメラ別は `out_of_frame_by_camera.csv`。", ""]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    for name, ok, detail in checks:
        print(f"{'✅' if ok else '❌'} {name}" + ("" if ok else f"  → {detail}"))
    print(f"\n📝 {os.path.join(out_dir, 'summary.md')}（抜き取り画像 {n_samples} 枚）")


if __name__ == "__main__":
    main()
