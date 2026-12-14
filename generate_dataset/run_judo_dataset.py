"""
柔道データセット(judo_v1)作成の一括ランチャー。手順は docs/procedure/generate_dataset_manual.md を参照。

サブコマンド:
    check                       モーション適用済み .blend にレンダリングに必要なオブジェクトが揃っているか確認
    readme --out <ROOT>         <ROOT>/README.md を生成（アバター・モーション・分割・仕様・件数）
    render --out <ROOT> [--only <blend名,...>] [--cameras Camera1,...] [--frames 1-10] [--force]
                                generate_anotation_ver5.py で画像とCSVを生成。完了済みのモーションはスキップ
    mask --src <ROOT> [--out <ROOT>_mask] [--only ...] [--cameras ...] [--frames ...] [--samples 8] [--force]
                                render_masks.py で画像加工（B-2 色合わせ）用のアバターのマスクを生成。
                                このあと my_scripts/postprocess_dataset.py で加工済みデータセット <ROOT>_post を作る

実行例:
    python generate_dataset/run_judo_dataset.py check
    python generate_dataset/run_judo_dataset.py readme --out D:/judo_dataset/judo_v1
    python generate_dataset/run_judo_dataset.py render --out D:/judo_dataset/judo_v1
    python generate_dataset/run_judo_dataset.py mask --src D:/judo_dataset/judo_v1
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

# --- 設定 ---
BLENDER_PATH = r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(REPO_DIR, "generate_dataset")
MOTION_APPLY_DIR = os.path.join(REPO_DIR, "motion_apply")

DEFAULT_AVATAR_DIR = MOTION_APPLY_DIR                                  # アバターの .blend
DEFAULT_BLEND_DIR = os.path.join(MOTION_APPLY_DIR, "output")           # モーション適用済み .blend
DEFAULT_MOTION_DIR = os.path.join(MOTION_APPLY_DIR, "motion_judodataset")
DEFAULT_SPLIT_CSV = os.path.join(MOTION_APPLY_DIR, "judo_split.csv")
DEFAULT_AVATARS_CSV = os.path.join(MOTION_APPLY_DIR, "avatars.csv")

RENDER_SCRIPT = os.path.join(GEN_DIR, "generate_anotation_ver5.py")
MASK_SCRIPT = os.path.join(GEN_DIR, "render_masks.py")
SCENE_INFO_SCRIPT = os.path.join(GEN_DIR, "judo_scene_info.py")

DONE_MARKER = "_done.json"
POSTPROCESS_JSON = "postprocess.json"  # my_scripts/postprocess_dataset.py が書く加工の設定
N_CAMERAS = 12
SPLITS = ["train", "val", "test"]
AVATAR_FIELDS = ["avatar", "sex", "body", "clothing", "added", "note"]
# --------------------

# リダイレクト時(cp932)に絵文字で落ちないようにする
sys.stdout.reconfigure(errors="replace")
sys.stderr.reconfigure(errors="replace")


# ---------------- 共通 ----------------
def stems(directory, ext):
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(directory, f"*{ext}")))


def resolve_blend(stem, avatars, motions):
    """<avatar>_<motion(空白→_)> の .blend 名から (avatar, motion) を求める。見つからなければ None"""
    for avatar in sorted(avatars, key=len, reverse=True):
        for motion in motions:
            if stem == f"{avatar}_{motion.replace(' ', '_')}":
                return avatar, motion
    return None


def list_jobs(args):
    """処理対象の (blend_path, stem, avatar, motion) を返す。名前を解決できないものがあれば止める"""
    avatars = stems(args.avatar_dir, ".blend")
    motions = stems(args.motion_dir, ".fbx")
    blend_paths = sorted(glob.glob(os.path.join(args.blend_dir, "*.blend")))
    if not blend_paths:
        sys.exit(f"❌ '{args.blend_dir}' に .blend がありません。先に apply_motion.py を実行してください。")
    jobs, unresolved = [], []
    for path in blend_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        resolved = resolve_blend(stem, avatars, motions)
        if resolved is None:
            unresolved.append(stem)
        else:
            jobs.append((path, stem) + resolved)
    if unresolved:
        sys.exit(f"❌ アバター名・モーション名に対応しない .blend があります: {unresolved}\n"
                 f"   アバター: {avatars}\n   モーションフォルダ: {args.motion_dir}")
    if getattr(args, "only", None):
        only = set(args.only.split(","))
        unknown = only - {j[1] for j in jobs}
        if unknown:
            sys.exit(f"❌ --only に指定した .blend がありません: {sorted(unknown)}")
        jobs = [j for j in jobs if j[1] in only]
    return jobs


def run_scene_info(blend_paths):
    """judo_scene_info.py を1回のBlender起動でまとめて実行し、結果のリストを返す"""
    with tempfile.TemporaryDirectory() as tmp:
        out_json = os.path.join(tmp, "scene_info.json")
        cmd = [BLENDER_PATH, "-b", "--factory-startup", "--python-exit-code", "1",
               "-P", SCENE_INFO_SCRIPT, "--", out_json] + list(blend_paths)
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 or not os.path.exists(out_json):
            print(result.stdout[-3000:], result.stderr[-3000:])
            sys.exit("❌ Blenderでのシーン情報の取得に失敗しました")
        with open(out_json, encoding="utf-8") as f:
            return json.load(f)


def read_split(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["motion"]: r for r in csv.DictReader(f)}


# ---------------- check ----------------
def cmd_check(args):
    jobs = list_jobs(args)
    print(f"🔍 {len(jobs)} ファイルを確認します（Blenderで順に開くため数分かかります）\n")
    infos = run_scene_info([j[0] for j in jobs])

    n_ng = 0
    header = f"{'ファイル':<45} {'アーマチュア':<12} {'カメラ':<14} {'背景':<6} {'アクション(フレーム)':<20} 判定"
    print(header)
    print("-" * len(header.encode("cp932", errors="replace")))
    for info in infos:
        problems = []
        if "error" in info:
            problems.append(f"読込エラー: {info['error']}")
            arm_txt = cam_txt = bg_txt = act_txt = "-"
        else:
            n_arm = len(info["armatures"])
            arm_txt = f"{n_arm}個" + (f" ({info['armatures'][0]})" if n_arm == 1 else "")
            if n_arm != 1:
                problems.append(f"アーマチュアが{n_arm}個")
            missing = info["missing_cameras"]
            cam_txt = "12/12" if not missing else f"{N_CAMERAS - len(missing)}/12"
            if missing:
                problems.append("カメラなし: " + ",".join(missing) if len(missing) < N_CAMERAS else "カメラなし")
            bg_txt = "あり" if info["has_background"] else "なし"
            if not info["has_background"]:
                problems.append("Backgroundなし")
            if info["action"]:
                act_txt = f"{info['frame_start']}-{info['frame_end']}"
            else:
                act_txt = "なし"
                problems.append("アクションなし")
            if info["missing_bones"]:
                problems.append(f"ボーンなし: {info['missing_bones']}")
            if info["missing_images"]:
                problems.append(f"テクスチャ画像が見つからない（Packするか絶対パスに）: {info['missing_images']}")
        ok = not problems
        n_ng += 0 if ok else 1
        print(f"{info['stem']:<45} {arm_txt:<12} {cam_txt:<14} {bg_txt:<6} {act_txt:<20} {'OK' if ok else 'NG'}")
        for p in problems:
            print(f"    └ {p}")

    print(f"\n{'✅ すべてOK' if n_ng == 0 else f'❌ NG {n_ng} / {len(infos)} ファイル'}")
    sys.exit(0 if n_ng == 0 else 1)


# ---------------- readme ----------------
KEYPOINTS = [
    (0, "head", "Head", "tail"), (1, "left_shoulder", "LeftShoulder", "tail"),
    (2, "right_shoulder", "RightShoulder", "tail"), (3, "left_elbow", "LeftArm", "tail"),
    (4, "right_elbow", "RightArm", "tail"), (5, "left_wrist", "LeftForeArm", "tail"),
    (6, "right_wrist", "RightForeArm", "tail"), (7, "left_hip", "LeftUpLeg", "head"),
    (8, "right_hip", "RightUpLeg", "head"), (9, "left_knee", "LeftUpLeg", "tail"),
    (10, "right_knee", "RightUpLeg", "tail"), (11, "left_ankle", "LeftLeg", "tail"),
    (12, "right_ankle", "RightLeg", "tail"), (13, "spine0", "Hips", "head"),
    (14, "spine1", "Hips", "tail"), (15, "spine2", "Spine", "tail"),
    (16, "spine3", "Spine1", "tail"), (17, "spine4", "Spine2", "tail"), (18, "spine5", "Neck", "tail"),
]


def load_avatar_notes(path, avatar_names):
    """avatars.csv（性別・体格・服装などの手入力欄）を読み、無いアバターの行を空欄で追加して保存する"""
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = {r["avatar"]: r for r in csv.DictReader(f)}
    added = [a for a in avatar_names if a not in rows]
    for a in added:
        rows[a] = {k: "" for k in AVATAR_FIELDS} | {"avatar": a, "added": time.strftime("%Y-%m-%d")}
    if added or not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=AVATAR_FIELDS)
            w.writeheader()
            w.writerows(rows.values())
    return rows, added


def git_revision():
    try:
        rev = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO_DIR, "status", "--porcelain", "--", "generate_dataset", "motion_apply"],
                               capture_output=True, text=True).stdout.strip()
        return rev + (" (未コミットの変更あり)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "不明"


def previous_history(readme_path):
    if not os.path.exists(readme_path):
        return []
    with open(readme_path, encoding="utf-8") as f:
        text = f.read()
    if "## 改訂履歴" not in text:
        return []
    return [line for line in text.split("## 改訂履歴", 1)[1].strip().splitlines() if line.startswith("- ")]


def count_rows(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def postprocess_section(root):
    """画像加工済みのデータセット（postprocess_dataset.py の出力）なら、加工の内容を README に載せる"""
    path = os.path.join(root, POSTPROCESS_JSON)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    lines = [
        "## 画像加工",
        "",
        f"加工前のデータセット `{s['source']}` の画像に、次の加工をかけたもの（`generate_dataset/my_scripts/postprocess_dataset.py`）。",
        "画素の位置を変えない加工だけなので、**アノテーション（CSV・COCO JSON・npz）は加工前と同一**。",
        "設計書: `docs/design/20261027_dataset_postprocess.md`",
        "",
        f"- B-2 色合わせ: アバターの色味・明るさを背景に寄せる（Lab 空間の Reinhard 法, 強さ {s['harmonize_strength']}）"
        f"＋輪郭のライトラップ（{s['light_wrap']}）。アバターの範囲はマスク `{s['mask']}` を使用",
    ]
    if s["degrade"]:
        lines += [
            "- B-1 劣化の再現: 露出 −0.4〜+0.3EV、ホワイトバランス（R, B ゲイン 0.92〜1.08）、ピンぼけ σ 0〜1px、"
            "手ぶれ（50% の画像に 0〜6px）、色収差 0〜0.15%、周辺減光 0〜0.35、センサーノイズ、JPEG 品質 40〜85",
            f"- 乱数: シード {s['seed']} + 画像名から画像ごとに決定（再実行で同じ画像になる）。値は `postprocess_params.csv`",
        ]
    else:
        lines.append("- B-1 劣化の再現: なし（JPEG 品質95）")
    return lines + [""]


def cmd_readme(args):
    avatar_paths = sorted(glob.glob(os.path.join(args.avatar_dir, "*.blend")))
    if not avatar_paths:
        sys.exit(f"❌ '{args.avatar_dir}' にアバターの .blend がありません")
    motions = stems(args.motion_dir, ".fbx")
    split = read_split(args.split)

    print("🔍 アバターの .blend を調べています...")
    avatar_infos = run_scene_info(avatar_paths)
    avatar_names = [i["stem"] for i in avatar_infos]
    notes, added = load_avatar_notes(args.avatars_csv, avatar_names)

    # モーション適用済み .blend があれば実際のフレーム範囲を使う
    frames = {m: (split.get(m, {}).get("frames") or "") for m in motions}
    fps = {}
    blend_paths = sorted(glob.glob(os.path.join(args.blend_dir, "*.blend")))
    if blend_paths:
        print("🔍 モーション適用済みの .blend を調べています...")
        for info in run_scene_info(blend_paths):
            resolved = resolve_blend(info["stem"], avatar_names, motions)
            if resolved and info.get("action"):
                frames[resolved[1]] = str(info["frame_end"] - info["frame_start"] + 1)
                fps[resolved[1]] = info["fps"]

    root = args.out
    os.makedirs(root, exist_ok=True)
    readme_path = os.path.join(root, "README.md")
    today = time.strftime("%Y-%m-%d")

    def note(avatar, key):
        return notes.get(avatar, {}).get(key) or "（未記入）"

    lines = [
        f"# 柔道データセット {os.path.basename(os.path.normpath(root))}",
        "",
        "Blender で人物アバターに柔道に近いモーション（転倒・受け身・回転・はう・起き上がり等）を適用し、",
        "12台のカメラからレンダリングした画像と、19点キーポイントの正解2D/3D座標のデータセット。",
        "**既存のデータセット（日常動作）とは混合せず、柔道データ単独で学習に使う。**",
        "",
        f"- 生成元リポジトリ: R8_kenkyu（コミット {git_revision()}）",
        "- 設計書: `docs/design/20261020_judo_dataset.md`、手順書: `docs/procedure/generate_dataset_manual.md`",
        f"- README 生成日: {today}",
        "",
        "## アバター",
        "",
        "| アバター | 元ファイル | 性別 | 体格 | 服装 | メッシュ（マテリアル） | 追加日 | 備考 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for info in avatar_infos:
        a = info["stem"]
        meshes = "<br>".join(f"{m['name']} ({', '.join(m['materials'])})" for m in info.get("meshes", [])
                             if not m.get("hide_render")) or "-"
        lines.append(f"| {a} | `motion_apply/{a}.blend` | {note(a, 'sex')} | {note(a, 'body')} | "
                     f"{note(a, 'clothing')} | {meshes} | {note(a, 'added')} | {notes.get(a, {}).get('note', '')} |")
    lines += [
        "",
        "性別・体格・服装・備考は `motion_apply/avatars.csv` に記入し、README を再生成すると反映される。",
        "",
        "## モーションと分割",
        "",
        "分割はモーション単位（同じモーションは全アバター・全カメラで同じ分割）。割り当ては `motion_apply/judo_split.csv`。",
        "",
        "| モーション | フレーム数 | 分割 |",
        "|---|---|---|",
    ]
    for m in motions:
        lines.append(f"| {m} | {frames.get(m) or '-'} | {split.get(m, {}).get('split') or '（未記入）'} |")
    total_frames = sum(int(v) for v in frames.values() if v.isdigit())
    fps_values = sorted(set(fps.values()))
    lines += [
        "",
        f"合計 {len(motions)} モーション・{total_frames} フレーム"
        + (f"（{', '.join(map(str, fps_values))} fps）" if fps_values else ""),
        "",
        "## キーポイント（19点）",
        "",
        "| idx | 名前 | ボーン(mixamorig:) | 位置 |",
        "|---|---|---|---|",
    ]
    lines += [f"| {i} | {n} | {b} | {p} |" for i, n, b, p in KEYPOINTS]
    lines += [
        "",
        "## データ仕様",
        "",
        "- 画像: 1000×1000、JPEG（品質95）、EEVEE Next でレンダリング",
        "- カメラ: 12台（Camera1〜12）。アバターの .blend に設置（既存データと同じ配置: 半径約3.44m・高さ0.88m・30°間隔・50mm）",
        "- 背景: 画像を貼った板（`Background`）をカメラの周回に合わせて回転させ、どのカメラからも背景が映るようにしている",
        "- 腰(Hips)の水平移動は除去している（転がる・はう動作もその場で動く）",
        "- 2D座標: 画像ピクセル座標（原点は左上）",
        "- 3D座標: Blenderのワールド座標[m]（Z上向き）。**全カメラで同じ値**（カメラ座標系ではない）",
        "- visibility: カメラから関節付近へ5本のレイを飛ばした可視率で判定。2=見える(≥0.6)、1=一部遮蔽(≥0.2)、0=見えない・画面外",
        "- bbox: アバターのメッシュ全頂点の投影の外接矩形 (xmin, ymin, xmax, ymax)[px]",
        "",
    ]
    lines += postprocess_section(root)
    lines += [
        "## ファイル構成",
        "",
        "```",
        f"{os.path.basename(os.path.normpath(root))}/",
        "├── README.md",
        "├── <avatar>_<motion>/                      モーションごとのフォルダ（名前の空白は _）",
        "│   ├── <avatar>_<motion>_Camera{N}_{frame:04d}.jpg",
        "│   ├── <avatar>_<motion>_2d_annotation.csv",
        "│   ├── <avatar>_<motion>_3d_annotation.csv",
        "│   └── _done.json                         全カメラ・全フレームの生成完了マーカー",
        "├── {train,val,test}_{2d,3d}_annotation.csv  分割ごとの結合CSV（image_path 列 = ルートからの相対パス）",
        "├── {train,val,test}_coco.json              HRNet用（COCO keypoints形式, file_name = image_path）",
        "├── {train,val,test}.npz                    MotionBERT用（S=3Dワールド座標, joints_2d, confidence, bbox, image_path）",
    ]
    if os.path.exists(os.path.join(root, POSTPROCESS_JSON)):
        lines += [
            "├── postprocess.json                        画像加工の設定",
            "├── postprocess_params.csv                  画像ごとの B-1 の強さ（image_path 列で対応）",
        ]
    lines += [
        "├── inspection/                             検査結果（受け渡し不要）",
        "└── logs/                                   生成ログ（受け渡し不要）",
        "```",
        "",
        "CSVの列: `filename, J{0..18}_{x,y[,z],visibility}, bbox_{xmin,ymin,xmax,ymax}, avatar, motion, camera, frame`"
        "（結合CSVは末尾に `split, image_path` を追加）",
        "",
        "## 件数",
        "",
    ]
    done = sorted(glob.glob(os.path.join(root, "*", DONE_MARKER)))
    split_counts = {s: count_rows(os.path.join(root, f"{s}_2d_annotation.csv"))
                    for s in SPLITS if os.path.exists(os.path.join(root, f"{s}_2d_annotation.csv"))}
    if not done and not split_counts:
        lines.append("（未生成）")
    else:
        lines.append(f"- 生成完了したモーション×アバター: {len(done)}")
        if split_counts:
            lines += ["", "| 分割 | 画像・アノテーション数 |", "|---|---|"]
            lines += [f"| {s} | {n:,} |" for s, n in split_counts.items()]
            lines.append(f"| 合計 | {sum(split_counts.values()):,} |")
    history = previous_history(readme_path)
    history.append(f"- {today} README生成（アバター: {', '.join(avatar_names)}）")
    lines += ["", "## 改訂履歴", ""] + history + [""]

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"✅ README を書き出しました: {readme_path}")
    blanks = [a for a in avatar_names if not all(notes.get(a, {}).get(k) for k in ("sex", "body", "clothing"))]
    if added:
        print(f"📝 {args.avatars_csv} に新しいアバターの行を追加しました: {added}")
    if blanks:
        print(f"⚠️ 性別・体格・服装が未記入のアバター: {blanks}\n   {args.avatars_csv} に記入して readme を再実行してください。")


# ---------------- render / mask ----------------
def pending_jobs(jobs, out, is_partial, force):
    """完了マーカーのあるモーションを除いたジョブ（部分実行・--force のときは全部）"""
    todo = []
    for job in jobs:
        done_path = os.path.join(out, job[1], DONE_MARKER)
        if not is_partial and not force and os.path.exists(done_path):
            print(f"⏭ 完了済みのためスキップ: {job[1]}")
        else:
            todo.append(job)
    print(f"\n📂 {len(todo)} / {len(jobs)} ファイルを処理します → {out}\n")
    return todo


def run_blender_jobs(todo, script, out, script_args):
    """ジョブごとに Blender を起動して script を実行する。ログは <out>/logs/<blend名>.log。
    script_args(avatar, motion) は script に渡す追加の引数を返す"""
    log_dir = os.path.join(out, "logs")
    os.makedirs(log_dir, exist_ok=True)
    failed = []
    t_all = time.time()
    for i, (blend_path, stem, avatar, motion) in enumerate(todo, 1):
        print(f"==================== [{i}/{len(todo)}] {stem} ====================")
        cmd = [BLENDER_PATH, "-b", blend_path, "--python-exit-code", "1", "-P", script, "--",
               "--out", out] + script_args(avatar, motion)
        log_path = os.path.join(log_dir, f"{stem}.log")
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                log.write(line)
                if line.startswith(("🎬", "🎭", "  📷", "✅", "❌", "Traceback", "Error")):
                    print(line, end="")
            proc.wait()
        if proc.returncode != 0:
            print(f"❌ 失敗（終了コード {proc.returncode}）。ログ: {log_path}")
            failed.append(stem)
        print()

    elapsed = time.time() - t_all
    print(f"🎉 終了: 成功 {len(todo) - len(failed)} / {len(todo)}、⏱️ {elapsed / 60:.1f} 分")
    if failed:
        print("失敗:", ", ".join(failed))
        sys.exit(1)


def camera_frame_args(args):
    extra = []
    if args.cameras:
        extra += ["--cameras", args.cameras]
    if args.frames:
        extra += ["--frames", args.frames]
    return extra


def cmd_render(args):
    jobs = list_jobs(args)
    is_partial = bool(args.cameras or args.frames)
    readme_path = os.path.join(args.out, "README.md")
    if not is_partial and not os.path.exists(readme_path):
        sys.exit(f"❌ {readme_path} がありません。本番レンダリングの前に readme でアバターを記録してください。")
    todo = pending_jobs(jobs, args.out, is_partial, args.force)
    run_blender_jobs(todo, RENDER_SCRIPT, args.out,
                     lambda avatar, motion: ["--avatar", avatar, "--motion", motion] + camera_frame_args(args))


def cmd_mask(args):
    """画像加工 B-2 用のアバターのマスクを、render と同じジョブ一覧でレンダリングする"""
    jobs = list_jobs(args)
    out = os.path.abspath(args.out or args.src.rstrip("\\/") + "_mask")
    is_partial = bool(args.cameras or args.frames)
    todo = pending_jobs(jobs, out, is_partial, args.force)
    run_blender_jobs(todo, MASK_SCRIPT, out,
                     lambda avatar, motion: ["--samples", str(args.samples)] + camera_frame_args(args))


# ---------------- main ----------------
def main():
    parser = argparse.ArgumentParser(description="柔道データセット(judo_v1)作成の一括ランチャー")
    parser.add_argument("--avatar-dir", default=DEFAULT_AVATAR_DIR, help="アバターの .blend があるフォルダ")
    parser.add_argument("--blend-dir", default=DEFAULT_BLEND_DIR, help="モーション適用済み .blend のフォルダ")
    parser.add_argument("--motion-dir", default=DEFAULT_MOTION_DIR, help="モーションFBXのフォルダ（モーション名の解決に使う）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="シーン検査")

    p_readme = sub.add_parser("readme", help="README.md を生成")
    p_readme.add_argument("--out", required=True, help="データセットの出力ルート")
    p_readme.add_argument("--split", default=DEFAULT_SPLIT_CSV, help="分割指定CSV")
    p_readme.add_argument("--avatars-csv", default=DEFAULT_AVATARS_CSV, help="アバターの説明CSV（手入力欄）")

    p_render = sub.add_parser("render", help="画像とアノテーションを生成")
    p_render.add_argument("--out", required=True, help="データセットの出力ルート")
    p_render.add_argument("--only", help="処理する .blend 名（拡張子なし）をカンマ区切りで指定")
    p_render.add_argument("--cameras", help="処理するカメラをカンマ区切りで指定（試験用）")
    p_render.add_argument("--frames", help="処理するフレーム範囲 例: 1-10（試験用）")
    p_render.add_argument("--force", action="store_true", help="完了済みのモーションも作り直す")

    p_mask = sub.add_parser("mask", help="画像加工（B-2 色合わせ）用のアバターのマスクを生成")
    p_mask.add_argument("--src", required=True, help="加工前のデータセットのルート（マスクの既定の出力先 <src>_mask に使う）")
    p_mask.add_argument("--out", help="マスクの出力ルート（既定: <src>_mask）")
    p_mask.add_argument("--only", help="処理する .blend 名（拡張子なし）をカンマ区切りで指定")
    p_mask.add_argument("--cameras", help="処理するカメラをカンマ区切りで指定（試験用）")
    p_mask.add_argument("--frames", help="処理するフレーム範囲 例: 1-10（試験用）")
    p_mask.add_argument("--samples", type=int, default=8, help="EEVEE のサンプル数（輪郭の滑らかさ）")
    p_mask.add_argument("--force", action="store_true", help="完了済みのモーションも作り直す")

    args = parser.parse_args()
    {"check": cmd_check, "readme": cmd_readme, "render": cmd_render, "mask": cmd_mask}[args.command](args)


if __name__ == "__main__":
    main()
