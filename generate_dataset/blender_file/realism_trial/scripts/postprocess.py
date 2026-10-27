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

import cv2
import numpy as np


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


# ---------------- B-2 色合わせ ----------------
def harmonize(img, alpha, strength, wrap):
    """img: BGR float32 0〜1, alpha: 0〜1（1 = アバター）"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    fg, bg = alpha > 0.5, alpha < 0.05
    if fg.sum() < 50 or bg.sum() < 50:
        return img
    out = lab.copy()
    for c in range(3):
        mf, sf = lab[..., c][fg].mean(), lab[..., c][fg].std() + 1e-6
        mb, sb = lab[..., c][bg].mean(), lab[..., c][bg].std() + 1e-6
        if c == 0:
            # 明るさ: 平均は半分だけ寄せ、コントラストは 0.8〜1.25 倍の範囲で寄せる（アバターの陰影を潰さない）
            target_m = mf + strength * 0.5 * (mb - mf)
            ratio = 1 + strength * (np.clip(sb / sf, 0.8, 1.25) - 1)
        else:
            # 色味（a, b）: 平均を寄せて背景の色かぶりを移す
            target_m = mf + strength * (mb - mf)
            ratio = 1.0
        out[..., c] = (lab[..., c] - mf) * ratio + target_m
    adjusted = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
    a = cv2.GaussianBlur(alpha, (0, 0), 1.0)[..., None]  # 境界をなじませる
    comp = adjusted * a + img * (1 - a)
    # ライトラップ: 輪郭の内側に、ぼかした背景の色を混ぜる
    inv = 1 - alpha
    bg_blur = cv2.GaussianBlur(img * inv[..., None], (0, 0), 8) / (cv2.GaussianBlur(inv, (0, 0), 8)[..., None] + 1e-4)
    rim = (alpha * (1 - cv2.GaussianBlur(alpha, (0, 0), 3)))[..., None] * 2
    rim = np.clip(rim, 0, 1) * wrap
    return np.clip(comp * (1 - rim) + bg_blur * rim, 0, 1)


# ---------------- B-1 劣化の再現 ----------------
def sample_params(rng):
    return {
        "exposure_ev": float(rng.uniform(-0.4, 0.3)),
        "wb_gain_r": float(rng.uniform(0.92, 1.08)),
        "wb_gain_b": float(rng.uniform(0.92, 1.08)),
        "defocus_sigma": float(rng.uniform(0.0, 1.0)),
        "motion_blur_px": float(rng.uniform(0, 6)) if rng.random() < 0.5 else 0.0,
        "motion_blur_deg": float(rng.uniform(0, 180)),
        "chromatic_aberration": float(rng.uniform(0, 0.0015)),
        "vignette": float(rng.uniform(0, 0.35)),
        "shot_noise": float(rng.uniform(0.002, 0.01)),
        "read_noise": float(rng.uniform(0.002, 0.008)),
        "jpeg_quality": int(rng.integers(40, 86)),
    }


def motion_kernel(length, deg):
    n = max(3, int(np.ceil(length)) | 1)
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    for t in np.linspace(-length / 2, length / 2, n * 4):  # 中心対称（像の位置がずれない）
        k[int(round(c + t * dy)), int(round(c + t * dx))] = 1
    return k / k.sum()


def degrade(img, p, rng):
    h, w = img.shape[:2]
    lin = srgb_to_linear(img)
    lin = lin * (2 ** p["exposure_ev"])
    lin[..., 2] *= p["wb_gain_r"]  # BGR
    lin[..., 0] *= p["wb_gain_b"]
    if p["defocus_sigma"] > 0.05:
        lin = cv2.GaussianBlur(lin, (0, 0), p["defocus_sigma"])
    if p["motion_blur_px"] > 0.5:
        lin = cv2.filter2D(lin, -1, motion_kernel(p["motion_blur_px"], p["motion_blur_deg"]))
    # 色収差: R を外側へ、B を内側へわずかに拡大縮小（画像中心基準）
    ca = p["chromatic_aberration"]
    for ch, s in ((2, 1 + ca), (0, 1 - ca)):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
        lin[..., ch] = cv2.warpAffine(lin[..., ch], m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # 周辺減光
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    lin = lin * (1 - p["vignette"] * r2)[..., None]
    # センサーノイズ（光量に比例するショットノイズ＋一定の読み出しノイズ）
    sigma = np.sqrt(np.clip(lin, 0, None) * p["shot_noise"] + p["read_noise"] ** 2)
    lin = lin + rng.normal(size=lin.shape).astype(np.float32) * sigma
    out = (linear_to_srgb(lin) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), buf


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
