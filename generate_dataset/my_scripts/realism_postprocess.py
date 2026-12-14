"""
レンダリング後の画像加工（画素の位置を変えない加工だけ。キーポイント・bbox の正解はそのまま使える）。

    B-2 色合わせ   harmonize(): アバターの色味・明るさを背景に寄せる（Lab 空間で平均・標準偏差を部分的に合わせる、Reinhard 法）
                   ＋ 輪郭に背景の光を少しにじませる（ライトラップ。切り抜いて貼った感じを減らす）。
                   アバターの範囲はマスク（不透明度 0〜1）で与える
    B-1 劣化の再現 sample_params() で強さを乱数で決め、degrade() でかける:
                   露出・ホワイトバランスのずれ、ピンぼけ・手ぶれ、色収差、周辺減光、センサーノイズ、JPEG 圧縮

画像は OpenCV の BGR、float32、0〜1。
generate_dataset/blender_file/realism_trial（試験, 2026-10-27）で作り、postprocess_dataset.py と試験の postprocess.py から使う。
"""
import cv2
import numpy as np

# sample_params() が返すキー（postprocess_params.csv の列順）
B1_PARAM_NAMES = ["exposure_ev", "wb_gain_r", "wb_gain_b", "defocus_sigma", "motion_blur_px", "motion_blur_deg",
                  "chromatic_aberration", "vignette", "shot_noise", "read_noise", "jpeg_quality"]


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
    """戻り値: (JPEG を復号した画像 uint8, JPEG のバイト列)。保存はバイト列をそのまま書く（再圧縮しない）"""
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
