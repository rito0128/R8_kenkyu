# MTG 資料用素材: 柔道データセット judo_v2（2026-11-11）

作成スクリプト: `.tmp/make_mtg_materials.py`（出力フォルダを引数に指定）。元データは `D:/judo_dataset/judo_v2`（加工前）・`judo_v2_mask`・`judo_v2_post`（加工後）。

| ファイル | 内容 |
|---|---|
| `1_avatars.png` | データセットに使った4体（上: 正面 Camera4、下: 斜め Camera2。Standing Up の最終フレーム） |
| `1_avatars/<avatar>_Camera{4,2}.jpg` | 上の元画像（1000×1000、切り抜きなし） |
| `2_postprocess.png` | 画像加工の手法と前後（加工前 → マスク → B-2 色合わせ → B-2＋B-1）。下段は拡大、最下部にこの画像の加工パラメータ |
| `2_postprocess/*.png` | 上の各段階の画像（1000×1000） |
| `3_motion/Dive_Roll_4avatars_Camera2.mp4` | モーションの例（Dive Roll、119フレーム・30fps・約4秒）を4体並べた動画（加工前） |
| `3_motion/Dive_Roll_base_model_judogi_white_Camera2_keypoints.mp4` | 同じモーションの、加工前と、加工後＋正解キーポイント（19点・visibility で色分け）の比較動画 |
| `3_motion/Dive_Roll_base_model_judogi_white_12cameras_frame60.png` | 同じフレームを12台のカメラで見た一覧 |

## データセットの規模

| 項目 | judo_v1 | judo_v2 |
|---|---|---|
| アバター数 | 1 | 4 |
| モーション数 | 24（2,865フレーム・30fps） | 24（同じ） |
| カメラ数 | 12（30°間隔） | 12（同じ） |
| 1アバターあたりの画像数 | 34,380（2,865 × 12） | 34,380 |
| 総データ数（画像・アノテーション） | 34,380 | **137,520**（34,380 × 4） |

| 分割（モーション単位） | モーション数 | フレーム数 | judo_v2 の画像数 |
|---|---|---|---|
| train | 16 | 2,037 | 97,776 |
| val | 4 | 400 | 19,200 |
| test | 4 | 428 | 20,544 |
| 合計 | 24 | 2,865 | 137,520 |

## データセットの要点（設計書 `docs/design/20261109_judo_dataset_v2.md` より）

- 4体 × 24モーション × 12カメラ = 137,520枚（train 97,776 / val 19,200 / test 20,544）、分割はモーション単位
- 体形: 標準（base_model）、筋肉質（MPFB muscle 1.0 / weight 1.0）、太め（muscle 0.3 / weight 1.0 / proportions 0.0）
- 柔道着: 白のテクスチャと黒帯（形は Tシャツ＋ズボンのまま）
- visibility「見えない」の割合: 標準 21.2%、筋肉質 26.9%、太め 26.6%
