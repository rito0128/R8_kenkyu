# realism_trial: リアル風CGの試験（2026-10-27）

base_model の judo_v1 と同じポーズ・カメラ・背景で、次の3つを試した作業用ディレクトリ。データセット本体（judo_v1）やパイプラインには組み込んでいない。

| 記号 | 内容 | 場所 |
|---|---|---|
| A-1 | 照明を道場の HDRI に替える（Sun を消し、HDRI の天井照明から柔らかい影を抽出） | Blender内 `scripts/render_hdri_trial.py` |
| B-2 | アバターの色味・明るさを背景に寄せる（Lab の Reinhard 法）＋輪郭のライトラップ | 画像加工 `scripts/postprocess.py` |
| B-1 | カメラの劣化を再現（露出・WB・ピンぼけ・手ぶれ・色収差・周辺減光・ノイズ・JPEG） | 画像加工 `scripts/postprocess.py` |

- `hdri/dojo_pano.exr`: 背景画像と同じ手続き的な道場を、アバターの位置（高さ1.0m）から撮った360°パノラマ。
  `generate_dataset/make_dojo_background.py --panorama` で作成。背景板と同じ角度だけワールドを回すので、どのカメラでも背景と照明の向きが一致する
- `samples/`: 4モーション（Crawling, Standing_Up, Dive_Roll, Fall_Flat）× Camera1,4,7,10 × 中央の1フレーム
  - `baseline/`（judo_v1 からコピー）, `hdri/`（A-1）, `mask/`（アバターの不透明度）, `harmonized/`（A-1+B-2）, `degraded/`（A-1+B-2+B-1、`params.json` に乱数で決めた強さ）
  - `baseline_harmonized/`（現行+B-2）, `baseline_degraded/`（現行+B-2+B-1）: A-1 を使わず、judo_v1 の画像に画像加工だけをかけた版。
    マスクは照明に依存しないので `mask/` を共用。B-1 の強さは同じ画像名なら A-1 版と同じ
  - `contact_sheets/<モーション>.jpg`: 行 = カメラ、列 = 現行 / A-1 / +B-2 / +B-1
  - `contact_sheets_b/<モーション>.jpg`: 列 = 現行 / B-2 / B-2+B-1 / （参考）A-1+B-2+B-1
- 再実行: `bash generate_dataset/blender_file/realism_trial/scripts/run_trial.sh`（R8_kenkyu で実行）

調整したパラメータ: `--sun-threshold 0.8 --sun-angle 20`（2.0 では影がほぼ出ず、既存 Sun ×0.25 では影が硬すぎた）。
