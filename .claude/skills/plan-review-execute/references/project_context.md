# R8_kenkyu プロジェクト文脈

設計書・計画書を書く前提知識。内容はコードを読んで確認した時点（2026-10-20）のもの。
記述とコードが食い違ったらコードを正とし、このファイルも更新する。

## 研究の概要

- 3DCG(Blender)で人物アバターにモーションを適用し、多視点からレンダリングして
  「画像 + 正解2D/3Dキーポイント」を自動生成する。
- そのデータで 2D姿勢推定(HRNet) と 2D→3Dリフティング(MotionBERT) を追加学習する。
  **学習は別リポジトリで行う**。このリポジトリの責務は「データセット生成」と「推定結果の評価」。
- 人体モデルは COCO/H36M の17点を、首〜腰の脊柱を細かく取れる **19点** に拡張している。
  狙いは背中の曲がり（恒常性・柔軟性）を表現すること。応用先として柔道などの接触競技を想定。

## キーポイント定義（19点）

| idx | 名前 | Blenderボーン(mixamorig:) | 位置 |
|---|---|---|---|
| 0 | head | Head | tail |
| 1 / 2 | left / right_shoulder | LeftShoulder / RightShoulder | tail |
| 3 / 4 | left / right_elbow | LeftArm / RightArm | tail |
| 5 / 6 | left / right_wrist | LeftForeArm / RightForeArm | tail |
| 7 / 8 | left / right_hip | LeftUpLeg / RightUpLeg | head |
| 9 / 10 | left / right_knee | LeftUpLeg / RightUpLeg | tail |
| 11 / 12 | left / right_ankle | LeftLeg / RightLeg | tail |
| 13 | spine0 | Hips | head |
| 14 | spine1 | Hips | tail |
| 15 | spine2 | Spine | tail |
| 16 | spine3 | Spine1 | tail |
| 17 | spine4 | Spine2 | tail |
| 18 | spine5 | Neck | tail |

定義の正本は `generate_dataset/generate_anotation_ver4.py` の `BONE_INDEX_MAP`。
評価側の名前・区間定義は `zikkenn2/common.py`（`KP19_NAMES`, `SPINE_CHAIN`）。
17点モデルは 2D=COCO17順、3D=H36M17順（`zikkenn2/common.py` の `KP17_*_NAMES`）。

## データセット生成パイプライン

```
Mixamo FBX ──(motion_apply/apply_motion.py)──▶ motion_apply/output/<blend>_<motion>.blend
                                                     │ (カメラ12台・背景板・Armature名の準備が必要 ※)
                                                     ▼
       run_bath.py ── blender -b <blend> -P generate_dataset/generate_anotation_ver4.py
                                                     ▼
       generated_demo_img/<blend名>/out_Camera{N}_{frame:04d}.png
                                    <blend名>_2d_annotation.csv / _3d_annotation.csv
                                                     ▼
       generate_dataset/my_scripts/merge_csv.py  → merged_{2d,3d}_annotation.csv
              ├─ convert_csv_to_json.py → COCO形式JSON（HRNet学習用）
              └─ convert_csv_to_npz.py  → MotionBERT用 npz
```

### motion_apply/
- `apply_motion.py`: `motion_apply/*.blend` × `motion_apply/motion/*.fbx` の全組合せについて、
  .blendを `output/` に複製し、Blenderをバックグラウンド起動して `apply_motion_blender.py` を実行。
  **FBXの置き場所は `motion/`**（柔道用FBXは `motion_judodataset/` にあるので、使うならパス変更が必要）。
- `apply_motion_blender.py`: FBXのArmatureからターゲットArmatureへ、ボーンごとのワールド回転を
  リターゲット（レストポーズ差・ボーン軸のねじれを補正）。Hipsのみ位置も腰の高さ比でスケールして転写。
- `motion_list.csv`: 柔道用24モーションとフレーム数（合計2841フレーム）。

### generate_dataset/generate_anotation_ver4.py（Blender内で実行）
- 前提オブジェクト名: Armature=`Armature`、カメラ=`Camera1`〜`Camera12`、背景板=`Background`。
- 処理: Hipsの水平(X,Y)移動のFカーブを削除（その場で動く形にする）→ カメラごとに全フレームを
  レンダリング(PNG, 1000×1000) → 2D/3DキーポイントとbboxをCSVに書き出し。
- 背景板はカメラ1を基準に、アバター中心まわりでカメラの周回に追従させる（どのカメラからも背景が映る）。
- visibility: カメラから関節の手前1.5cmへ5本のレイを飛ばし、可視率 ≥0.6→2、≥0.2→1、それ未満→0。
  画面外は0。
- 3D座標はワールド座標（root相対でもカメラ座標でもない）。**3D CSVの座標は全カメラで同じ値**で、
  visibilityだけカメラごとに異なる。
- bbox はアーマチュアの子メッシュ全頂点の投影の min/max（画面内の頂点のみ）。
- `generate_anotaion_ver4.py`（綴り違い）はデバッグ版: Camera1のみ + キーポイント描画画像を保存。
- 出力先・Blenderパス・cv2のパスがフルパスでハードコードされている。

### その他
- `generate_segmentation_ver1.py`: アバターのマスク画像(Object Index, Cycles)を出力。
- `edit_pose_ver17.py`, `get_keypoint.py`, `load_fbx_motion.py`: 旧版。`readme.txt` に版ごとの変遷。

### 柔道データセット(judo_v1)用パイプライン（2026-10-23 実装）
- 手順書: `docs/procedure/generate_dataset_manual.md`、設計書: `docs/design/20261020_judo_dataset.md`
- `generate_dataset/run_judo_dataset.py`（check / readme / render）→ Blender内で `generate_anotation_ver5.py`,
  `judo_scene_info.py` を実行。結合・変換・検査は `generate_dataset/my_scripts/` の
  `build_judo_dataset.py`, `convert_csv_to_{json,npz}.py --root`, `inspect_judo_dataset.py`。
- 出力ルート `D:/judo_dataset/judo_v1/`（外付けSSD）。分割は `motion_apply/judo_split.csv`、アバター説明は `motion_apply/avatars.csv`。
- カメラ・背景はユーザーがアバターの .blend に設置する。
- **ver4 の Hips 水平移動除去は骨格によって誤動作する**（ローカルX,Y固定削除。base_model では高さが消え前後移動が残る）。
  ver5 で修正済み。ver4 で作った過去データが影響を受けていたかは未確認。
- 出力をリダイレクトすると cp932 で絵文字 print が落ちる → `PYTHONUTF8=1`。
- 背景: `make_dojo_background.py`（道場画像を撮影カメラ高さ0.883mの透視で生成, EXR）、`setup_dojo_background.py`（背景板に貼り、
  EEVEE用の影だけの床 ShadowCatcher を追加）。ver5 の背景追従は「背景板と向かい合うカメラ」基準・鉛直軸まわりの回転
  （ver4 は Camera1 固定・腰中心の3D回転で、背景が傾く不具合があった）。
  背景板と一緒にシーン内の全ライトも同じ回転で動かす（カメラ・アバター・背景・光源の位置関係をどのカメラでも保つ）。

### 既知のギャップ・注意点（データセット生成）
- `motion_apply/base_model.blend` は Armature名=`Human.rig`、**カメラ・背景板・ライトなし**、
  解像度1920×1080、24fps。`generate_anotation_ver4.py` の前提（`Armature`, Camera1〜12, `Background`）と
  合わないため、モーション適用後のシーンにカメラ等を用意する工程が要る。
- 参考の撮影済みシーン `generate_dataset/blender_generate_dataset/StanToRoll.blend`:
  カメラ12台が半径約3.44m・高さ0.88mの円周上に30°間隔、焦点距離50mm、Sunライト、1000×1000、30fps。
  （`Background` 板は含まれていない）
- `convert_csv_to_npz.py` は image_path に `.jpg` を補完するが、レンダリングは `.png`。
- `convert_csv_to_npz.py` は visibility>0 を一律 confidence=1.0 にしている。
- `run_bath.py` が参照する `generate_dataset/blender_file/run/` は現在存在しない。
- 生成物（画像・CSV）は `.gitignore` で除外されている。

## Blenderの調べ方

```bash
"/c/Program Files/Blender Foundation/Blender 4.5/blender.exe" -b <file.blend> -P <inspect.py>
```
inspect.py で `bpy.data.objects` / `scene.render` / `armature.data.bones` を print し、grep で抽出する。
一時スクリプトはスクラッチパッドに置く。

## 評価（zikkenn, zikkenn2）

- `zikkenn/`: motion_007（12カメラ×101フレーム）での検証。経緯は `zikkenn/SESSION_NOTES.md`。
- `zikkenn2/`: motion_00x_test（12カメラ×386フレーム、推定はCamera1/4）での検証。
  `analysis_NN_*.py` が番号ごとの解析、結果は `zikkenn2/<NN>/`。共通読込は `zikkenn2/common.py`。
  学会発表(A-14-02, 2026/9/24)の想定質問は `zikkenn2/A-14-2_想定質問と指摘事項.md`。
- 推定結果の形式:
  - 2D(HRNet): `predictions/out_Camera{N}_XXXX.json`、`[0]["keypoints"]`(K×2), `[0]["keypoint_scores"]`
  - 3D(MotionBERT): `predictions/<motion>_Camera{N}.json`、`[i]["frame_id"]`(0始まり),
    `[i]["instances"][0]["keypoints"]`(K×3)
- 慣例: 図は png と eps を両方出力、matplotlibの日本語フォントは `Yu Gothic`（指定しないと文字化け）。

### 過去の知見（計画時に考慮すること）
- 3D推定は正規化された無次元値、正解は実寸。絶対誤差を比べるならスケール合わせが必要。
  これまでは CV(=std/mean)・角度・変化率など無次元指標で代替してきた。
- 3D推定の head(kp0) の x,y は root正規化のアーティファクトで(0,0)固定になることがある。
- MotionBERTの `keypoint_scores` は常に1.0で信頼度として使えない。
- 過去にバッチ推論のループバグで Camera2〜12 の3D推定がバイト単位で同一になったことがある。
  カメラ間で結果が同一でないか最初に確認する。
- 2D推定は特定カメラ・特定フレーム区間で破綻（キーポイントが画面外へ飛ぶ）することがあり、
  全カメラをプールした統計はそれに引きずられる。カメラ別・中央値も併記する。
- 遮蔽ラベル(visibility)で層別すると、遮蔽区間と動作量の少ない区間が重なり交絡することがある。
- 学習データの課題として指摘されたこと: モーションが日常動作中心、アバターが2体のみ、
  CGのみで実写評価なし、学習/検証の件数がスライドと合わない（件数は実ファイルで数え直す）。
