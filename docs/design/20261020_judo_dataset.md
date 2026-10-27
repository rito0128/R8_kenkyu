# 設計書: 柔道特化データセットの作成

- ステータス: Approved
- 作成日: 2026-10-20
- 承認日: 2026-10-23
- 関連: ブランチ `zikken3`、`motion_apply/`（柔道用モーション24本）、過去の検証 `zikkenn/`, `zikkenn2/`

## 1. 背景と目的

これまでの19点モデルの学習データは日常動作中心で、アバターは2体のみだった。学会発表(A-14-02)の検討でも
「腕が体に隠れる姿勢が少ない」「アバターのバリエーション不足」が3D精度悪化（セルフオクルージョン時 0.58→1.04）
の原因候補として挙がっている（`zikkenn2/A-14-2_想定質問と指摘事項.md` Q6, Q14）。

柔道では、投げられる・受け身・寝技など **床付近で体を丸める・ねじる・他の部位で隠れる姿勢** が多い。
これらに近いモーション（転倒・受け身・回転・はう・起き上がり等）で19点のデータセットを作り、
別リポジトリで HRNet / MotionBERT を追加学習できる形で受け渡すことが目的。
学習では既存データセットと混合せず、**柔道データ単独**で使う。

## 2. スコープ

- やること:
  - `motion_apply/motion_judodataset/` の24モーションをアバターに適用した .blend の生成
  - 全モーション×全カメラのレンダリング（JPEG）と 2D/3D アノテーションCSVの生成
  - 学習用形式（COCO JSON / MotionBERT npz）への変換と、ユーザー指定による train/val/test の分割
  - アバターの種類を記録した `README.md` の作成（レンダリング開始前）
  - 生成データの検査（件数、キーポイントの画面内率、目視確認用のプロット画像の抜き取り）
- やらないこと:
  - モデルの学習（別リポジトリ）
  - 学習済みモデルの評価（学習後に別途「評価計画書」を作る）
  - 既存データセットとの混合
  - 2人組の組み手（相手との接触・相手による遮蔽）の再現 — 今回は1人のモーションのみ
  - アバターの新規作成（アバターはユーザーが後で追加する。パイプラインは複数アバターに対応させる）
  - カメラ配置の変更（既存と同じ水平1段12台）
  - 撮影シーン（カメラ・背景）の作成 — ユーザーがアバターの .blend にあらかじめ設置する

## 3. 成果物

出力ルートは外付けSSD上の `D:/judo_dataset/judo_v1/`（以下 `<ROOT>`）。

| 成果物 | パス | 形式 | 受け渡し先 |
|---|---|---|---|
| モーション適用済みシーン | `motion_apply/output/<avatar>_<motion>.blend` | .blend | なし（中間） |
| レンダリング+注釈スクリプト | `generate_dataset/generate_anotation_ver5.py`（ver4から改修） | Python(Blender) | — |
| 一括実行ランチャー | `generate_dataset/run_judo_dataset.py`（新規、`run_bath.py` を元に作成） | Python | — |
| 作成手順書 | `docs/procedure/generate_dataset_manual.md` | md | — |
| 分割指定ファイル | `motion_apply/judo_split.csv`（ユーザーが記入） | CSV | — |
| データセット説明 | `<ROOT>/README.md` | md | 学習リポジトリ |
| 画像とCSV | `<ROOT>/<avatar>_<motion>/` | JPEG + CSV | 学習リポジトリ |
| 結合CSV | `<ROOT>/{train,val,test}_{2d,3d}_annotation.csv` | CSV | 学習リポジトリ |
| COCO JSON | `<ROOT>/{train,val,test}_coco.json` | JSON | 学習リポジトリ(HRNet) |
| MotionBERT npz | `<ROOT>/{train,val,test}.npz` | npz | 学習リポジトリ(MotionBERT) |
| 検査結果 | `<ROOT>/inspection/` と本設計書の「結果」 | csv/jpg/md | — |

## 4. 現状の把握

コードと .blend を実際に開いて確認した事実:

- **モーション**: `motion_apply/motion_judodataset/` に Mixamo FBX 24本。`motion_list.csv` 上の合計 2841 フレーム
  （Running 76, Crawling 54, Dive Roll 118, Falling To Roll 54, Standing Up 342 など）。
  - `motion_list.csv` の「Fall Falt」はファイル名 `Fall Flat.fbx` の誤記。
- **apply_motion.py**: FBXの探索先は `motion_apply/motion/`（**存在しない**）。柔道用は `motion_judodataset/` にある。
  アバターは `motion_apply/*.blend` をすべて対象にするので、アバター追加は .blend を置くだけで対応できる。
  出力 `motion_apply/output/` は現在空。
- **motion_apply/base_model.blend**: Armature名 `Human.rig`(52ボーン, mixamorig命名)、メッシュ `Human`,
  `Human.low-poly`, `Human.male_casualsuit06`。**カメラ・背景板・ライト・床なし**、1920×1080、24fps、EEVEE Next。
  → カメラ・背景はユーザーがアバターの .blend に設置する（2026-10-23 決定）。
- **generate_anotation_ver4.py** の前提: Armature名 `Armature`、カメラ `Camera1`〜`Camera12`、背景板 `Background`。
  → base_model.blend の Armature 名は `Human.rig` なので、ver5 では名前に依存せず唯一のArmatureを使う。
- **参考の撮影シーン** `generate_dataset/blender_generate_dataset/StanToRoll.blend`: カメラ12台が
  半径約3.44m・高さ0.88mの円周上に30°間隔(50mm)、Sunライト、1000×1000、30fps。`Background` 板は無い。
- **画像ファイル名**: `out_Camera{N}_{frame:04d}` でモーション名を含まない。フォルダは分かれるが、
  `merge_csv.py` で結合すると `filename` 列が衝突する（過去のテスト画像は手作業で `motion_007_` を前置していた）。
- **convert_csv_to_npz.py**: 3D座標はワールド座標のまま書き出す（今回もこのまま使う）。image_path に `.jpg` を
  補完する実装で、今回JPEGで出力するため拡張子は一致する。
- **容量**: 既存のレンダリング画像(1000×1000 PNG)は 1枚 約1.3MB。出力先の外付けSSD `D:`(Crucial X9) は空き約1.7TB。

## 5. 設計

### 5.1 全体の流れ

```
[1] モーション適用     apply_motion.py（FBXフォルダを引数化）
        motion_apply/*.blend(アバター) × 24 FBX → output/<avatar>_<motion>.blend
        ※ カメラ・背景はアバターの .blend に設置済み（モーション適用時にそのまま複製される）
[2] シーン検査          run_judo_dataset.py check（必要なオブジェクトが揃っているか確認）
[3] README作成          <ROOT>/README.md にアバターの種類・モーション・分割・仕様を記録（レンダリング前）
[4] レンダリング+注釈  generate_anotation_ver5.py を run_judo_dataset.py で一括実行
        output/*.blend → <ROOT>/<avatar>_<motion>/ に JPEG + CSV
[5] 結合・分割・変換    judo_split.csv に従い結合 → COCO JSON / npz
[6] 検査                件数・画面内率・visibility分布・抜き取りプロット画像
```

### 5.2 各コンポーネント

**[1] apply_motion.py（小改修）**
- `MOTION_DIR` をコマンドライン引数（既定は従来どおり `motion/`）で切り替え可能にし、
  `python apply_motion.py --motion-dir motion_judodataset` で実行する。リターゲット処理は変更しない。
- 出力名は従来どおり `<アバターの.blend名>_<モーション名>.blend`（空白は `_`）。アバター名が先頭に付くので、
  後でアバターを追加しても名前は衝突しない。

**[2] アバター .blend の前提とシーン検査**
- アバターの .blend にユーザーが以下を設置しておく（`apply_motion.py` が .blend ごと複製するので、
  モーション適用済みファイルにもそのまま入る）:
  - カメラ `Camera1`〜`Camera12`（既存と同じ配置: 半径約3.44m・高さ0.88m・30°間隔・50mm）
  - 背景板 `Background`（画像テクスチャを貼った平面。ver4と同様、カメラの周回に合わせて自動で回す）
  - ライト、必要なら床
  - Mixamo命名（`mixamorig:*`）のアーマチュアを1つだけ。名前は `Armature` でなくてよい
- `run_judo_dataset.py check`: `motion_apply/output/*.blend` を開き、アーマチュアが1つ・Camera1〜12・`Background`
  が揃っているか、アクションが付いているかを一覧で表示する。欠けていれば render 前に気づけるようにする。
- 解像度(1000×1000)は ver5 がレンダリング時に設定するので、.blend 側の設定は問わない。

**[3] README.md（レンダリング前に作成）**
- 記載内容:
  - **アバター一覧**: アバター名（.blend名）、元ファイル、性別・体格、服装（メッシュ/マテリアル名）、作成ツール(MakeHuman)、追加日
  - モーション一覧（フレーム数）と train/val/test の割り当て（`judo_split.csv` の内容）
  - キーポイント定義（19点の順序とボーンの対応）、座標系（2D=ピクセル、3D=ワールド座標[m]）、visibility の定義
  - 画像仕様（1000×1000 JPEG 品質95、カメラ配置）、ファイル命名規則、生成に使ったスクリプトとコミット
  - 既存データセットとは混合しない旨
- アバター一覧の表は Blender から取得できる情報（.blend名・メッシュ名・マテリアル名）を自動で埋め、
  性別・体格など取得できない項目はユーザーに確認して記入する。
- アバターを追加したら行を足し、改訂履歴を README 末尾に残す。

**[4] generate_anotation_ver5.py（ver4 をコピーして改修）と run_judo_dataset.py**
- 出力先を引数化（`-- --out <ROOT>`）。ハードコードの `generated_demo_img` をやめる。
- 画像形式を JPEG（品質95）にする。
- 画像ファイル名・CSVの `filename` を `<avatar>_<motion>_Camera{N}_{frame:04d}` にしてデータセット内で一意にする。
- CSVに `avatar`, `motion`, `camera`, `frame` 列を追加（分割と評価で使う）。既存列（J0_x…, bbox_*）は互換維持。
- アーマチュアは名前（`Armature`）で探さず、シーン内の唯一のアーマチュアを使う（base_model は `Human.rig` のため）。
- 起動時に Camera1〜12・`Background` の有無を確認し、欠けていれば警告ではなくエラーで止める。
- Hips水平移動の除去は、骨格の向きに依存しない形に修正（実施メモ参照）。visibility判定、bbox算出、背景追従は ver4 のまま。
- `run_judo_dataset.py`: `motion_apply/output/*.blend` を対象に、Blenderをバックグラウンド起動する一括ランチャー。
  サブコマンドで工程を分ける:
  - `check`: シーン検査（[2]）
  - `readme --out <ROOT>`: README（[3]）を生成。アバター情報は各アバター .blend から取得
  - `render --out <ROOT> [--only <blend名>] [--cameras Camera1,...] [--frames 1-10]`: ver5 を実行。
    範囲指定は試験レンダリング用。`<ROOT>/<avatar>_<motion>/` にCSVが揃っているものはスキップ
    （中断後の再開・アバター追加時の差分実行に使う）。終了時に失敗一覧を表示。

**[5] 結合・分割・変換（generate_dataset/my_scripts/）**
- `build_judo_dataset.py`（新規）: `motion_apply/judo_split.csv`（列: `motion,frames,split`、split ∈ train/val/test、frames は参考値）を読み、
  各フォルダのCSVをモーション単位で振り分けて結合する。全アバターで同じ割り当てを使う。
  割り当てのないモーションや存在しないモーション名があればエラーで止める。
- `convert_csv_to_json.py` / `convert_csv_to_npz.py` は入出力パスを引数化するのみ。変換内容（npz はワールド座標のまま）は変えない。

**[6] 検査 `inspect_judo_dataset.py`（新規）**
- 全モーションで CSV行数 = フレーム数 × カメラ数 か、画像ファイル数と一致するか
- キーポイントが画面外（座標が 0〜1000 外）になる割合（カメラ・モーション別）
- visibility(0/1/2) の分布を既存データ（`zikkenn2/motion_00x_test_2d_annotation.csv`）と比較
  → 「遮蔽の多いデータになっているか」を数値で確認
- 各モーションから数フレームを抜き取り、キーポイントとbboxを描画した確認画像を `<ROOT>/inspection/` に保存

### 5.3 データ仕様

- キーポイント: 既存と同じ19点・同じ順序（`BONE_INDEX_MAP` を変更しない）
- 2D: 画像ピクセル座標(原点左上)、visibility ∈ {0,1,2}（判定ロジックは ver4 と同一）
- 3D: ワールド座標[m]（全カメラで同値）。npz にもワールド座標のまま書き出す
- 命名: `<avatar>_<motion>_Camera{N}_{frame:04d}.jpg`（名前の空白は `_` に置換）
- 分割: モーション単位、`judo_split.csv` でユーザーが指定（初期案 train 18 / val 3 / test 3）

### 5.4 設定値

| 項目 | 値 | 理由 |
|---|---|---|
| 出力ルート | `D:/judo_dataset/judo_v1/` | 外付けSSD（Cドライブは空き不足） |
| 解像度 | 1000×1000 | 既存データ・学習設定と揃える |
| カメラ | 12台, 半径3.44m, 高さ0.88m, 30°間隔, 50mm（アバター .blend に設置） | 既存データと揃える |
| アバター | 当面 `motion_apply/base_model.blend` の1体。後で追加 | ユーザー指定 |
| レンダラ | EEVEE Next | 既存と同じ。速度優先 |
| 画像形式 | JPEG 品質95 | ユーザー指定 |

## 6. 見積もり

- 画像枚数: 2841 フレーム × 12 カメラ = **34,092 枚**（アバター1体あたり）
- 処理時間: 実測 約0.37秒/枚 × 34,380枚 ≒ **約3.5時間/アバター**（初版の見積もりは過去実績から約4.7時間）。
- ディスク容量: 実測 JPEG品質95 で約68KB/枚 → **約2.3GB/アバター**。外付けSSDの空き約1.7TBに対し十分。
- 中間の .blend: 24ファイル × 数十MB 程度（Cドライブ、`motion_apply/output/` は .gitignore 済み）

## 7. 作業手順

1. `apply_motion.py` の FBXフォルダ引数化 → 24モーションを適用、`output/` に24ファイル生成を確認
2. 1ファイルを開いて、リターゲット結果を目視（特に Dive Roll, Falling To Roll などの回転系）
3. `run_judo_dataset.py check` 実装 → 全ファイルにカメラ・背景が揃っていることを確認
4. `generate_anotation_ver5.py` 実装 → 1モーション×1カメラ×10フレームで実行、CSV・命名・処理時間・容量と、
   全身が画角に入っているか・床付近の姿勢で visibility が過小になっていないかを確認
5. `<ROOT>/README.md` を作成（アバターの種類を記録）。ユーザーが分割を `judo_split.csv` に記入
6. 全モーション×12カメラを本番実行（バックグラウンド）
7. `build_judo_dataset.py`（結合・分割）、COCO JSON / npz 変換
8. `inspect_judo_dataset.py` で検査、README に件数を追記、結果をこの設計書に追記

## 8. 完了条件

- [ ] `motion_apply/output/` に 24モーション分の .blend があり、`check` で全ファイルがアーマチュア1つ・Camera1〜12・`Background` を含む
- [ ] 本番レンダリング開始前に `<ROOT>/README.md` にアバターの種類が記録されている
- [ ] 各モーションの2D/3D CSV行数 = そのモーションのフレーム数 × 12、合計 34,092 行（アバター1体の場合）
- [ ] 画像ファイル名がデータセット全体で一意（重複0件）、画像数 = CSV行数
- [ ] 各モーションが `judo_split.csv` の指定どおりの分割に入り、複数の分割にまたがるモーションが0件
- [ ] COCO JSON と npz がそれぞれの分割で生成され、件数が CSV と一致
- [ ] 抜き取り確認画像（各モーション最低3枚）でキーポイントが体の正しい位置に乗っている
- [ ] visibility 0/1 の割合を既存テストデータと比較した表がある

## 9. リスクと対策

| リスク | 対策 |
|---|---|
| 回転・転倒系でリターゲットが破綻（体がねじれる等） | 手順2で目視。破綻したモーションは除外し設計書に記録 |
| 床に寝た姿勢で、床面がレイを遮り visibility が過小になる（シーンに床がある場合） | 手順4で確認。過小なら visibility 判定時のみ床を除外する処理を ver5 に追加（相談の上） |
| 床付近の姿勢で全身が画角から外れる | 手順4・検査でbboxが画面端に接するフレーム率を確認。カメラはユーザーが .blend 側で調整 |
| 外付けSSDの切断・ドライブ文字の変化 | 出力ルートを引数で指定。完了済みモーションはスキップして再開できるようにする |
| 長時間レンダリング中の失敗 | モーション単位で処理し、失敗したものを一覧で出力 |
| Hips水平移動の除去で、転がる動作がその場の回転になる | 水平移動を除く方針は維持（ユーザー判断済み）。ver4 の実装の不具合は修正（実施メモ参照） |

## 10. 確認したいこと

1. ~~出力先~~ → `D:/judo_dataset/judo_v1/` で確定（2026-10-21）。
2. `motion_apply/judo_split.csv` の雛形を作成済み（列: `motion`=FBXファイル名, `frames`=参考値, `split`=空欄）。
   split 欄に train/val/test を記入してください（本番レンダリング前までに必要）。`frames` 列は参考用で処理には使わない。
3. README のアバター一覧について、`base_model` の性別・体格・服装の説明を教えてください
   （メッシュ名からは「男性・カジュアルスーツ(male_casualsuit06)」と読み取れます）。
   追加予定のアバターが決まっていれば、それも記録します。

## 実施メモ

2026-10-23 実装時の判断・発見事項:

1. **Hips水平移動の除去（ver4 の不具合を修正）**: ver4 は `pose.bones["mixamorig:Hips"].location` のローカル X,Y の
   Fカーブを固定で削除していたが、base_model の Hips はローカルY≒ワールド上方向・ローカルZ≒ワールド前後方向のため、
   **左右と高さが消えて前後移動が残っていた**（Dive Roll で前方へ 3.25m 移動し画面外へ、腰の高さは 0.9〜1.05m に固定）。
   さらにFカーブ削除後のプロパティに最終フレームの値が残り、水平位置が原点からずれていた。
   ver5 では各キーフレームの移動量をワールドの向きに直して水平成分だけを0にする方式に変更し、高さが元と一致すること、
   水平位置がレスト位置(原点付近)に固定されることを Dive Roll / Running / Crawling で確認した。
   仕様（水平移動を除く）は変えておらず、実装の修正。※過去のデータセット（ver4 で生成）が同じ影響を受けていたかは未確認。
2. **フレーム数**: モーション適用後の実フレーム数は `motion_list.csv` の値 +1（例: Running 76 → 1〜77）。
   合計 2865 フレーム → 1アバターあたり **34,380 枚**。fps は 30。
3. **テクスチャ切れ**: base_model.blend の服・目などのテクスチャ6枚が相対パスで見つからず、服が単色ピンクで
   レンダリングされる。さらに `apply_motion.py` は .blend を `output/` にコピーするため相対パスは必ず切れる。
   アバター側でテクスチャをパックしてもらう前提とし、`check` で検出するようにした（手順書 手順2・5）。
4. **アーマチュア名**: base_model は `Human.rig`。ver5 は名前ではなくシーン内の唯一のアーマチュアを使う。
5. **avatars.csv の追加**: README の性別・体格・服装は README を直接編集すると再生成で消えるため、
   `motion_apply/avatars.csv` に手入力し、`readme` で反映する方式にした。
6. **split に exclude を追加**: 破綻したモーションを外すとき、行を削除すると「割り当てのないモーション」と区別できないため。
7. **結合CSVの image_path 列**: 画像は `<ROOT>/<avatar>_<motion>/` に分かれて置かれるため、結合CSVに `<ROOT>` からの
   相対パス列を追加し、COCO JSON の `file_name`・npz の `image_path` にはこれを使う（列が無い旧データでは従来どおり）。
8. **検査スクリプトの追加項目**: bbox が画像端に接するフレーム率（体が切れている可能性）を追加。
9. **出力のリダイレクト**: cp932 環境で絵文字の print が失敗するため、新規スクリプトは stdout の errors=replace を設定。
   既存の `apply_motion.py` をリダイレクトして実行する場合は `PYTHONUTF8=1` が必要（手順書に記載）。
10. **試験結果（テスト用シーン）**: base_model の Crawling・Dive Roll に、StanToRoll.blend と同じ配置のカメラ12台・背景板・
    床・ライトを付けたテスト用 .blend（スクラッチ領域に作成、リポジトリ外）で全工程を実行した。
    レンダリング 0.34〜0.40 秒/枚（初回カメラはシェーダーコンパイルで +15秒程度）、JPEG 約68KB/枚。
    → 見積もり更新: **約3.5時間・約2.3GB / アバター**。

## 結果

2026-10-26 実施（アバター base_model 1体、出力 `D:/judo_dataset/judo_v1/`）。

- レンダリング: 16:07〜22:31（約6.4時間、0.67秒/枚）。全24モーション完了、エラー0件
- 件数: 34,380 枚（train 24,444 / val 4,800 / test 5,136）。設計時見積もり 34,092 枚より288枚（24フレーム分）多い
  （各モーションは「フレーム数×12」で一致しており欠けはない。設計時の集計とのずれの原因は未確認）
- 容量: 約18GB（JPEG 約0.5MB/枚）。試験時の約68KB/枚より大きいのは、柔道場の背景画像で画面全体の情報量が増えたため
- 検査（`inspection/summary.md`）: 完了条件の自動検査5項目はすべて ✅
  - visibility 0/1/2 = 21.2% / 1.3% / 77.5%（既存テストデータ 35.2% / 0.9% / 63.8%）
  - キーポイント画面外率 0.48%、bbox が画像端に接するフレーム 5.66%。
    Edge Slip（51.6%）・Jumping Down（29.1%）・Fall Flat（23.5%）は体が画面から切れやすい
- 未確認: 抜き取り画像 `inspection/samples/`（72枚）の目視確認

## 改訂履歴

- 2026-10-20 初版
- 2026-10-21 確認事項への回答を反映: JPEG出力・外付けSSD(D:)へ出力、カメラは既存と同じ、分割はモーション単位で
  ユーザー指定(`judo_split.csv`)、アバターは後で追加しレンダリング前に README へ記録、npz はワールド座標のまま、
  Hips水平移動の除去は現状どおり、既存データとは混合しない。`cameras.json` の出力案を削除。
- 2026-10-21 出力先 `D:/judo_dataset/judo_v1/` を確定。`motion_apply/judo_split.csv` の雛形を作成。
- 2026-10-21 作成手順書 `docs/procedure/generate_dataset_manual.md` を追加。`run_judo_dataset.py` のサブコマンド
  (setup / readme / render)と試験レンダリング用の範囲指定オプションを定義。
- 2026-10-23 カメラ・背景はユーザーがアバター .blend に設置する方針に変更。`setup_capture_scene.py` と `setup` を削除し、
  シーン検査 `check` を追加。ver5 はアーマチュアを名前でなく唯一のものとして探す。
- 2026-10-23 実装（③）。実施メモ 1〜10 を追記。見積もりを実測値に更新
- 2026-10-27 本番生成の結果を追記
