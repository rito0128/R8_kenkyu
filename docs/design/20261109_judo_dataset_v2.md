# 設計書: 柔道着アバター3体を加えた柔道データセット（judo_v2 / judo_v2_post）

- ステータス: Done（2026-11-11）
- 作成日: 2026-11-09
- 承認日: 2026-11-09
- 関連: [20261020_judo_dataset.md](20261020_judo_dataset.md)（judo_v1）、[20261027_dataset_postprocess.md](20261027_dataset_postprocess.md)（画像加工）、
  手順書 [generate_dataset_manual.md](../procedure/generate_dataset_manual.md)

## 1. 背景と目的

- judo_v1 はアバターが base_model（Tシャツ＋ジーンズ、標準体形）の1体だけで、学会で指摘された「アバターが少ない」課題が残っている。
- 柔道着（白、黒帯）を着せ、体形を変えたアバター（標準・筋肉質・太め）を3体用意した。
- これらを judo_v1 と同じモーション・カメラ・背景でレンダリングし、judo_v1 の base_model と合わせた4体のデータセットを作る。
  前回の追加学習は judo_v1_post（画像加工済み）を使ったので、同じ加工をかけた **judo_v2_post** を学習リポジトリに渡し、追加学習の続きに使う。

## 2. スコープ

- やること:
  - 白の柔道着の3体の .blend をモーション適用できる形（テクスチャをパック）で `motion_apply/` に置く
  - モーション適用（手順3）・目視確認用の試験レンダリング（手順4・7）・本番レンダリング（手順8）
  - judo_v1 の base_model の画像・マスク・加工済み画像を judo_v2 系にコピーして再利用する
  - 結合・変換・検査・README（手順9・10・6）を judo_v2 に対して行う
  - 画像加工（手順12: マスク → 加工 → 結合・変換・検査・README）を行い judo_v2_post を作る
  - 学習リポジトリへ渡すファイルの一覧（手順11）を結果に記す
- やらないこと:
  - **学習そのもの**（学習リポジトリで行う。このリポジトリからは学習リポジトリを読み書きしない）
  - 青の柔道着の3体（`*_judogi_blue.blend`）のレンダリング（ファイルは `generate_dataset/blender_file/` に残す）
  - モーションの追加・分割（`judo_split.csv`）の変更。judo_v1 と同じ24モーション・同じ分割を使う
  - スクリプトの改修（既存の `apply_motion.py`・`run_judo_dataset.py`・`my_scripts/` をそのまま使う）
  - judo_v1 で見つからなかったテクスチャ（4章）の修復

## 3. 成果物

| 成果物 | パス | 形式 | 受け渡し先 |
|---|---|---|---|
| アバターの .blend（テクスチャをパックしたもの）3体 | `motion_apply/base_model{,_2,_3}_judogi_white.blend` | .blend | なし |
| モーション適用済み .blend | `motion_apply/output/<avatar>_<motion>.blend`（4体 × 24） | .blend | なし |
| データセット judo_v2（加工前） | `D:/judo_dataset/judo_v2/` | judo_v1 と同じ | なし（加工の元データ） |
| マスク | `D:/judo_dataset/judo_v2_mask/` | PNG | なし |
| **データセット judo_v2_post（加工済み）** | `D:/judo_dataset/judo_v2_post/` | judo_v1_post と同じ | **学習リポジトリ** |
| avatars.csv への3体の追記 | `motion_apply/avatars.csv` | CSV | なし（README に反映） |
| 結果の記録 | この設計書の「結果」、手順書の実測値 | Markdown | なし |

## 4. 現状の把握

2026-11-09 に確認した事実。

- **アバター**（`generate_dataset/blender_file/`、前の作業で作成）:

  | .blend | 体形（MPFB） | 服 |
  |---|---|---|
  | `base_model_judogi_white` | 標準（muscle 0.5, weight 0.5） | 柔道着 白、黒帯 |
  | `base_model_2_judogi_white` | 筋肉質（muscle 1.0, weight 1.0） | 同上 |
  | `base_model_3_judogi_white` | 太め（muscle 0.3, weight 1.0, proportions 0.0） | 同上 |

  - 形は Tシャツ＋ジーンズのメッシュのまま（半袖・襟なし）で、テクスチャだけ柔道着の色。帯はテクスチャに描いたもの（結び目なし）。
  - 撮影条件（ライト3灯・World・カメラ12台・`Background`・`ShadowCatcher`・EEVEE 64サンプル・AgX）は
    judo_v1 の `motion_apply/base_model.blend` と同じ値であることを確認した。
  - テクスチャは **.blend からの相対パス（`//`）で、パックされていない**。`apply_motion.py` は .blend を `motion_apply/output/` に
    コピーするので、このままでは見つからなくなる（手順書 2章）。
- **judo_v1 で見つからないテクスチャ**: `run_judo_dataset.py check` は judo_v1 の 24 ファイルすべてで NG を出す。
  原因は `base_model_texture.png`（どこにもつながっていないノード）、`eyebrow001.png`（眉, `C:\MakeHuman\...`）、
  `male_casualsuit06_normal.png`（服のノーマルマップ）が見つからないこと。**judo_v1 はこの状態でレンダリングされている。**
  道着の .blend でも同じ3つ（＋使われていない `male_casualsuit06_diffuse.png.001`）が見つからない。元のファイルが手元に無いので、
  パックしても直らない。
- **モーション適用**: `apply_motion.py` は `motion_apply/*.blend` をすべて処理する（`motion_apply/base_model.blend` も対象になり、
  `output/base_model_*.blend` は同じ内容で作り直される）。出力は C: の `motion_apply/output/`。
- **レンダリング・マスク・加工の再開**: `render` と `mask` は出力先の `<blend名>/_done.json`、`postprocess_dataset.py` は
  `<blend名>/_post_done.json` があるモーションをスキップする。加工の乱数は「シード＋画像名」で決まるので、同じ設定なら
  judo_v1_post の base_model の画像と同じものになる（[20261027](20261027_dataset_postprocess.md) の結果で再現性を確認済み）。
- **README**: `run_judo_dataset.py readme` は `motion_apply/*.blend` をアバター一覧として書く。`avatars.csv` は現在 base_model の1行。
- **空き容量**: D: 1.7TB、C: 27GB（2026-11-09）。
- judo_v1 の実績（1体あたり）: レンダリング 34,380枚・約6.4時間・約18GB、マスク 約2.5時間・約17GB、加工 約1.25時間・約18GB。

## 5. 設計

### 5.1 全体の流れ

```
generate_dataset/blender_file/base_model{,_2,_3}_judogi_white.blend（3体）
   │ ① テクスチャをパックして motion_apply/ に保存（ファイル名 = アバター名）
   ▼
motion_apply/{base_model, 3体}.blend ──② apply_motion.py──▶ motion_apply/output/<avatar>_<motion>.blend（4体 × 24）
   │ ③ 試験レンダリング（目視確認: 床の突き抜け・ねじれ・帯の位置）
   │ ④ judo_v1 / judo_v1_mask / judo_v1_post の base_model_* フォルダを judo_v2 / _mask / _post にコピー
   ▼
⑤ render --out D:/judo_dataset/judo_v2（コピー済みの base_model はスキップされ、3体だけ描く）
   ▼
⑥ build → json → npz → inspect → readme（judo_v2、加工前）
   ▼
⑦ mask --src judo_v2（3体だけ描く）→ postprocess_dataset --src judo_v2（3体だけ加工）
   ▼
⑧ build → json → npz → inspect → readme（judo_v2_post）→ 学習リポジトリへ
```

### 5.2 各コンポーネント

- **① パックして配置**（一時スクリプト `.tmp/pack_avatar.py`、Blender 内で実行）: 道着の .blend を開き、`bpy.ops.file.pack_all()` で
  見つかる画像をすべて埋め込み、`motion_apply/<同じファイル名>.blend` に保存する。見つからない画像（4章）は judo_v1 と同じく未解決のまま。
  リポジトリのスクリプトは変更しない。
- **②・③・⑤・⑥・⑦・⑧**: 既存の手順書どおり（手順3・7・8・9・10・6・12）。コマンドは7章。
- **④ judo_v1 系のコピー**: 次の 24 フォルダずつ（完了マーカーを含む）をそのままコピーする。
  - `judo_v1/base_model_*/` → `judo_v2/`（画像・CSV・`_done.json`）
  - `judo_v1_mask/base_model_*/` → `judo_v2_mask/`（マスク・`_done.json`）
  - `judo_v1_post/base_model_*/` → `judo_v2_post/`（加工済み画像・CSV・`_done.json`・`_postprocess_params.csv`・`_post_done.json`）

  完了マーカーがあるので⑤⑦でスキップされ、base_model を描き直さずに済む。加工は既定の設定（シード 0・強さ 0.6・ライトラップ 0.35）で
  judo_v1_post と同じなので、コピーした画像とその場で加工した画像は一致する（完了条件で抜き取り確認）。

### 5.3 データ仕様

- judo_v1 / judo_v1_post と同じ（19点、CSV列、JPEG 1000×1000、COCO JSON・npz の形式、画像パスはルートからの相対パス）。
- アバター名 = .blend 名（`base_model_judogi_white` など）。CSV の `avatar` 列・フォルダ名・画像名に入る。
- 分割は `motion_apply/judo_split.csv`（モーション単位）をすべてのアバターで共通に使う。
  → val/test のモーションは、どのアバターでも学習に入らない。
- `avatars.csv` に3行を追記する（README に載る）:

  | avatar | sex | body | clothing | added | note |
  |---|---|---|---|---|---|
  | base_model_judogi_white | men | normal | judogi_white | 2026/11/09 | 黒帯（テクスチャ）。形はTシャツ＋ズボン |
  | base_model_2_judogi_white | men | muscular | judogi_white | 2026/11/09 | MPFB muscle 1.0 / weight 1.0 |
  | base_model_3_judogi_white | men | heavy | judogi_white | 2026/11/09 | MPFB muscle 0.3 / weight 1.0 / proportions 0.0 |

### 5.4 設定値

| 項目 | 値 | 理由 |
|---|---|---|
| 出力ルート | `D:/judo_dataset/judo_v2/`・`judo_v2_mask/`・`judo_v2_post/` | judo_v1 系を変えずに残す |
| アバター | base_model（judo_v1 からコピー）＋白の柔道着3体 | 確認したいこと 1・2 の回答 |
| モーション・分割 | judo_v1 と同じ（24モーション、`judo_split.csv`） | 前回の学習と評価条件をそろえる |
| カメラ・背景・ライト・解像度・JPEG品質 | judo_v1 と同じ（.blend の設定・ver5 の既定値） | 違いをアバター（服・体形）だけにする |
| 画像加工 | judo_v1_post と同じ（既定値: シード 0・強さ 0.6・ライトラップ 0.35・B-1 あり） | 前回の学習データと同じ加工にする |
| テクスチャ | 見つかるものをパック。見つからないものは judo_v1 と同じく未解決 | 元ファイルが無く直せない。judo_v1 と条件がそろう |

## 6. 見積もり

judo_v1 の実測（1体あたり）を基にする。新しく描くのは3体。

| 工程 | 時間 | 容量 |
|---|---|---|
| ① パック・配置 | 数分 | C: 約0.1GB |
| ② モーション適用（4体 × 24 = 96） | 約12分 | C: 約2〜3GB |
| ③ 試験レンダリング | 約15分 | 少量 |
| ④ judo_v1 系のコピー（18 + 17 + 18GB） | 約30分 | D: 約53GB |
| ⑤ 本番レンダリング（3体 × 34,380枚 = 103,140枚） | **約19時間**（0.67秒/枚） | D: 約54GB |
| ⑥ 結合・変換・検査（judo_v2） | 約10分 | 少量 |
| ⑦ マスク（3体）＋ 加工（3体） | **約7.5時間 ＋ 約4時間** | D: 約51GB ＋ 約54GB |
| ⑧ 結合・変換・検査（judo_v2_post） | 約10分 | 少量 |

- 合計: 約31時間（うち無人で回す本番処理 約30時間）。D: は 約212GB 増（空き 1.7TB）。C: は 約3GB 増（空き 27GB）。
- 件数: 4体 × 34,380 = **137,520枚**（新しい3体 103,140枚 ＋ base_model 34,380枚）。

## 7. 作業手順

1. **パックして配置**: 白の3体を `motion_apply/` に置く（①）。1体開き直して、道着のテクスチャがパックされていることを確認
2. **avatars.csv に3行を追記**（5.3）
3. **モーション適用**: `python motion_apply/apply_motion.py --motion-dir motion_judodataset`（「成功 96 / 96」を確認）
4. **シーン検査**: `python generate_dataset/run_judo_dataset.py check`。見つからない画像が4章の既知のものだけであることを確認
5. **試験レンダリング**（手順4・7の代わり）: 3体 × 床付近・回転系のモーション（Crawling, Dive Roll, Fall Flat, Start Plank）×
   Camera1・4 × 中央付近の数フレームを `D:/judo_dataset/judo_v2_test/` に描き、一覧画像で次を確認する
   - 体が床を大きく突き抜けていない／腕・脚がねじれていない（体形を変えたため）
   - 帯が腰の位置に出ている／服がピンク色になっていない
   - 1枚あたりの時間が judo_v1 と同程度

   確認後 `judo_v2_test/` は削除する
6. **judo_v1 系のコピー**（④）
7. **README**: `python generate_dataset/run_judo_dataset.py readme --out D:/judo_dataset/judo_v2`
8. **本番レンダリング以降を通しで実行**（バックグラウンド、`.tmp/run_v2.sh`）:
   1. `run_judo_dataset.py render --out D:/judo_dataset/judo_v2`
   2. judo_v2 に対して `build_judo_dataset.py` → `convert_csv_to_json.py` → `convert_csv_to_npz.py` → `inspect_judo_dataset.py` → `readme`
   3. `run_judo_dataset.py mask --src D:/judo_dataset/judo_v2` → `postprocess_dataset.py --src D:/judo_dataset/judo_v2`
   4. judo_v2_post に対して build → json → npz → inspect → readme
9. **確認**: 完了条件を確かめ、結果をこの設計書と手順書（実測値）に記入。受け渡すファイルの一覧を報告

## 8. 完了条件

- [x] `motion_apply/` の3体で、道着のテクスチャがパックされている
- [x] モーション適用が 96 / 96 成功（4体 × 24）
- [x] シーン検査で、見つからない画像が4章の既知のものだけ
- [x] 試験レンダリングの目視で、床の突き抜け・ねじれ・ピンク色の服が無く、帯が腰に出ている
- [x] judo_v2: 4体 × 24モーションすべてに `_done.json` があり、`inspect_judo_dataset.py` の自動検査5項目がすべて ✅
- [x] judo_v2_post: 同じく自動検査5項目がすべて ✅、COCO JSON・npz が judo_v2 と同一
- [x] 件数: 137,520枚（train / val / test の内訳を結果に記入）
- [x] コピーした base_model の加工済み画像が、同じ設定で加工し直した画像と一致する（数枚の抜き取り）
- [x] README（judo_v2・judo_v2_post）のアバター一覧に4体が載り、件数欄が埋まっている

## 9. リスクと対策

| リスク | 対策 |
|---|---|
| 体形を変えたアバター（筋肉質・太め）でリターゲットが破綻し、床を突き抜けたり腕が体にめり込んだりする | 手順5の試験レンダリングで確認。破綻したら設計書に記録し、相談（アバター除外か、モーションの exclude か） |
| 太めの体で腕と胴が重なり、visibility の判定が judo_v1 と変わる | 検査の visibility 0/1/2 の割合をアバター別に比べて結果に書く |
| 約30時間の連続処理中に停止（スリープ・SSD の切断） | スリープを無効にする。途中で止まっても再実行で続きから（完了済みはスキップ） |
| コピーした base_model と新しく描いた3体で条件が食い違う（.blend の変更など） | 撮影条件の一致は確認済み（4章）。加工はコピー分と同じ設定で、抜き取りで一致を確認 |
| 道着の形が Tシャツのまま（半袖・襟なし）で、実写の柔道着との差が残る | 本データの限界として avatars.csv の note と結果に書く |
| ノーマルマップ・眉のテクスチャが見つからない状態でのレンダリング | judo_v1 と同じ条件なので比較は保たれる。修復は範囲外（必要なら別途） |

## 10. 確認したいこと

すべて回答済み（2026-11-09）:

1. judo_v1 の base_model を含めるか → **含める**（judo_v1 系からコピー）
2. 描くアバター → **白の3体だけ**
3. 画像加工 → **行う**（前回の追加学習は judo_v1_post を使った）。学習リポジトリには judo_v2_post を渡す
4. avatars.csv の記入内容 → **5.3 の表のとおり**

## 実施メモ

1. **パック**（2026-11-09）: 3体とも、見つかる画像7つ（道着のテクスチャ・肌・目・髪・AO・背景 EXR など）をパック。
   見つからない4つ（4章の3つ＋使われていない `male_casualsuit06_diffuse.png.001`）は未解決のまま。背景の EXR は judo_v1 では
   絶対パス参照だったが、今回はパックされた（同じ画像）
2. **モーション適用**: 成功 96 / 96。シーン検査は 96 ファイルすべて NG だが、理由は judo_v1 と同じ既知の3画像だけ
   （カメラ 12/12・`Background` あり・アクションあり）
3. **試験レンダリング**: 3体 × Crawling / Dive Roll / Fall Flat / Start Plank × Camera1・4 × 2フレーム（48枚）。
   床の突き抜け・ねじれ・ピンク色の服は無く、帯は腰に出ていた。速度は 2台目のカメラで 0.70秒/枚（judo_v1 は 0.67）。
   確認後 `judo_v2_test/` は削除
4. **judo_v1 系のコピー**: judo_v2（約7分）・judo_v2_mask（約8分）は完了マーカー 24 個・画像 34,380 枚を確認。
   本番レンダリングは judo_v2 のコピー完了後に開始し、base_model の24モーションがスキップされることをログで確認
5. **本番**: 2026-11-09 15:45 に `.tmp/run_v2.sh`（レンダリング → judo_v2 の結合・変換・検査・README → マスク → 加工 →
   judo_v2_post の結合・変換・検査・README）をバックグラウンドで開始

## 結果

2026-11-10 22:45 に全工程が完了（本番開始から 約31時間、途中停止なし）。完了条件はすべて満たした。

### 所要時間（新しい3体。完了マーカーの更新時刻から算出）

| 工程 | 時刻 | 所要時間 | 見積もり | 1枚あたり |
|---|---|---|---|---|
| 本番レンダリング（103,140枚） | 11/09 15:45 → 11/10 11:08 | 約19.4時間 | 19時間 | 0.68秒 |
| judo_v2 の結合・変換・検査・README | 11:08 → 11:10 | 約2分 | 10分 | - |
| マスク | 11:10 → 18:51 | 約7.7時間 | 7.5時間 | 0.27秒 |
| 加工 | 18:51 → 22:43 | 約3.9時間 | 4時間 | 0.14秒 |
| judo_v2_post の結合・変換・検査・README | 22:43 → 22:45 | 約2分 | 10分 | - |

### 容量（D:、`du -sh`）

| フォルダ | 容量 |
|---|---|
| judo_v2 | 69GB |
| judo_v2_mask | 68GB |
| judo_v2_post | 69GB |
| 合計 | 206GB（見積もり 約212GB。D: の空きは 1,579GB） |

### 件数

| 分割 | 枚数 |
|---|---|
| train | 97,776 |
| val | 19,200 |
| test | 20,544 |
| 合計 | **137,520**（4体 × 24モーション × 12カメラ） |

### 検査

- judo_v2・judo_v2_post とも、96 / 96 モーションに完了マーカーがあり、自動検査5項目がすべて ✅
- judo_v2_post の COCO JSON 3つ・npz 3つは judo_v2 とハッシュが一致
- コピーした base_model の加工済み画像の再現: `base_model_Crawling` を同じ設定（seed 0）で `.tmp/v2_recheck` に加工し直し、
  660枚すべてがバイト単位で一致（`_postprocess_params.csv`・アノテーション CSV も一致。`_post_done.json` は処理日時のみ異なる）
- README（judo_v2・judo_v2_post）のアバター一覧に4体が載り、件数欄は 137,520
- 画面外・見切れ: キーポイント画面外率 0.47%、bbox が画像端に接するフレーム率 5.73%。多いのは Edge Slip（約51%）・
  Jumping Down（約29%）・Fall Flat（23〜27%）で、judo_v1 と同じ傾向（アバター間の差は小さい）

### visibility の割合（アバター別、judo_v2_post）

| アバター | 0（見えない・画面外） | 1（一部遮蔽） | 2（見える） |
|---|---|---|---|
| base_model | 21.2% | 1.3% | 77.5% |
| base_model_judogi_white | 21.2% | 1.3% | 77.5% |
| base_model_2_judogi_white（筋肉質） | 26.9% | 1.3% | 71.8% |
| base_model_3_judogi_white（太め） | 26.6% | 1.4% | 72.1% |
| 全体 | 24.0% | 1.3% | 74.7% |

- base_model と base_model_judogi_white は体形が同じ（テクスチャだけ違う）ので一致する
- 体の厚い2体は、腕や脚が胴に隠れる判定が増え、「見えない」が 約5ポイント多い（リスク表の想定どおり）。
  既存テストデータ（motion_00x_test）は 35.2% / 0.9% / 63.8%

### 限界

- 道着の形は Tシャツ＋ズボンのまま（半袖・襟なし）。白と帯はテクスチャで表現
- ノーマルマップ・眉のテクスチャが見つからない状態で描画（judo_v1 と同じ条件）

### 学習リポジトリへ渡すもの

`D:/judo_dataset/judo_v2_post/` 一式:

- `README.md`（アバター・分割・加工の説明）
- `<avatar>_<motion>/`（96フォルダ。加工済み JPEG と、モーションごとの 2D/3D アノテーション CSV・`_postprocess_params.csv`）
- `{train,val,test}_coco.json`、`{train,val,test}.npz`
- `{train,val,test}_{2d,3d}_annotation.csv`
- `postprocess.json`（加工の設定）、`postprocess_params.csv`（1枚ごとの加工パラメータ）
- `inspection/`（検査結果・抜き取り画像）

## 改訂履歴

- 2026-11-09 初版
- 2026-11-09 確認事項への回答を反映: judo_v1 の base_model を含める（画像・マスク・加工済み画像をコピーして再利用）、白の3体だけ描く、
  画像加工も行い judo_v2_post を受け渡す、avatars.csv は案のとおり。見積もり（約31時間・137,520枚）と手順・完了条件を更新
- 2026-11-11 結果を記入（所要時間・件数・検査・アバター別 visibility・受け渡し物）。ステータスを Done に
