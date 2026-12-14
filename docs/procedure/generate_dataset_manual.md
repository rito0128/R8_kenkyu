# 手順書: 柔道データセット（judo_v1）の作成

柔道特化データセット `judo_v1` を作る手順。設計の背景・判断理由は
[設計書](../design/20261020_judo_dataset.md) を参照。この手順書は「何をどの順に実行するか」だけを書く。

> スクリプトは 2026-10-23 に実装済み。コマンド・引数を変えたらこの手順書も更新すること。

## 0. 全体像

| 手順 | 内容 | スクリプト | 種別 | 所要時間の目安 |
|---|---|---|---|---|
| 1 | 分割の割り当てを記入 | `motion_apply/judo_split.csv`（手作業） | 手作業 | — |
| 2 | アバターを準備・配置（カメラ・背景を設置、テクスチャをパック） | `motion_apply/*.blend`（手作業） | 手作業 | — |
| 3 | モーション適用 | `motion_apply/apply_motion.py` | スクリプト | 約3分/アバター |
| 4 | リターゲット結果の目視確認 | Blender GUI | — | 15分 |
| 5 | シーン検査 | `generate_dataset/run_judo_dataset.py check` | スクリプト | 1分未満 |
| 6 | README作成（アバター記録） | `generate_dataset/run_judo_dataset.py readme` + `motion_apply/avatars.csv`（手入力） | スクリプト+手作業 | 数分 |
| 7 | 試験レンダリング | `generate_dataset/run_judo_dataset.py render`（範囲指定） | スクリプト | 数分 |
| 8 | 本番レンダリング | `generate_dataset/run_judo_dataset.py render` | スクリプト | 約6.5時間/アバター |
| 9 | 結合・分割・変換 | `generate_dataset/my_scripts/build_judo_dataset.py` 他 | スクリプト | 数分 |
| 10 | 検査 | `generate_dataset/my_scripts/inspect_judo_dataset.py` | スクリプト | 数分 |
| 11 | 学習リポジトリへの受け渡し | — | 手作業 | — |
| 12 | 画像加工（任意） | `run_judo_dataset.py mask` → `my_scripts/postprocess_dataset.py` → 手順9・10・6 | スクリプト | 約3〜4時間/アバター |

コマンドはすべてリポジトリのルート `C:\Users\sinki\R8_kenkyu` で実行する。
出力をファイルにリダイレクトする場合（`> log.txt`）は、絵文字で文字コードエラーにならないよう
環境変数 `PYTHONUTF8=1` を付けて実行する（PowerShell なら先に `$env:PYTHONUTF8=1` を実行）。

## 前提

- Blender 4.5: `C:\Program Files\Blender Foundation\Blender 4.5\blender.exe`
- Python（Blender外で使うスクリプト用）: `pandas`, `numpy`, `opencv-python` が入っていること
- 外付けSSD（Crucial X9）が **D:** として接続されていること。出力ルートは `D:/judo_dataset/judo_v1/`（以下 `<ROOT>`）
- 空き容量: D: に 1アバターあたり約18GB（JPEG 約0.5MB/枚 × 約34,000枚）、C: に中間 .blend 用 約250MB/アバター。
  手順12（画像加工）も行う場合は、さらにマスク 約17GB・加工済み 約18GB（judo_v1 での実測、2026-10-27）

接続とドライブ文字の確認:

```bash
ls D:/
```

## 1. 分割の割り当てを記入

`motion_apply/judo_split.csv` の `split` 列に `train` / `val` / `test` / `exclude` のいずれかを記入する。

- 1モーション = 1行。空欄・その他の値があると手順9でエラーになる。行は削除しないこと（削除すると「割り当てのないモーション」としてエラー）。
- データセットから外したいモーションは `exclude` と書く（レンダリングはされるが、結合・変換の対象から外れる）。
- `motion` 列は FBX ファイル名（拡張子なし）なので書き換えない。`frames` 列は参考値で処理には使わない
  （実際のフレーム数は各モーション +1。例: Running は 77 フレーム）。
- 全アバターで同じ割り当てを使う。

## 2. アバターを配置

モーションを適用するアバターの .blend を `motion_apply/` 直下に置く。`motion_apply/*.blend` がすべて対象になる。

- 現在は `base_model.blend` の1体（カメラ・背景はまだ設置されていない）。
- 各アバターの .blend に、次をあらかじめ設置しておく。モーション適用時に .blend ごと複製されるので、
  全モーションのファイルに引き継がれる。
  - カメラ `Camera1`〜`Camera12`（名前は完全一致。既存と同じ配置: 半径約3.44m・高さ0.88m・30°間隔・焦点距離50mm）
  - 背景板 `Background`（画像テクスチャを貼った平面。レンダリング時にカメラに合わせて自動で回転する）
  - ライト（必要なら床も）
- **テクスチャ画像を .blend に埋め込む**（Blender の「ファイル > 外部データ > リソースをパック」）か、絶対パスにする。
  モーション適用時に .blend が `motion_apply/output/` にコピーされるため、相対パス（`//..\...`）のテクスチャは見つからなくなり、
  服がピンク色などでレンダリングされる。手順5の `check` で検出できる。
- **背景画像と影の床の設定**（背景板を置いた後に実行。ライトや World を変えたときも再実行）:
  ```bash
  "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" -b motion_apply/base_model.blend --python-exit-code 1 -P generate_dataset/setup_dojo_background.py -- --image generate_dataset/blender_file/background/dojo_eye0883.exr --plane Plane
  ```
  背景板を `Background` に改名して背景画像（EXR）を貼り、影だけが映る透明な床 `ShadowCatcher` を追加して保存する。
  背景画像は撮影カメラの高さ（0.883m）から見た透視で作ってあり、背景板と向かい合うカメラ（自動判定）を基準に、
  レンダリング時に各カメラへ回される。背景画像を作り直すときは `generate_dataset/make_dojo_background.py` を使う。
- アバターは Mixamo 命名（`mixamorig:Hips` など）のアーマチュアを1つだけ持つこと。名前は何でもよい（`Human.rig` のままで可）。
- 解像度はレンダリング時に 1000×1000 に設定されるので、.blend 側の設定は問わない。
- .blend のファイル名がアバター名として、出力ファイル名・CSVの `avatar` 列に使われる。後から変えないこと。
- 対象にしたくない .blend は `motion_apply/` 直下に置かない（`.blend1` は対象外なので残してよい）。

## 3. モーション適用

```bash
python motion_apply/apply_motion.py --motion-dir motion_judodataset
```

- 出力: `motion_apply/output/<avatar>_<motion>.blend`（アバター数 × 24 ファイル）
- 確認: 最後に「成功 N / N」と表示され、失敗一覧が空であること
- アバターの .blend を直したときは、もう一度このコマンドを実行する（`output/` の同名ファイルは上書きされる）

```bash
ls motion_apply/output | wc -l
```

## 4. リターゲット結果の目視確認

Blender で `motion_apply/output/` のファイルを開き、タイムラインを再生して確認する。少なくとも次を見る。

- 回転・転倒系: `Dive Roll`, `Falling To Roll`, `Au To Role`, `Run To Flip`, `Fall Flat`
- 床付近の姿勢: `Crawling`, `Administering Cpr`, `Situps`, `Start Plank`

チェック項目: 腕・脚がねじれていない／体が床を大きく突き抜けていない／背骨が不自然に折れていない。
破綻しているモーションは `judo_split.csv` の split を `exclude` にし、設計書の「実施メモ」に記録する。

## 5. シーン検査

モーション適用済みの全 .blend について、レンダリングに必要なオブジェクトが揃っているかを確認する。

```bash
python generate_dataset/run_judo_dataset.py check
```

- ファイルごとに「アーマチュア数・Camera1〜12・`Background`・アクション（フレーム範囲）」が一覧表示され、
  最後に「✅ すべてOK」または「❌ NG n / N ファイル」と出る。
- NG の理由（カメラなし・Backgroundなし・テクスチャ画像が見つからない・ボーンなし 等）が各行の下に出る。
  アバターの .blend（手順2）を直して手順3からやり直す。

## 6. README作成（アバターの記録）— 本番レンダリングの前に必ず行う

```bash
python generate_dataset/run_judo_dataset.py readme --out D:/judo_dataset/judo_v1
```

- `<ROOT>/README.md` が作られ、アバター一覧（.blend名・メッシュ名・マテリアル名）、モーション（実際のフレーム数）と分割、
  キーポイント定義、データ仕様、ファイル構成、件数が自動で記入される。
- 初回実行時に `motion_apply/avatars.csv` が作られる。**性別(sex)・体格(body)・服装(clothing)・備考(note) を記入し、
  もう一度 readme を実行すると README に反映される**（未記入だと実行時に警告が出る）。
- README を直接編集しないこと（再生成で上書きされる。改訂履歴だけは引き継がれる）。
- アバターを追加したときは再実行する。`avatars.csv` に新しいアバターの行が自動で追加されるので記入する。
- 手順9の後にもう一度実行すると、README の「件数」欄に分割ごとの件数が入る。

## 7. 試験レンダリング

本番の前に、1モーション・1カメラ・10フレームだけ出力して動作・速度・容量を確認する。
`--cameras` / `--frames` を付けた実行は「部分実行」として扱われ、完了マーカーは作られない（README が無くても実行できる）。

```bash
python generate_dataset/run_judo_dataset.py render --out D:/judo_dataset/judo_v1_test --only base_model_Running --cameras Camera1 --frames 1-10
```

確認すること:

- `D:/judo_dataset/judo_v1_test/base_model_Running/` に JPEG 10枚と 2D/3D CSV（各10行）がある
- 画像名が `base_model_Running_Camera1_0001.jpg` の形式
- 画像に全身が映り、背景が入っている（床付近の姿勢のモーションでも1回試す。例: `--only base_model_Crawling`）
- 床に寝た姿勢で、体の見えている関節の visibility が 0 になっていない（床がレイを遮っていないか）
- ログの処理時間（1枚あたり）と JPEG 1枚のサイズ → 設計書の「実施メモ」に記録
  （最初のカメラはシェーダーのコンパイルで遅い。2台目以降の秒/枚を見る）

確認が終わったら `D:/judo_dataset/judo_v1_test/` は削除してよい。

## 8. 本番レンダリング

```bash
python generate_dataset/run_judo_dataset.py render --out D:/judo_dataset/judo_v1
```

- 全モーション × 12カメラ。1アバターあたり 34,380枚（2865フレーム × 12）・約6.4時間・約18GB（judo_v1 での実測、2026-10-26）。
  judo_v2 の3体でも 0.68秒/枚・約6.5時間/アバター（2026-11-10、体形を変えたアバターでも速度は同程度）。
- `<ROOT>/README.md` が無いと実行を拒否する（手順6を先に行う）。
- 長時間かかるので、PCのスリープを無効にし、外付けSSDを抜かないこと。
- 画面には各カメラの処理時間だけが出る。Blenderの全ログは `<ROOT>/logs/<avatar>_<motion>.log`。
- **中断した場合**: 同じコマンドを再実行すると、完了マーカー（`_done.json`）のあるモーションはスキップされ、続きから処理される。
- 作り直したいときは `--force`（完了済みも再処理）、特定のモーションだけなら `--only base_model_Crawling,base_model_Dive_Roll`。
- **アバターを追加した場合**: 手順2〜6の後に同じコマンドを実行すると、追加分だけが処理される。
- 終了時に失敗したモーションの一覧が表示される。失敗があれば再実行する。

## 9. 結合・分割・変換

```bash
python generate_dataset/my_scripts/build_judo_dataset.py --root D:/judo_dataset/judo_v1
```

`<ROOT>/{train,val,test}_{2d,3d}_annotation.csv` ができる（`--split` で分割CSVを指定できる。既定は `motion_apply/judo_split.csv`）。
結合CSVには `split` 列と `image_path` 列（`<ROOT>` からの画像の相対パス）が追加される。続けて学習用形式に変換する。

```bash
python generate_dataset/my_scripts/convert_csv_to_json.py --root D:/judo_dataset/judo_v1
```

```bash
python generate_dataset/my_scripts/convert_csv_to_npz.py --root D:/judo_dataset/judo_v1
```

- 出力: `<ROOT>/{train,val,test}_coco.json`（HRNet用）、`<ROOT>/{train,val,test}.npz`（MotionBERT用、3Dはワールド座標）
- `judo_split.csv` に未記入・不正な値・割り当てのないモーションがあるとエラーで止まる。
- 完了マーカーの無い（レンダリング途中の）フォルダがあるとエラーで止まる。手順8を再実行する。
- COCO JSON の `file_name` と npz の `image_path` は `image_path` 列（`<avatar>_<motion>/<画像名>.jpg`）になる。

## 10. 検査

```bash
python generate_dataset/my_scripts/inspect_judo_dataset.py --root D:/judo_dataset/judo_v1
```

`<ROOT>/inspection/` に結果が出る（`summary.md` に完了条件の ✅/❌、件数、visibility の比較、画面外率）。
次を確認し、設計書の「結果」に記入する。README の件数欄は手順6の readme を再実行すると更新される。

- [ ] 各モーションの CSV 行数 = フレーム数 × 12、画像数 = CSV行数
- [ ] 画像名の重複が0件
- [ ] 複数の分割にまたがるモーションが0件
- [ ] COCO JSON・npz の件数が分割ごとの CSV 行数と一致
- [ ] 抜き取り画像（`inspection/samples/`、各モーション3枚）でキーポイントが体の正しい位置に乗っている
- [ ] bbox が画像端に接するフレーム率（体が切れている可能性）が高いモーションが無いか
- [ ] visibility 0/1/2 の割合（既存テストデータとの比較表）

## 11. 学習リポジトリへの受け渡し

`<ROOT>` のうち次を渡す（`inspection/`・`logs/` は不要）。

- `README.md`（手順9の後に readme を再実行して件数を入れたもの）
- `<avatar>_<motion>/` フォルダ（画像）
- `{train,val,test}_coco.json`, `{train,val,test}.npz`
- `{train,val,test}_{2d,3d}_annotation.csv`

既存データセットとは混合せず、柔道データ単独で学習する。

## 12. 画像加工（任意）— 加工済みデータセット `<ROOT>_post` を作る

手順8〜10の済んだ `<ROOT>`（加工前）から、B-2 色合わせ・B-1 劣化の再現をかけた別のデータセットを作る。
画素の位置を変えない加工なので、アノテーションは加工前と同じ。`<ROOT>` 自体は変更しない。
設計は [20261027_dataset_postprocess.md](../design/20261027_dataset_postprocess.md)。

**12-1. アバターのマスクをレンダリング**（B-2 でアバターの範囲に使う）

```bash
python generate_dataset/run_judo_dataset.py mask --src D:/judo_dataset/judo_v1
```

- 出力: `D:/judo_dataset/judo_v1_mask/<avatar>_<motion>/<画像名>.png`（255 = アバター）。`--out` で変更可
- 手順8と同じ .blend・ポーズ・カメラ・フレームで描く。完了済み（`_done.json`）はスキップ、`--force`・`--only` も手順8と同じ
- 所要時間の目安: 0.26秒/枚 × 34,380枚 ≈ 約2.5時間/アバター。容量 約17GB（約0.5MB/枚）（judo_v1 での実測、2026-10-27）。
  judo_v2 の3体では 0.27秒/枚・約2.6時間/アバター（2026-11-10）
- 試験: `--only base_model_Crawling --cameras Camera1,Camera4 --frames 25-30`

**12-2. 画像を加工**

```bash
python generate_dataset/my_scripts/postprocess_dataset.py --src D:/judo_dataset/judo_v1
```

- 出力: `D:/judo_dataset/judo_v1_post/`（加工前と同じフォルダ構成の画像・CSV・完了マーカー、
  `postprocess.json`（設定）、`postprocess_params.csv`（画像ごとの B-1 の強さ））。`--mask`・`--out` で変更可
- `--no-degrade` で B-2 だけ。`--strength`（色合わせ, 既定0.6）・`--wrap`（ライトラップ, 既定0.35）・`--seed`（既定0）
- 乱数はシード＋画像名で決まるので、再実行しても同じ画像になる。完了済みのモーションはスキップ（`--force` で作り直し）
- マスクが欠けているとエラーで止まる（12-1 を先に行う）
- 所要時間の目安: 約1時間15分（8並列で 0.13秒/枚）。容量 約18GB（judo_v1 での実測、2026-10-27）。
  judo_v2 の3体では 0.14秒/枚・約1.3時間/アバター（2026-11-10）
- 一部のアバターをコピーで持ち込んだ場合も、同じ設定なら加工し直した画像とバイト単位で一致する（judo_v2 で確認、2026-11-11）

**12-3. 結合・変換・検査・README**（手順9・10・6 を `_post` に対して行う）

```bash
python generate_dataset/my_scripts/build_judo_dataset.py --root D:/judo_dataset/judo_v1_post
```

```bash
python generate_dataset/my_scripts/convert_csv_to_json.py --root D:/judo_dataset/judo_v1_post
```

```bash
python generate_dataset/my_scripts/convert_csv_to_npz.py --root D:/judo_dataset/judo_v1_post
```

```bash
python generate_dataset/my_scripts/inspect_judo_dataset.py --root D:/judo_dataset/judo_v1_post
```

```bash
python generate_dataset/run_judo_dataset.py readme --out D:/judo_dataset/judo_v1_post
```

- README に「画像加工」の節（加工前のデータセット・加工の種類と範囲・シード）が入る
- 受け渡しは手順11と同じものに加えて `postprocess.json`・`postprocess_params.csv`。マスク（`_mask`）は渡さない

## トラブルシューティング

| 症状 | 原因と対処 |
|---|---|
| 手順3で「.fbx ファイルが見つかりません」 | `--motion-dir motion_judodataset` を付け忘れている |
| 手順3で「Armatureが N 個あります」 | アバターの .blend にアーマチュアが複数ある。1つにする |
| 手順5で Camera や `Background` が「なし」と出る | アバターの .blend にカメラ・背景が無いか、名前が違う。手順2を確認して手順3からやり直す |
| 手順5で「テクスチャ画像が見つからない」／服がピンク色でレンダリングされる | アバターの .blend でテクスチャをパックする（手順2）。手順3からやり直す |
| 手順8で「README.md がありません」 | 手順6を先に行う |
| 手順8で「アーマチュアが N 個あります」 | アバターの .blend にアーマチュアが複数ある。1つにする |
| 手順9で「生成が完了していないフォルダがあります」 | 手順8を再実行する |
| 手順9で「judo_split.csv に無いモーション」 | `judo_split.csv` の行を消していないか確認。外すなら `exclude` を記入 |
| 出力をファイルに保存すると `UnicodeEncodeError` | `PYTHONUTF8=1` を付けて実行する |
| 出力先エラー・書き込み失敗 | 外付けSSDが D: で接続されているか確認 |
| 床に寝た姿勢で visibility がほぼ0 | 床がレイキャストを遮っている可能性。設計書9章のリスク。開発者に相談 |
| 画像の端で体が切れている | カメラ距離が足りない。アバターの .blend でカメラを調整し、手順3からやり直す |
| 途中で止まった | 同じコマンドを再実行（完了済みはスキップ）。原因は `<ROOT>/logs/` のログを見る |
| 手順12-2で「マスクがありません」 | 手順12-1（mask）を先に行う。途中で止まっていたら mask を再実行 |
| 手順12-2で「レンダリングが完了していません」 | 加工前の `<ROOT>` が手順8の途中。手順8を完了させる |

## 改訂履歴

- 2026-10-21 初版（設計書の承認前。スクリプトのコマンド・引数は予定）
- 2026-10-23 カメラ・背景はアバターの .blend に設置する方針に変更。手順5を「撮影シーン組込み」から「シーン検査」に変更
- 2026-10-23 スクリプト実装に合わせて更新（exclude、avatars.csv、テクスチャのパック、所要時間・容量の実測値、トラブル追記）
- 2026-10-26 手順2に背景画像と影の床の設定（setup_dojo_background.py）を追加
- 2026-10-27 手順12「画像加工（任意）」を追加（mask・postprocess_dataset.py）
- 2026-10-30 所要時間・容量を judo_v1 / judo_v1_post の実測値に更新（本番 約6.4時間・18GB、マスク 17GB、加工済み 18GB）
- 2026-11-11 judo_v2（柔道着アバター3体）の実測値を追記（本番 0.68秒/枚、マスク 0.27秒/枚、加工 0.14秒/枚）
