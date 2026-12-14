#!/bin/bash
# 【試験】A-1（HDRI照明）・B-2（色合わせ）・B-1（劣化の再現）のサンプル画像を作る（B のみの版も）
# 対象: 4モーション × 4カメラ（Camera1,4,7,10）× 中央の1フレーム。現行版は judo_v1 から同じ画像をコピーする
set -e
cd "$(dirname "$0")/../../../.."   # R8_kenkyu
export PYTHONUTF8=1
B="/c/Program Files/Blender Foundation/Blender 4.5/blender.exe"
T=generate_dataset/blender_file/realism_trial
OUT=$T/samples
JUDO=D:/judo_dataset/judo_v1
CAMS=Camera1,Camera4,Camera7,Camera10
MOTIONS="Crawling Standing_Up Dive_Roll Fall_Flat"

rm -rf "$OUT"
mkdir -p "$OUT/baseline"
for m in $MOTIONS; do
  stem=base_model_$m
  # 中央のフレーム（judo_v1 の完了マーカーのフレーム範囲から）
  f=$(python -c "import json;d=json.load(open('$JUDO/$stem/_done.json'));print((d['frame_start']+d['frame_end'])//2)")
  ff=$(printf "%04d" $f)
  for c in ${CAMS//,/ }; do cp "$JUDO/$stem/${stem}_${c}_${ff}.jpg" "$OUT/baseline/"; done
  "$B" -b motion_apply/output/$stem.blend --python-exit-code 1 -P $T/scripts/render_hdri_trial.py -- \
    --out $OUT --hdri $T/hdri/dojo_pano.exr --cameras $CAMS --frames $f-$f --mask | grep -E "🌐|🖼|Error"
done
python $T/scripts/postprocess.py --root $OUT
python $T/scripts/postprocess.py --root $OUT --src baseline   # 現行画像に B-2・B-1 だけ
python $T/scripts/contact_sheet.py --root $OUT --set a
python $T/scripts/contact_sheet.py --root $OUT --set b
