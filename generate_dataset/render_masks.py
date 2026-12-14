"""
アバターのマスク（不透明度）を、generate_anotation_ver5.py と同じポーズ・カメラ・フレームでレンダリングする（Blender内で実行）。
画像加工 B-2（色合わせ, my_scripts/postprocess_dataset.py）でアバターの範囲として使う。

ver5 と同じ処理:
    - シーン内の唯一のアーマチュアを使い、Hips の水平移動を除去する（ポーズを加工前の画像と一致させる）
    - カメラ・フレームの決め方、ファイル名 <blend名>_<カメラ>_<frame:04d>、完了マーカー _done.json
ver5 と違う処理:
    - 背景板 `Background` と影の床 `ShadowCatcher` を隠し、透明背景でアバターだけを描く
    - コンポジターで不透明度（アルファ）だけを取り出し、8bit グレースケール PNG（255 = アバター）で保存
    - 背景板・ライトのカメラ追従、キーポイント・bbox の計算はしない（マスクに影響しないため）
    - 速くするため、ライト・影・GI を切り、EEVEE のサンプル数を下げる（--samples）

使い方（通常は generate_dataset/run_judo_dataset.py mask から呼ばれる）:
    blender -b <avatar>_<motion>.blend --python-exit-code 1 -P generate_dataset/render_masks.py -- \
        --out D:/judo_dataset/judo_v1_mask [--cameras Camera1,Camera4] [--frames 1-10] [--samples 8]

出力:
    <out>/<blend名>/<blend名>_Camera{N}_{frame:04d}.png
    <out>/<blend名>/_done.json   （全カメラ・全フレームを処理したときのみ）
"""
import argparse
import json
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_anotation_ver5 as ver5  # noqa: E402  （main は実行されない）

HIDDEN_OBJECTS = [ver5.BACKGROUND_PLANE_NAME, "ShadowCatcher"]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="render_masks.py")
    parser.add_argument("--out", required=True, help="マスクの出力ルート")
    parser.add_argument("--cameras", default=None, help="処理するカメラをカンマ区切りで指定（既定: Camera1〜12）")
    parser.add_argument("--frames", default=None, help="処理するフレーム範囲 例: 1-10（既定: アクション全体）")
    parser.add_argument("--samples", type=int, default=8, help="EEVEE のサンプル数（輪郭の滑らかさ）")
    return parser.parse_args(argv)


def setup_mask_render(scene, samples):
    for name in HIDDEN_OBJECTS:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = True
    for obj in bpy.data.objects:
        if obj.type == 'LIGHT':
            obj.hide_render = True  # 不透明度だけが要るので照明は不要
    eevee = scene.eevee
    eevee.taa_render_samples = samples
    eevee.use_shadows = False
    eevee.use_raytracing = False
    eevee.use_fast_gi = False
    scene.render.film_transparent = True
    scene.render.resolution_x = ver5.RESOLUTION_X
    scene.render.resolution_y = ver5.RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.use_file_extension = True
    settings = scene.render.image_settings
    settings.file_format = 'PNG'
    settings.color_mode = 'BW'
    settings.color_depth = '8'
    settings.compression = 15  # 高圧縮は保存に時間がかかる（90 で約0.26秒/枚）
    # コンポジター: 不透明度 → 出力（BW で保存すると不透明度がそのまま明るさになる）
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(layers.outputs["Alpha"], composite.inputs["Image"])
    # 表示変換（AgX や Standard の sRGB カーブ）がかかると輪郭の半透明の値が変わるため、Raw で書き出す
    scene.view_settings.view_transform = 'Raw'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.sequencer_colorspace_settings.name = 'sRGB'


def main():
    args = parse_args()
    scene = bpy.context.scene
    blend_stem = os.path.splitext(bpy.path.basename(bpy.context.blend_data.filepath))[0]
    if not blend_stem:
        ver5.fail(".blend ファイルを開いた状態で実行してください")

    camera_names = args.cameras.split(",") if args.cameras else ver5.ALL_CAMERA_NAMES
    armature = ver5.find_armature()
    ver5.validate_scene(armature, camera_names)
    ver5.remove_hips_horizontal_motion(armature)
    action = armature.animation_data.action
    action_range = (int(round(action.frame_range[0])), int(round(action.frame_range[1])))
    start_frame, end_frame = ver5.parse_frame_range(args.frames, action_range)
    is_full_run = camera_names == ver5.ALL_CAMERA_NAMES and (start_frame, end_frame) == action_range

    output_dir = os.path.join(os.path.abspath(args.out), blend_stem)
    os.makedirs(output_dir, exist_ok=True)
    done_path = os.path.join(output_dir, ver5.DONE_MARKER)
    if os.path.exists(done_path):
        os.remove(done_path)  # 作り直すので完了マーカーを先に消す

    setup_mask_render(scene, args.samples)
    print(f"🎭 {blend_stem}: マスク frames {start_frame}-{end_frame}, cameras {len(camera_names)}台, samples {args.samples}")

    t0 = time.time()
    n_images = 0
    for camera_name in camera_names:
        scene.camera = bpy.data.objects[camera_name]
        t_cam = time.time()
        for frame in range(start_frame, end_frame + 1):
            scene.frame_set(frame)
            scene.render.filepath = os.path.join(output_dir, f"{blend_stem}_{camera_name}_{frame:04d}")
            bpy.ops.render.render(write_still=True)
            n_images += 1
        n_frames = end_frame - start_frame + 1
        elapsed = time.time() - t_cam
        print(f"  📷 {camera_name}: {n_frames} 枚, {elapsed:.1f} 秒 ({elapsed / n_frames:.2f} 秒/枚)")

    elapsed = time.time() - t0
    if is_full_run:
        with open(done_path, "w", encoding="utf-8") as f:
            json.dump({
                "blend": blend_stem, "frame_start": start_frame, "frame_end": end_frame,
                "cameras": camera_names, "images": n_images, "samples": args.samples,
                "seconds": round(elapsed, 1), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, ensure_ascii=False, indent=2)
    print(f"✅ 完了: {n_images} 枚, ⏱️ {elapsed:.1f} 秒" + ("" if is_full_run else "（部分実行のため完了マーカーなし）"))


if __name__ == "__main__":
    main()
