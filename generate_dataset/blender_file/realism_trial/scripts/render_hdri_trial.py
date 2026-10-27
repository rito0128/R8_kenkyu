"""
【試験】A-1: 照明を道場の HDRI に替えてレンダリングする（Blender内で実行。.blend は保存しない）。

generate_anotation_ver5.py と同じ手順（腰の水平移動の除去、背景板・ライトのカメラ追従）でポーズと背景をそろえ、
照明だけを替える:
    - ワールドに HDRI（make_dojo_background.py --panorama で作った道場の360°パノラマ）を貼る。
      背景板と同じ角度だけ鉛直軸まわりに回し、どのカメラでも背景画像と照明の向きが一致するようにする
    - シーンの Sun は --sun-scale 倍（既定 0 = 消す）
    - HDRI の明るい部分（天井の照明）を EEVEE の「太陽の抽出」で影を落とす光にする（--sun-threshold）
    - 影だけが映る床 ShadowCatcher の基準値 LRef を、HDRI から計算した上向きの明るさに置き換える

--mask を付けると、B-2（色合わせ）用にアバターだけの不透明度マスク（PNG）も書き出す。

使い方:
    blender -b motion_apply/output/base_model_Crawling.blend --python-exit-code 1 -P <このファイル> -- \
        --out <出力先> --hdri <dojo_pano.exr> --cameras Camera1,Camera4 --frames 25-25 [--mask]
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATE_DATASET = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, GENERATE_DATASET)
import generate_anotation_ver5 as ver5  # noqa: E402  （main は実行されない）

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser(prog="render_hdri_trial.py")
ap.add_argument("--out", required=True)
ap.add_argument("--hdri", required=True)
ap.add_argument("--cameras", default="Camera1,Camera4,Camera7,Camera10")
ap.add_argument("--frames", required=True, help="例: 25-25")
ap.add_argument("--strength", type=float, default=1.0, help="HDRI の強さ（1 = 背景画像と同じ露出）")
ap.add_argument("--sun-scale", type=float, default=0.0, help="既存の Sun の強さの倍率（0 = 消す）")
ap.add_argument("--sun-threshold", type=float, default=0.8, help="HDRI からライトとして抽出する明るさのしきい値")
ap.add_argument("--sun-angle", type=float, default=20.0, help="抽出した光の広がり[度]（大きいほど影が柔らかい）")
ap.add_argument("--mask", action="store_true", help="アバターだけの不透明度マスクも書き出す")
ap.add_argument("--hide-background", action="store_true", help="確認用: 背景板を隠し、HDRI の向きが背景画像と合うかを見る")
ap.add_argument("--tag", default="hdri", help="出力サブフォルダ名")
ap.add_argument("--quality", type=int, default=95)
args = ap.parse_args(argv)


def hdri_reference_brightness(image):
    """白い拡散面（上向き）の明るさ = ∫L cosθ dω / π（Blender の環境テクスチャの向き: u=0.5 が +X、v=1 が真上）"""
    w, h = image.size
    px = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[:, :, :3].astype(np.float64)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    # pixels は下の行から並ぶ（行0 = 真下）
    theta = np.pi - (np.arange(h) + 0.5) / h * np.pi  # 天頂からの角度
    dw = np.sin(theta) * (np.pi / h) * (2 * np.pi / w)
    cos_up = np.clip(np.cos(theta), 0, None)
    return float((lum * (cos_up * dw)[:, None]).sum() / np.pi)


def setup_world(scene):
    image = bpy.data.images.load(os.path.abspath(args.hdri), check_existing=True)
    world = bpy.data.worlds.new("HDRIWorld")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "HDRIRotation"
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = image
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = args.strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    world.sun_threshold = args.sun_threshold
    world.sun_angle = math.radians(args.sun_angle)
    scene.world = world
    return mapping, hdri_reference_brightness(image) * args.strength


def setup_lights(lref_hdri):
    sun_ref = 0.0
    for o in bpy.data.objects:
        if o.type != 'LIGHT':
            continue
        if args.sun_scale <= 0:
            o.hide_render = True
            continue
        o.data.energy *= args.sun_scale
        if o.data.type == 'SUN':
            d = o.matrix_world.to_3x3().col[2]  # 光は -Z 方向に進む → 上向き成分 = col[2].z
            sun_ref += o.data.energy * max(0.0, d.z) / math.pi
    floor = bpy.data.objects.get("ShadowCatcher")
    lref = lref_hdri + sun_ref
    if floor is not None:
        floor.active_material.node_tree.nodes["LRef"].outputs[0].default_value = lref
    return lref


def render_mask(scene, path):
    """背景板と床を隠し、透明背景でアバターだけを描く（アルファ = マスク）"""
    hidden = [o for o in (bpy.data.objects.get("Background"), bpy.data.objects.get("ShadowCatcher")) if o]
    for o in hidden:
        o.hide_render = True
    settings = scene.render.image_settings
    saved = (settings.file_format, settings.color_mode, scene.render.film_transparent)
    settings.file_format, settings.color_mode = 'PNG', 'RGBA'
    scene.render.film_transparent = True
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    settings.file_format, settings.color_mode, scene.render.film_transparent = saved
    settings.quality = args.quality
    for o in hidden:
        o.hide_render = False


def main():
    scene = bpy.context.scene
    stem = os.path.splitext(bpy.path.basename(bpy.context.blend_data.filepath))[0]
    armature = ver5.find_armature()
    ver5.remove_hips_horizontal_motion(armature)
    ver5.setup_render_settings(scene, args.quality)
    mapping, lref_hdri = setup_world(scene)
    lref = setup_lights(lref_hdri)
    print(f"🌐 HDRI {args.hdri} 強さ {args.strength}、Sun ×{args.sun_scale}、床の基準値 LRef {lref:.3f}")

    action = armature.animation_data.action
    scene.frame_set(int(round(action.frame_range[0])))
    bpy.context.view_layer.update()
    plane = bpy.data.objects[ver5.BACKGROUND_PLANE_NAME]
    all_cameras = [o for o in (bpy.data.objects.get(n) for n in ver5.ALL_CAMERA_NAMES) if o and o.type == 'CAMERA']
    ref_cam = ver5.background_reference_camera(plane, armature, all_cameras)
    reference = ver5.capture_background_reference(ref_cam, ver5.orbit_followers(plane), all_cameras)

    if args.hide_background:
        plane.hide_render = True
    out_dir = os.path.join(os.path.abspath(args.out), args.tag)
    mask_dir = os.path.join(os.path.abspath(args.out), "mask")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    f0, f1 = (int(v) for v in args.frames.split("-"))
    for cam_name in args.cameras.split(","):
        camera = bpy.data.objects[cam_name]
        scene.camera = camera
        for frame in range(f0, f1 + 1):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            ver5.align_followers_with_camera_orbit(camera, reference)
            # 背景板と同じ角度だけワールドを回す（環境テクスチャを引く向きを逆に回す）
            angle = ver5.horizontal_angle(camera, reference["pivot"]) - reference["camera_angle"]
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, -angle)
            bpy.context.view_layer.update()
            name = f"{stem}_{cam_name}_{frame:04d}"
            scene.render.filepath = os.path.join(out_dir, name)
            bpy.ops.render.render(write_still=True)
            if args.mask:
                render_mask(scene, os.path.join(mask_dir, name))
            print(f"  🖼 {name}")


main()
