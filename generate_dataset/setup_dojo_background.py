"""
アバターの .blend に「背景画像を貼った板ポリ」と「影だけが映る透明な床（シャドウキャッチャー）」を設定する（Blender内で実行）。
アバターが背景から浮いて見えるのを防ぐ。

処理:
    1. 背景板（既定 `Plane`）に背景画像を Emission で貼るマテリアルを設定し、名前を `Background` にする
       （generate_anotation_ver5.py が `Background` を探すため）。背景画像はシーンリニアの EXR を想定（色変換が二重にかからない）
    2. 原点に円形の床 `ShadowCatcher` を作る。床は透明で、
         - ライトによる落ち影（Shader to RGB で得た明るさ ÷ 影が無いときの明るさ）
         - 接地の陰り（Ambient Occlusion）
       の部分だけを暗くする（EEVEE には Cycles のシャドウキャッチャーが無いため、マテリアルで再現する）
    3. 上書き保存（直前の版は .blend1）

影が無いときの床の明るさ（基準値）はシーンの Sun と World から計算して床のマテリアルに書き込む。
**ライトの強さ・向きや World を変えたら、このスクリプトを再実行すること。**

使い方:
    blender -b generate_dataset/blender_file/base_model.blend --python-exit-code 1 -P generate_dataset/setup_dojo_background.py -- \
        --image generate_dataset/blender_file/background/dojo_eye0883.exr [--plane Plane] [--shadow 0.85] [--ao 0.6]
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser(prog="setup_dojo_background.py")
ap.add_argument("--image", required=True, help="背景画像（EXR推奨）。絶対パスで .blend に記録する")
ap.add_argument("--plane", default="Plane", help="背景板のオブジェクト名（`Background` に改名する）")
ap.add_argument("--floor-radius", type=float, default=2.0, help="影を受ける床の半径[m]（背景板より手前に収める）")
ap.add_argument("--shadow", type=float, default=0.85, help="落ち影の濃さ（0〜1）")
ap.add_argument("--ao", type=float, default=0.6, help="接地の陰りの濃さ（0〜1）")
ap.add_argument("--ao-distance", type=float, default=0.4, help="接地の陰りが届く距離[m]")
args = ap.parse_args(argv)

BACKGROUND_NAME = "Background"
FLOOR_NAME = "ShadowCatcher"
MARK = "capture_scene"  # このスクリプトが作ったオブジェクトの目印（カスタムプロパティ）


def fail(msg):
    print(f"❌ エラー: {msg}")
    sys.exit(1)


def reference_brightness(scene):
    """影が無いときの、白い拡散面(上向き)の明るさ。Sun: 強さ×cos(入射角)/π、World: 色×強さ"""
    total = 0.0
    for o in scene.objects:
        if o.type != 'LIGHT' or o.hide_render:
            continue
        if o.data.type == 'SUN':
            direction = o.matrix_world.to_3x3() @ Vector((0, 0, -1))  # 光の進む向き
            cos = max(0.0, -direction.normalized().z)
            total += o.data.energy * cos / math.pi
        else:
            print(f"⚠️ {o.name}（{o.data.type}）は基準値の計算に含めていません（Sun のみ対応）")
    world = scene.world
    if world and world.use_nodes:
        bg = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)
        if bg and not bg.inputs["Color"].is_linked:
            c = bg.inputs["Color"].default_value
            total += (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * bg.inputs["Strength"].default_value
    return total


def setup_background(image_path):
    plane = bpy.data.objects.get(BACKGROUND_NAME) or bpy.data.objects.get(args.plane)
    if plane is None or plane.type != 'MESH':
        fail(f"背景板 '{args.plane}' が見つかりません")
    plane.name = BACKGROUND_NAME

    m = bpy.data.materials.get("DojoBackground") or bpy.data.materials.new("DojoBackground")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(image_path, check_existing=True)
    img.filepath = image_path  # 絶対パスで記録（apply_motion.py のコピー先でも切れない）
    tex.image = img
    tex.extension = 'EXTEND'
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    plane.data.materials.clear()
    plane.data.materials.append(m)
    plane.visible_shadow = False  # 背景板が影を落とさないようにする
    return plane


def setup_shadow_catcher(scene, lref):
    old = bpy.data.objects.get(FLOOR_NAME)
    if old is not None:
        if not old.get(MARK):
            fail(f"'{FLOOR_NAME}' という名前のオブジェクトが既にあります（このスクリプトが作ったものではないため上書きしません）")
        bpy.data.objects.remove(old, do_unlink=True)

    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=args.floor_radius, fill_type='NGON', location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = FLOOR_NAME
    floor[MARK] = True
    floor.visible_shadow = False  # 床自体は影を落とさない（受けるだけ）

    m = bpy.data.materials.get("ShadowCatcherMat") or bpy.data.materials.new("ShadowCatcherMat")
    m.use_nodes = True
    m.surface_render_method = 'BLENDED'
    nt = m.node_tree
    nt.nodes.clear()
    n = nt.nodes.new
    diffuse = n("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    to_rgb = n("ShaderNodeShaderToRGB")
    bw = n("ShaderNodeRGBToBW")
    ref = n("ShaderNodeValue")
    ref.name = ref.label = "LRef"
    ref.outputs[0].default_value = lref
    ratio = n("ShaderNodeMath"); ratio.operation = 'DIVIDE'; ratio.use_clamp = True
    shadow = n("ShaderNodeMath"); shadow.operation = 'SUBTRACT'; shadow.use_clamp = True
    shadow.inputs[0].default_value = 1.0
    shadow_k = n("ShaderNodeMath"); shadow_k.operation = 'MULTIPLY'; shadow_k.use_clamp = True
    shadow_k.inputs[1].default_value = args.shadow
    ao = n("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = args.ao_distance
    ao_inv = n("ShaderNodeMath"); ao_inv.operation = 'SUBTRACT'; ao_inv.use_clamp = True
    ao_inv.inputs[0].default_value = 1.0
    ao_k = n("ShaderNodeMath"); ao_k.operation = 'MULTIPLY'; ao_k.use_clamp = True
    ao_k.inputs[1].default_value = args.ao
    darkness = n("ShaderNodeMath"); darkness.operation = 'MAXIMUM'; darkness.use_clamp = True
    transparent = n("ShaderNodeBsdfTransparent")
    black = n("ShaderNodeEmission")
    black.inputs["Color"].default_value = (0, 0, 0, 1)
    black.inputs["Strength"].default_value = 0.0
    mix = n("ShaderNodeMixShader")
    out = n("ShaderNodeOutputMaterial")

    link = nt.links.new
    link(diffuse.outputs[0], to_rgb.inputs[0])
    link(to_rgb.outputs["Color"], bw.inputs[0])
    link(bw.outputs[0], ratio.inputs[0])
    link(ref.outputs[0], ratio.inputs[1])
    link(ratio.outputs[0], shadow.inputs[1])
    link(shadow.outputs[0], shadow_k.inputs[0])
    link(ao.outputs["AO"], ao_inv.inputs[1])
    link(ao_inv.outputs[0], ao_k.inputs[0])
    link(shadow_k.outputs[0], darkness.inputs[0])
    link(ao_k.outputs[0], darkness.inputs[1])
    link(darkness.outputs[0], mix.inputs["Fac"])
    link(transparent.outputs[0], mix.inputs[1])
    link(black.outputs[0], mix.inputs[2])
    link(mix.outputs[0], out.inputs["Surface"])
    floor.data.materials.append(m)
    return floor


def main():
    image_path = os.path.abspath(args.image)
    if not os.path.exists(image_path):
        fail(f"背景画像がありません: {image_path}")
    scene = bpy.context.scene
    lref = reference_brightness(scene)
    if lref <= 0:
        fail("Sun または World の明るさが 0 のため、影の基準値を計算できません")
    plane = setup_background(image_path)
    setup_shadow_catcher(scene, lref)
    bpy.ops.wm.save_mainfile()
    print(f"✅ 背景板 '{plane.name}' に {image_path} を設定、床 '{FLOOR_NAME}' を追加（影の基準値 {lref:.3f}）")


main()
