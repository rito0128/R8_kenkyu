"""
背景板に貼る「柔道場」の画像を、Blender で簡易な3Dの道場を組んでレンダリングして作る（Blender内で実行）。

背景板（generate_dataset/blender_file/base_model.blend の `Plane`）にちょうど合うように、
「基準カメラ（背景板と向かい合う Camera4）の位置」から背景板を見たときの透視でレンダリングする。
画像を背景板のUV(0〜1)全体に貼ると、撮影カメラから見て本物の3D空間と同じ見え方になり、
画像の床（z=0）とアバターの足元の遠近が一致する（--eye を撮影カメラの高さと同じにする場合）。

既定値は base_model.blend の実測値:
    背景板: 中心 (0, 2.068, 1.580)、8.337m 四方、-Y 向き
    基準カメラ Camera4: (0, -3.432, 0.883)

出力:
    <out>.exr  シーンリニア（色変換前）。背景板にはこちらを貼る（レンダリング時の AgX が二重にかからない）
    <out>.png  確認用（AgX で表示用に変換したもの）

--panorama を付けると、背景板用の画像の代わりに、アバターの位置（原点の真上 --pano-height）から見た
360°パノラマ（正距円筒図法, 2:1）を出力する。照明用の HDRI としてワールドに貼る（背景板の画像と同じ道場なので向きが一致する）。

使い方:
    blender -b --factory-startup -P generate_dataset/make_dojo_background.py -- \
        --out generate_dataset/blender_file/background/dojo_eye0883 [--eye 0.883] [--res 2048] [--samples 128] [--seed 0]
"""
import argparse
import math
import os
import random
import sys

import bpy
from mathutils import Vector

# ---------------- 引数 ----------------
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser(prog="make_dojo_background.py")
ap.add_argument("--out", required=True, help="出力画像のパス（拡張子なし。.exr と .png を出力）")
ap.add_argument("--eye", type=float, default=0.883, help="アイレベル（視点の高さ）[m]。撮影カメラの高さに合わせると接地が自然になる")
ap.add_argument("--camera-y", type=float, default=-3.432, help="基準カメラの y [m]")
ap.add_argument("--plane-y", type=float, default=2.068, help="背景板の y [m]")
ap.add_argument("--plane-center-z", type=float, default=1.5795, help="背景板の中心の高さ [m]")
ap.add_argument("--plane-size", type=float, default=8.337, help="背景板の一辺 [m]")
ap.add_argument("--res", type=int, default=2048)
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--panorama", action="store_true", help="照明用の360°パノラマ（HDRI）を出力する")
ap.add_argument("--pano-height", type=float, default=1.0, help="パノラマの視点の高さ [m]（アバターの体の中心付近）")
args = ap.parse_args(argv)
rng = random.Random(args.seed)

# ---------------- 道場の寸法 [m] ----------------
ROOM_X = (-10.0, 10.0)       # 左右の壁
ROOM_Y = (-9.0, 13.0)        # 手前の壁 / 正面の壁（カメラは +Y を向く）
CEIL = 5.2
WAINSCOT = 1.3               # 腰板の高さ
TATAMI = (1.0, 2.0)          # 柔道畳 1m × 2m
MAT_AREA = 8.0               # 試合場（外周を赤畳で囲む）の半幅


# ---------------- ユーティリティ ----------------
def reset_scene():
    for o in list(bpy.data.objects):  # --factory-startup の既定のキューブ・カメラ・ライトを消す
        bpy.data.objects.remove(o, do_unlink=True)


def material(name, color, roughness=0.6, emission=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1)
        bsdf.inputs["Emission Strength"].default_value = strength
    return m


def box(name, x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    o = bpy.context.active_object
    o.name = name
    o.scale = (x1 - x0, y1 - y0, z1 - z0)
    o.data.materials.append(mat)
    return o


def wood_material(name, base, dark, scale=(1, 40, 1), plank_axis="X"):
    """木目（縞＋ノイズ）の簡易マテリアル"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.45
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 8.0
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.bands_direction = plank_axis
    wave.inputs["Scale"].default_value = 2.0
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].color = (*base, 1)
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.7
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], mix.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    nt.links.new(mix.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def tatami_material():
    """畳: 面ごとの色（色属性）× 長手方向の細かい い草の筋"""
    m = bpy.data.materials.new("Tatami")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.75
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "mat_color"
    uv = nt.nodes.new("ShaderNodeUVMap")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.bands_direction = "Y"
    wave.inputs["Scale"].default_value = 60.0
    wave.inputs["Distortion"].default_value = 0.6
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = 0.88
    ramp.inputs["To Max"].default_value = 1.0
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(uv.outputs["UV"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Value"])
    nt.links.new(attr.outputs["Color"], mul.inputs["A"])
    nt.links.new(ramp.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    return m


# ---------------- シーン構築 ----------------
def build_floor():
    """畳を1m×2mで敷き詰める。試合場の外周は赤、それ以外は緑。向きは交互、色はわずかにばらつかせる"""
    green, red = (0.16, 0.32, 0.10), (0.55, 0.08, 0.06)
    gap = 0.012
    verts, faces, cols, uvs = [], [], [], []
    x0, x1 = ROOM_X
    y0, y1 = ROOM_Y
    # 2m×2m のブロックごとに、縦2枚 or 横2枚を交互に置く
    bx = math.floor(x0 / 2) * 2
    while bx < x1:
        by = math.floor(y0 / 2) * 2
        while by < y1:
            vertical = (int(bx / 2) + int(by / 2)) % 2 == 0
            # 試合場: 2m ブロック単位で判定し、外周1ブロック（幅2m）を赤畳にする
            cxb, cyb = bx + 1, by + 1 - 2.0
            in_area = abs(cxb) < MAT_AREA and abs(cyb) < MAT_AREA
            in_border = in_area and (abs(cxb) > MAT_AREA - 2 or abs(cyb) > MAT_AREA - 2)
            mats = ([(bx, by, bx + 1, by + 2), (bx + 1, by, bx + 2, by + 2)] if vertical
                    else [(bx, by, bx + 2, by + 1), (bx, by + 1, bx + 2, by + 2)])
            for (ax, ay, cx, cy) in mats:
                base = red if in_border else green
                v = rng.uniform(0.9, 1.08)
                col = (base[0] * v, base[1] * v, base[2] * v, 1.0)
                i = len(verts)
                verts += [(ax + gap, ay + gap, 0), (cx - gap, ay + gap, 0), (cx - gap, cy - gap, 0), (ax + gap, cy - gap, 0)]
                faces.append((i, i + 1, i + 2, i + 3))
                cols.append(col)
                long_y = (cy - ay) > (cx - ax)
                uvs.append([(0, 0), (1, 0), (1, 2), (0, 2)] if long_y else [(0, 0), (0, 1), (2, 1), (2, 0)])
            by += 2
        bx += 2
    me = bpy.data.meshes.new("TatamiMesh")
    me.from_pydata(verts, [], faces)
    attr = me.color_attributes.new("mat_color", "FLOAT_COLOR", "FACE")
    for i, c in enumerate(cols):
        attr.data[i].color = c
    uv = me.uv_layers.new(name="UVMap")
    for poly, quv in zip(me.polygons, uvs):
        for li, (u, w) in zip(poly.loop_indices, quv):
            uv.data[li].uv = (u, w)
    o = bpy.data.objects.new("Tatami", me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(tatami_material())
    # 畳の目地（下地）
    box("FloorBase", x0, x1, y0, y1, -0.05, -0.001, material("Grout", (0.03, 0.03, 0.025), 0.9))


def build_walls():
    x0, x1 = ROOM_X
    y0, y1 = ROOM_Y
    plaster = material("Plaster", (0.82, 0.80, 0.74), 0.85)
    wood = wood_material("Wainscot", (0.36, 0.20, 0.09), (0.18, 0.09, 0.04), scale=(1, 1, 30), plank_axis="Z")
    beam_mat = wood_material("Beam", (0.30, 0.16, 0.07), (0.14, 0.07, 0.03), scale=(1, 1, 1), plank_axis="X")
    t = 0.2
    # 漆喰の壁（4面）・天井
    box("WallBack", x0, x1, y1, y1 + t, 0, CEIL, plaster)
    box("WallFront", x0, x1, y0 - t, y0, 0, CEIL, plaster)
    box("WallLeft", x0 - t, x0, y0, y1, 0, CEIL, plaster)
    box("WallRight", x1, x1 + t, y0, y1, 0, CEIL, plaster)
    box("Ceiling", x0, x1, y0, y1, CEIL, CEIL + t, material("CeilingMat", (0.85, 0.84, 0.80), 0.9))
    # 腰板・長押（なげし）・幅木
    for name, (a, b, c, d) in {"Back": (x0, x1, y1 - 0.04, y1), "Left": (x0, x0 + 0.04, y0, y1),
                               "Right": (x1 - 0.04, x1, y0, y1)}.items():
        box(f"Wainscot{name}", a, b, c, d, 0, WAINSCOT, wood)
        box(f"Rail{name}", a, b, c, d, WAINSCOT, WAINSCOT + 0.08, beam_mat)
        box(f"Nageshi{name}", a, b, c, d, 2.9, 3.05, beam_mat)
    # 柱（正面の壁）
    for x in (-7.5, -2.5, 2.5, 7.5):
        box(f"Pillar{x}", x - 0.15, x + 0.15, y1 - 0.12, y1, 0, CEIL, beam_mat)
    # 天井の梁
    for y in range(int(y0) + 2, int(y1), 4):
        box(f"CeilBeam{y}", x0, x1, y - 0.12, y + 0.12, CEIL - 0.35, CEIL, beam_mat)
    return beam_mat


def build_windows():
    """左右の壁の高窓（外光が入る明るい窓）と正面の神棚・額"""
    x0, x1 = ROOM_X
    y0, y1 = ROOM_Y
    glass = material("WindowGlow", (0.9, 0.95, 1.0), 0.2, emission=(0.92, 0.96, 1.0), strength=6.0)
    frame = material("WindowFrame", (0.25, 0.14, 0.06), 0.5)
    for side, xw in (("L", x0 + 0.05), ("R", x1 - 0.1)):
        y = y0 + 1.5
        while y + 2.0 < y1 - 1.0:
            box(f"Win{side}{y:.1f}", xw, xw + 0.05, y, y + 2.0, 3.3, 4.6, glass)
            box(f"WinMullion{side}{y:.1f}", xw - 0.02, xw + 0.07, y + 0.97, y + 1.03, 3.3, 4.6, frame)
            y += 3.0
    # 正面の壁: 神棚（棚＋社）と額（2枚）、時計
    shelf = wood_material("Kamidana", (0.75, 0.62, 0.42), (0.55, 0.42, 0.25), scale=(1, 30, 1))
    box("KamidanaShelf", -1.2, 1.2, y1 - 0.45, y1, 3.25, 3.32, shelf)
    box("KamidanaShrine", -0.55, 0.55, y1 - 0.35, y1 - 0.05, 3.32, 3.85, shelf)
    box("KamidanaRoof", -0.7, 0.7, y1 - 0.42, y1, 3.85, 3.95, frame)
    paper = material("Paper", (0.93, 0.91, 0.85), 0.9)
    for cx in (-5.0, 5.0):
        box(f"FrameBorder{cx}", cx - 1.1, cx + 1.1, y1 - 0.06, y1 - 0.02, 3.3, 4.2, frame)
        box(f"FramePaper{cx}", cx - 1.0, cx + 1.0, y1 - 0.08, y1 - 0.06, 3.38, 4.12, paper)
        ink = material(f"Ink{cx}", (0.05, 0.05, 0.05), 0.9)
        for k in range(4):  # 墨の筆跡風（文字ではない抽象的な線）
            sx = cx - 0.75 + k * 0.5
            box(f"Stroke{cx}_{k}", sx - 0.05, sx + 0.05, y1 - 0.09, y1 - 0.08, 3.5 + rng.uniform(0, 0.1),
                3.95 - rng.uniform(0, 0.1), ink)
    clock = material("Clock", (0.95, 0.95, 0.93), 0.4)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=0.06, location=(0, y1 - 0.05, 4.45), rotation=(math.pi / 2, 0, 0))
    bpy.context.active_object.data.materials.append(clock)


def build_lights():
    x0, x1 = ROOM_X
    y0, y1 = ROOM_Y
    lamp = material("Lamp", (1, 1, 1), 0.3, emission=(1.0, 0.97, 0.9), strength=8.0)
    for x in (-6.0, -2.0, 2.0, 6.0):
        for y in range(int(y0) + 2, int(y1), 4):
            box(f"Lamp{x}_{y}", x - 0.6, x + 0.6, y + 0.3, y + 0.45, CEIL - 0.42, CEIL - 0.37, lamp)
    # 天井の面光源（全体を均一に明るくする）
    bpy.ops.object.light_add(type='AREA', location=(0, (y0 + y1) / 2, CEIL - 0.5))
    area = bpy.context.active_object
    area.data.shape = 'RECTANGLE'
    area.data.size, area.data.size_y = x1 - x0 - 2, y1 - y0 - 2
    area.data.energy = 1500
    # 環境光（窓からの外光の代わり）
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.75, 0.82, 0.95, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
    bpy.context.scene.world = world


def setup_camera():
    """基準カメラの真上・目の高さから、背景板の四角形がちょうど画面に収まる透視で撮る"""
    dist = args.plane_y - args.camera_y
    cam_data = bpy.data.cameras.new("BgCam")
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = 36.0
    cam_data.lens = cam_data.sensor_width / 2 * dist / (args.plane_size / 2)
    cam_data.shift_y = (args.plane_center_z - args.eye) / args.plane_size  # 視点の高さと板の中心のずれ
    cam_data.clip_end = 100
    cam = bpy.data.objects.new("BgCam", cam_data)
    cam.location = (0, args.camera_y, args.eye)
    cam.rotation_euler = (math.pi / 2, 0, 0)  # 水平に +Y を向く
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    print(f"📷 視点 (0, {args.camera_y}, {args.eye}), 焦点距離 {cam_data.lens:.2f}mm, shift_y {cam_data.shift_y:.4f}")


def setup_panorama_camera():
    """原点の真上から全方位を撮るカメラ。+Y が画像の中央、上下は鉛直（Blender のワールドの環境テクスチャと同じ向き）"""
    cam_data = bpy.data.cameras.new("PanoCam")
    cam_data.type = 'PANO'
    cam_data.panorama_type = 'EQUIRECTANGULAR'
    cam_data.clip_end = 100
    cam = bpy.data.objects.new("PanoCam", cam_data)
    cam.location = (0, 0, args.pano_height)
    cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)  # 画像の中央が +X（環境テクスチャの u=0.5 の向き）
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    # 天井の面光源が部屋の主な明かり。パノラマに写らないと HDRI の照明が暗くなるため、カメラから見えるようにする
    for o in bpy.context.scene.objects:
        if o.type == 'LIGHT':
            o.visible_camera = True
    print(f"📷 パノラマ視点 (0, 0, {args.pano_height})")


def setup_render():
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.samples = args.samples
    s.cycles.use_denoising = True
    s.render.resolution_x = args.res
    s.render.resolution_y = args.res // 2 if args.panorama else args.res
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'OPEN_EXR'
    s.render.image_settings.color_depth = '16'
    s.render.image_settings.exr_codec = 'ZIP'
    s.view_settings.view_transform = 'AgX'
    s.view_settings.exposure = 0.0
    out = os.path.splitext(os.path.abspath(args.out))[0]  # 相対パスはカレントディレクトリ基準
    s.render.filepath = out + ".exr"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = dev
            prefs.get_devices()
            if any(d.type == dev for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == dev
                s.cycles.device = 'GPU'
                print(f"🖥 Cycles: GPU ({dev})")
                return
        except TypeError:
            continue
    print("🖥 Cycles: CPU")


def main():
    reset_scene()
    build_floor()
    build_walls()
    build_windows()
    build_lights()
    if args.panorama:
        setup_panorama_camera()
    else:
        setup_camera()
    setup_render()
    bpy.ops.render.render(write_still=True)
    exr = bpy.context.scene.render.filepath
    png = os.path.splitext(exr)[0] + ".png"
    s = bpy.context.scene
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_depth = '8'
    bpy.data.images["Render Result"].save_render(png)  # 表示用の色変換(AgX)をかけて保存
    print(f"✅ 保存: {exr}（背景板用）, {png}（確認用）")


main()
