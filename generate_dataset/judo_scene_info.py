"""
.blend の構成（アーマチュア・カメラ・背景板・アクション・メッシュ・マテリアル）を調べて JSON に書き出す（Blender内で実行）。
generate_dataset/run_judo_dataset.py の check / readme から呼ばれる。

使い方:
    blender -b --factory-startup --python-exit-code 1 -P judo_scene_info.py -- <out.json> <a.blend> [<b.blend> ...]
"""
import json
import os
import sys

import bpy

REQUIRED_CAMERAS = [f"Camera{i}" for i in range(1, 13)]
BACKGROUND_PLANE_NAME = "Background"
# generate_anotation_ver5.py の BONE_INDEX_MAP に登場するボーン
REQUIRED_BONES = [
    "mixamorig:Hips", "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg",
    "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head",
    "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm",
    "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm",
]


def missing_images():
    """ファイルが見つからないテクスチャ画像（パック済み・生成画像は除く）。相対パスは .blend の場所が基準"""
    missing = []
    for im in bpy.data.images:
        if im.packed_file or im.source not in {'FILE', 'SEQUENCE', 'TILED'} or not im.filepath:
            continue
        if not os.path.exists(bpy.path.abspath(im.filepath)):
            missing.append(f"{im.name} ({im.filepath})")
    return missing


def scene_info(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    objects = bpy.data.objects
    arms = [o for o in objects if o.type == 'ARMATURE']
    info = {
        "file": path,
        "stem": os.path.splitext(os.path.basename(path))[0],
        "armatures": [a.name for a in arms],
        "missing_cameras": [n for n in REQUIRED_CAMERAS if n not in objects or objects[n].type != 'CAMERA'],
        "has_background": BACKGROUND_PLANE_NAME in objects,
        "lights": [o.name for o in objects if o.type == 'LIGHT'],
        "fps": scene.render.fps,
        "action": None,
        "frame_start": None,
        "frame_end": None,
        "missing_bones": [],
        "meshes": [],
        "missing_images": missing_images(),
    }
    if len(arms) == 1:
        arm = arms[0]
        bones = {b.name for b in arm.data.bones}
        info["missing_bones"] = [b for b in REQUIRED_BONES if b not in bones]
        if arm.animation_data and arm.animation_data.action:
            action = arm.animation_data.action
            info["action"] = action.name
            info["frame_start"] = int(round(action.frame_range[0]))
            info["frame_end"] = int(round(action.frame_range[1]))
        for child in arm.children:
            if child.type == 'MESH':
                info["meshes"].append({
                    "name": child.name,
                    "vertices": len(child.data.vertices),
                    "materials": [m.name for m in child.data.materials if m],
                    "hide_render": child.hide_render,
                })
    return info


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("❌ 引数: <out.json> <file.blend> ...")
    out_path, files = argv[0], argv[1:]
    results = []
    for path in files:
        try:
            results.append(scene_info(path))
        except Exception as e:  # 1ファイルの失敗で全体を止めない
            results.append({"file": path, "stem": os.path.splitext(os.path.basename(path))[0], "error": str(e)})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


main()
