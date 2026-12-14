"""
柔道データセット(judo_v1)用のレンダリング + 2D/3Dアノテーション生成（Blender内で実行）。
generate_anotation_ver4.py を元にした版。キーポイント定義・visibility判定・bbox算出は ver4 と同じ。

ver4 からの変更点:
    - 背景追従の基準カメラを、Camera1 固定から「背景板と向かい合うカメラ」の自動選択に変更
    - 背景板の回転を鉛直軸まわりのみ・中心固定に修正（ver4 は腰中心の3D回転で、背景が傾き・上下に動いていた）
    - 背景板と一緒にシーン内のライトもカメラに合わせて回す（カメラ・アバター・背景・光源の位置関係をどのカメラでも保つ）
    - Hips の水平移動の除去を、骨格の向きに依存しない形に修正（ver4 はローカルX,Y固定で、骨格によっては高さを消していた）
    - 出力先を引数で指定（ハードコードの generated_demo_img をやめた）
    - 画像を JPEG(品質95) で出力
    - 画像名・CSVの filename を <blend名>_<カメラ>_<frame:04d> にしてデータセット内で一意にする
    - CSV の末尾に avatar, motion, camera, frame 列を追加（既存列は互換維持）
    - アーマチュアは名前で探さず、シーン内の唯一のアーマチュアを使う
    - カメラ・背景板が欠けていたらエラーで止める
    - 試験用にカメラ・フレーム範囲を絞れる。全カメラ・全フレームを処理したときだけ完了マーカーを書く

使い方（通常は generate_dataset/run_judo_dataset.py から呼ばれる）:
    blender -b <avatar>_<motion>.blend --python-exit-code 1 -P generate_anotation_ver5.py -- \
        --out D:/judo_dataset/judo_v1 --avatar base_model --motion "Dive Roll" \
        [--cameras Camera1,Camera4] [--frames 1-10] [--quality 95]

出力:
    <out>/<blend名>/<blend名>_Camera{N}_{frame:04d}.jpg
    <out>/<blend名>/<blend名>_2d_annotation.csv, <blend名>_3d_annotation.csv
    <out>/<blend名>/_done.json   （全カメラ・全フレームを処理したときのみ）
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import bpy
from mathutils import Quaternion, Vector
from bpy_extras.object_utils import world_to_camera_view

# --- 設定 ---
ALL_CAMERA_NAMES = [f"Camera{i}" for i in range(1, 13)]
BACKGROUND_PLANE_NAME = "Background"
HIPS_BONE_NAME = "mixamorig:Hips"

IMAGE_FORMAT = 'JPEG'
IMAGE_EXT = ".jpg"
RESOLUTION_X = 1000
RESOLUTION_Y = 1000

DONE_MARKER = "_done.json"

# キーポイントインデックス、ボーン名、参照位置（tail または head）の対応付け（ver4 と同一）
BONE_INDEX_MAP = {
    'mixamorig:Hips': [(13, 'head'), (14, 'tail')],
    'mixamorig:RightUpLeg': [(8, 'head'), (10, 'tail')],
    'mixamorig:RightLeg': [(12, 'tail')],
    'mixamorig:LeftUpLeg': [(7, 'head'), (9, 'tail')],
    'mixamorig:LeftLeg': [(11, 'tail')],
    'mixamorig:Spine': [(15, 'tail')],
    'mixamorig:Neck': [(18, 'tail')],
    'mixamorig:Head': [(0, 'tail')],
    'mixamorig:LeftShoulder': [(1, 'tail')],
    'mixamorig:LeftArm': [(3, 'tail')],
    'mixamorig:LeftForeArm': [(5, 'tail')],
    'mixamorig:RightShoulder': [(2, 'tail')],
    'mixamorig:RightArm': [(4, 'tail')],
    'mixamorig:RightForeArm': [(6, 'tail')],
    'mixamorig:Spine1': [(16, 'tail')],
    'mixamorig:Spine2': [(17, 'tail')],
}
# --------------------


def fail(message):
    print(f"❌ エラー: {message}")
    sys.exit(1)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="generate_anotation_ver5.py")
    parser.add_argument("--out", required=True, help="データセットの出力ルート")
    parser.add_argument("--avatar", required=True, help="アバター名（CSVの avatar 列）")
    parser.add_argument("--motion", required=True, help="モーション名（CSVの motion 列, judo_split.csv と同じ表記）")
    parser.add_argument("--cameras", default=None, help="処理するカメラをカンマ区切りで指定（既定: Camera1〜12）")
    parser.add_argument("--frames", default=None, help="処理するフレーム範囲 例: 1-10（既定: アクション全体）")
    parser.add_argument("--quality", type=int, default=95, help="JPEG品質")
    return parser.parse_args(argv)


def parse_frame_range(text, action_range):
    start, end = action_range
    if text is None:
        return start, end
    lo, _, hi = text.partition("-")
    lo = int(lo)
    hi = int(hi) if hi else lo
    return max(lo, start), min(hi, end)


def find_armature():
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if len(arms) != 1:
        fail(f"アーマチュアが {len(arms)} 個あります（1個である必要があります）: {[a.name for a in arms]}")
    return arms[0]


def validate_scene(armature, camera_names):
    missing = [n for n in camera_names
               if bpy.data.objects.get(n) is None or bpy.data.objects[n].type != 'CAMERA']
    if missing:
        fail(f"カメラが見つかりません: {missing}")
    if bpy.data.objects.get(BACKGROUND_PLANE_NAME) is None:
        fail(f"背景板 '{BACKGROUND_PLANE_NAME}' が見つかりません")
    if not armature.animation_data or not armature.animation_data.action:
        fail(f"アーマチュア '{armature.name}' にアクションがありません")
    bone_names = {b.name for b in armature.pose.bones}
    missing_bones = [b for b in BONE_INDEX_MAP if b not in bone_names]
    if missing_bones:
        fail(f"キーポイントに必要なボーンがありません: {missing_bones}")


def action_fcurves(armature):
    """アクションのFカーブ集合を返す（Blender 4.4以降のスロット付きアクションにも対応）"""
    anim = armature.animation_data
    action = anim.action
    slot = getattr(anim, "action_slot", None)
    if slot is not None and getattr(action, "layers", None):
        for layer in action.layers:
            for strip in layer.strips:
                channelbag = strip.channelbag(slot)
                if channelbag is not None:
                    return channelbag.fcurves
    return action.fcurves


def remove_hips_horizontal_motion(armature):
    """Hipsボーンの水平移動を削除し、その場で動くようにする（高さ方向の移動は残す）。

    pose.bones[].location はボーンのレスト時のローカル軸で表されるため、ワールドのX,Yとは限らない
    （base_model の Hips はローカルY≒ワールド上方向、ローカルZ≒ワールド前後方向で、約3°傾いている）。
    ver4 はローカルの X,Y のFカーブを固定で消していたため、骨格によっては高さが消えて前後移動が残っていた。
    ここでは各キーフレームの移動量をワールドの向きに直し、水平成分だけを0にしてローカルに戻す。"""
    data_path = f'pose.bones["{HIPS_BONE_NAME}"].location'
    fcurves = action_fcurves(armature)
    loc_fc = {fc.array_index: fc for fc in fcurves if fc.data_path == data_path}
    hips = armature.pose.bones[HIPS_BONE_NAME]
    if not loc_fc:
        hips.location = (0.0, 0.0, 0.0)  # 移動アニメーションが無ければレスト位置に置くだけ
        return

    rest = armature.matrix_world.to_3x3() @ armature.data.bones[HIPS_BONE_NAME].matrix_local.to_3x3()
    rest_inv = rest.inverted()
    frames = sorted({kp.co[0] for fc in loc_fc.values() for kp in fc.keyframe_points})
    new_values = []
    for f in frames:
        local = Vector([loc_fc[i].evaluate(f) if i in loc_fc else hips.location[i] for i in range(3)])
        world = rest @ local
        world.x = world.y = 0.0
        new_values.append(rest_inv @ world)

    for i in range(3):
        fc = loc_fc.get(i)
        if fc is None:
            fc = fcurves.new(data_path, index=i, action_group=HIPS_BONE_NAME)
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(frames))
        for kp, f, v in zip(fc.keyframe_points, frames, new_values):
            kp.co = (f, v[i])
            kp.interpolation = 'LINEAR'
        fc.update()
    print(f"🧹 Hips の水平移動を削除（{len(frames)} キーフレーム）")


def setup_render_settings(scene, quality):
    scene.render.image_settings.file_format = IMAGE_FORMAT
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.quality = quality
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.use_file_extension = True


def get_avatar_center(armature):
    """アバターの回転中心を取得する。"""
    if HIPS_BONE_NAME in armature.pose.bones:
        return armature.matrix_world @ armature.pose.bones[HIPS_BONE_NAME].head
    return armature.matrix_world.to_translation()


def background_reference_camera(plane, armature, cameras):
    """背景板と向かい合っているカメラ（アバターから見て背景板の反対側にあるカメラ）を返す。
    背景板はこのカメラから見た配置で作られている前提で、他のカメラにはこの関係を保って回転させる。"""
    center = get_avatar_center(armature)
    corners = [plane.matrix_world @ Vector(c) for c in plane.bound_box]
    plane_center = sum(corners, Vector()) / len(corners)  # 原点ではなくメッシュの中心
    to_plane = (plane_center - center)
    to_plane.z = 0
    if to_plane.length == 0:
        return cameras[0]

    def score(cam):
        to_cam = cam.matrix_world.to_translation() - center
        to_cam.z = 0
        return -to_cam.normalized().dot(to_plane.normalized()) if to_cam.length else -2

    return max(cameras, key=score)


def camera_ring_pivot(cameras):
    """背景板を回す中心: カメラ群の水平位置の平均（カメラの円の中心）、高さは床(z=0)"""
    xs = [c.matrix_world.translation.x for c in cameras]
    ys = [c.matrix_world.translation.y for c in cameras]
    return Vector((sum(xs) / len(xs), sum(ys) / len(ys), 0.0))


def horizontal_angle(camera, pivot):
    d = camera.matrix_world.translation - pivot
    return math.atan2(d.y, d.x)


def orbit_followers(plane):
    """カメラに合わせて回すオブジェクト: 背景板とシーン内のすべてのライト"""
    lights = sorted((o for o in bpy.data.objects if o.type == 'LIGHT'), key=lambda o: o.name)
    return [plane] + lights


def capture_background_reference(reference_camera, followers, cameras):
    """基準カメラと、背景板・ライトの位置関係を保存する。
    基準カメラ・アバター・背景板が一直線に並んだ .blend 上の配置を正とし、各カメラでもこの関係を再現する。
    ver4 はフレームごとの腰の位置を中心に3Dで回していたため、背景が傾いたり上下に動いたりしていた。
    ver5 はカメラの円の中心を通る鉛直軸のまわりだけで回す（背景画像の床と実際の床 z=0 がずれない）。"""
    pivot = camera_ring_pivot(cameras)
    return {
        "pivot": pivot,
        "camera_angle": horizontal_angle(reference_camera, pivot),
        "objects": [
            (obj, obj.matrix_world.translation - pivot, obj.matrix_world.to_quaternion(), obj.scale.copy())
            for obj in followers
        ],
    }


def align_followers_with_camera_orbit(camera, reference):
    """背景板とライトを鉛直軸まわりに回し、基準カメラとの位置関係を現在のカメラでも再現する。
    鉛直軸まわりの回転なので、光源と床のなす角（=影の濃さの基準値）は変わらない。"""
    pivot = reference["pivot"]
    rot = Quaternion((0.0, 0.0, 1.0), horizontal_angle(camera, pivot) - reference["camera_angle"])
    for obj, offset, rotation, scale in reference["objects"]:
        obj.location = pivot + rot @ offset
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = rot @ rotation
        obj.scale = scale


def check_visibility_multi_ray(scene, depsgraph, camera, target_world_location, samples=5):
    """ターゲット周辺から複数のレイを飛ばし、段階評価(0, 1, 2)を返す（ver4 と同じ判定）"""
    cam_matrix = camera.matrix_world
    cam_location = cam_matrix.to_translation()

    to_cam = (cam_location - target_world_location).normalized()
    # 骨の内部（肉の中）にレイが埋まるのを防ぐため、カメラ側に1.5cm手前に寄せる
    adjusted_target = target_world_location + (to_cam * 0.015)

    cam_right = cam_matrix.to_3x3() @ Vector((1, 0, 0))
    cam_up = cam_matrix.to_3x3() @ Vector((0, 1, 0))
    r = 0.005
    offsets = [Vector((0, 0, 0)), cam_right * r, cam_right * (-r), cam_up * r, cam_up * (-r)]

    visible_hits = 0
    for offset_vec in offsets[:samples]:
        sample_target = adjusted_target + offset_vec
        direction = sample_target - cam_location
        dist = direction.length
        if dist < 0.001:
            visible_hits += 1
            continue
        hit, _loc, _norm, _index, _obj, _matrix = scene.ray_cast(
            depsgraph, cam_location, direction.normalized(), distance=dist - 0.2
        )
        if not hit:
            visible_hits += 1

    vis_ratio = visible_hits / samples
    if vis_ratio >= 0.6:
        return 2  # Visible
    elif vis_ratio >= 0.2:
        return 1  # Partially visible / Occluded
    return 0      # Not visible


def get_keypoints(scene, camera, armature):
    """ボーンのワールド座標から 2D(px, visibility) と 3D(world, visibility) を求める"""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    matrix_world = armature.matrix_world
    kp2d, kp3d = {}, {}
    for pbone in armature.pose.bones:
        if pbone.name not in BONE_INDEX_MAP:
            continue
        for target_idx, pos_type in BONE_INDEX_MAP[pbone.name]:
            pt_world = matrix_world @ getattr(pbone, pos_type)
            pt_view = world_to_camera_view(scene, camera, pt_world)
            px = pt_view.x * RESOLUTION_X
            py = (1.0 - pt_view.y) * RESOLUTION_Y
            if 0 <= pt_view.x <= 1 and 0 <= pt_view.y <= 1 and pt_view.z > 0:
                visibility = check_visibility_multi_ray(scene, depsgraph, camera, pt_world)
            else:
                visibility = 0
            kp2d[target_idx] = (px, py, visibility)
            kp3d[target_idx] = (pt_world.x, pt_world.y, pt_world.z, visibility)
    return kp2d, kp3d


def get_avatar_bounding_box_2d(scene, camera, armature):
    """アーマチュアの子メッシュ全頂点の投影から 2D bbox(xmin, ymin, xmax, ymax) を求める"""
    x_coords, y_coords = [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for child in armature.children:
        if child.type != 'MESH':
            continue
        eval_obj = child.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        matrix_world = eval_obj.matrix_world
        for vertex in mesh.vertices:
            v_view = world_to_camera_view(scene, camera, matrix_world @ vertex.co)
            if 0 <= v_view.x <= 1 and 0 <= v_view.y <= 1 and v_view.z > 0:
                x_coords.append(v_view.x * RESOLUTION_X)
                y_coords.append((1.0 - v_view.y) * RESOLUTION_Y)
        eval_obj.to_mesh_clear()
    if not x_coords:
        return None
    return (min(x_coords), min(y_coords), max(x_coords), max(y_coords))


def flatten_keypoint_data(keypoint_data):
    """辞書データをキーポイントのナンバリング順(昇順)に平坦なリストへ展開する"""
    flat_list = []
    for k in sorted(keypoint_data.keys()):
        flat_list.extend(keypoint_data[k])
    return flat_list


def generate_csv_headers(is_3d=False):
    num_joints = max(idx for targets in BONE_INDEX_MAP.values() for idx, _ in targets) + 1
    coords = ["x", "y", "z", "visibility"] if is_3d else ["x", "y", "visibility"]
    headers = ["filename"]
    for j in range(num_joints):
        headers.extend(f"J{j}_{c}" for c in coords)
    headers.extend(["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"])
    headers.extend(["avatar", "motion", "camera", "frame"])
    return headers


def main():
    args = parse_args()
    scene = bpy.context.scene

    blend_stem = os.path.splitext(bpy.path.basename(bpy.context.blend_data.filepath))[0]
    if not blend_stem:
        fail(".blend ファイルを開いた状態で実行してください")

    camera_names = args.cameras.split(",") if args.cameras else ALL_CAMERA_NAMES
    armature = find_armature()
    validate_scene(armature, camera_names)
    plane = bpy.data.objects[BACKGROUND_PLANE_NAME]

    remove_hips_horizontal_motion(armature)
    action = armature.animation_data.action
    action_range = (int(round(action.frame_range[0])), int(round(action.frame_range[1])))
    start_frame, end_frame = parse_frame_range(args.frames, action_range)
    is_full_run = camera_names == ALL_CAMERA_NAMES and (start_frame, end_frame) == action_range

    # 相対パスのままだと Blender がレンダリング画像を別の場所基準で保存しようとして失敗するため、絶対パスにする
    output_dir = os.path.join(os.path.abspath(args.out), blend_stem)
    os.makedirs(output_dir, exist_ok=True)
    done_path = os.path.join(output_dir, DONE_MARKER)
    if os.path.exists(done_path):
        os.remove(done_path)  # 作り直すので完了マーカーを先に消す
    csv_2d = os.path.join(output_dir, f"{blend_stem}_2d_annotation.csv")
    csv_3d = os.path.join(output_dir, f"{blend_stem}_3d_annotation.csv")

    setup_render_settings(scene, args.quality)
    print(f"🎬 {blend_stem}: avatar={args.avatar}, motion={args.motion}, "
          f"frames {start_frame}-{end_frame}, cameras {len(camera_names)}台")

    t0 = time.time()
    n_rows = 0
    # 書き込み中のCSVは .tmp に出し、最後まで終わったら正式名にする（途中で落ちたら完成品が残らない）
    with open(csv_2d + ".tmp", mode='w', newline='', encoding='utf-8') as f2d, \
         open(csv_3d + ".tmp", mode='w', newline='', encoding='utf-8') as f3d:
        writer_2d = csv.writer(f2d)
        writer_3d = csv.writer(f3d)
        writer_2d.writerow(generate_csv_headers(is_3d=False))
        writer_3d.writerow(generate_csv_headers(is_3d=True))

        # 背景追従の基準: 背景板と向かい合うカメラ・アクション開始フレーム（ver4 は Camera1 固定だった）
        scene.frame_set(action_range[0])
        bpy.context.view_layer.update()
        all_cameras = [o for o in (bpy.data.objects.get(n) for n in ALL_CAMERA_NAMES) if o and o.type == 'CAMERA']
        reference_camera = background_reference_camera(plane, armature, all_cameras)
        print(f"🖼 背景の基準カメラ: {reference_camera.name}")
        followers = orbit_followers(plane)
        print(f"🔄 カメラに合わせて回すオブジェクト: {[o.name for o in followers]}")
        background_reference = capture_background_reference(reference_camera, followers, all_cameras)

        for camera_name in camera_names:
            camera = bpy.data.objects[camera_name]
            scene.camera = camera
            t_cam = time.time()

            for frame in range(start_frame, end_frame + 1):
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                align_followers_with_camera_orbit(camera, background_reference)
                bpy.context.view_layer.update()

                kp2d, kp3d = get_keypoints(scene, camera, armature)
                bbox = get_avatar_bounding_box_2d(scene, camera, armature)
                bbox_data = list(bbox) if bbox else ["", "", "", ""]

                image_filename = f"{blend_stem}_{camera_name}_{frame:04d}"
                scene.render.filepath = os.path.join(output_dir, image_filename)
                bpy.ops.render.render(write_still=True)

                extra = [args.avatar, args.motion, camera_name, frame]
                writer_2d.writerow([image_filename] + flatten_keypoint_data(kp2d) + bbox_data + extra)
                writer_3d.writerow([image_filename] + flatten_keypoint_data(kp3d) + bbox_data + extra)
                n_rows += 1

            n_frames = end_frame - start_frame + 1
            elapsed = time.time() - t_cam
            print(f"  📷 {camera_name}: {n_frames} 枚, {elapsed:.1f} 秒 ({elapsed / n_frames:.2f} 秒/枚)")

    os.replace(csv_2d + ".tmp", csv_2d)
    os.replace(csv_3d + ".tmp", csv_3d)

    elapsed = time.time() - t0
    if is_full_run:
        with open(done_path, "w", encoding="utf-8") as f:
            json.dump({
                "blend": blend_stem, "avatar": args.avatar, "motion": args.motion,
                "frame_start": start_frame, "frame_end": end_frame,
                "cameras": camera_names, "rows": n_rows, "seconds": round(elapsed, 1),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, ensure_ascii=False, indent=2)

    print(f"✅ 完了: {n_rows} 行, ⏱️ {elapsed:.1f} 秒" + ("" if is_full_run else "（部分実行のため完了マーカーなし）"))


if __name__ == "__main__":
    main()
