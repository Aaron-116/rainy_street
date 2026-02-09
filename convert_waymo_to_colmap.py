import os
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from collections import defaultdict
import glob

# ----------------------------
# 配置路径
# ----------------------------
data_root = "/home/ps/zlg/3DGS/drivestudio/data/waymo/processed/training/016"
output_root = '/home/ps/zlg/3DGS/rainy_street/dataset/waymo_16/sparse/0/'
extrinsics_dir = os.path.join(data_root, "extrinsics")
intrinsics_dir = os.path.join(data_root, "intrinsics")
images_dir = os.path.join(data_root, "images")
ego_pose_dir = os.path.join(data_root, "ego_pose")

output_cameras_txt = os.path.join(output_root, "cameras.txt")
output_images_txt = os.path.join(output_root, "images.txt")

# 图像分辨率（Waymo 常见：1920x1280）
WIDTH, HEIGHT = 1920, 1280

# 只使用前三个相机
CAM_IDS = [0]

# Waymo -> OpenCV 坐标系变换（齐次）
DATASET2OPENCV = np.array([
    [ 0, -1,  0,  0],
    [ 0,  0, -1,  0],
    [ 1,  0,  0,  0],
    [ 0,  0,  0,  1]
])

# ----------------------------
# 1. 读取内参（仅 CAM_IDS）
# ----------------------------
intrinsics = {}
for cam_id in CAM_IDS:
    with open(os.path.join(intrinsics_dir, f"{cam_id}.txt"), "r") as f:
        lines = f.readlines()
        fx = float(lines[0].strip())
        fy = float(lines[1].strip())
        cx = float(lines[2].strip())
        cy = float(lines[3].strip())
        intrinsics[cam_id] = (fx, fy, cx, cy)

# ----------------------------
# 2. 读取相机到自车的外参（T_ego <- cam），并转为 OpenCV 坐标系
# ----------------------------
cam_T_ego = {}  # T_ego_cv <- cam_cv (4x4)
for cam_id in CAM_IDS:
    with open(os.path.join(extrinsics_dir, f"{cam_id}.txt"), "r") as f:
        mat = []
        for line in f:
            row = list(map(float, line.strip().split()))
            mat.append(row)
        T_ego_cam_waymo = np.array(mat)  # Waymo: ego <- cam
        # 转换相机坐标系到 OpenCV（右乘 M.T）
        T_ego_cam_cv = T_ego_cam_waymo @ DATASET2OPENCV.T
        cam_T_ego[cam_id] = T_ego_cam_cv

# ----------------------------
# 3. 收集图像文件（格式: {frame}_{cam}.jpg）
# ----------------------------
image_files = glob.glob(os.path.join(images_dir, "*.jpg"))
frames = defaultdict(dict)

for img_path in image_files:
    basename = os.path.basename(img_path)
    name, ext = os.path.splitext(basename)
    if "_" not in name:
        continue
    parts = name.split("_")
    if len(parts) != 2:
        continue
    try:
        frame_id = int(parts[0])
        cam_id = int(parts[1])
        if cam_id in CAM_IDS:
            frames[frame_id][cam_id] = basename
    except ValueError:
        continue

if not frames:
    raise ValueError("No valid images found!")

frame_ids = sorted(frames.keys())
first_frame = frame_ids[0]

# ----------------------------
# 4. 加载 ego pose，以 first_frame 为原点，转为 OpenCV 相对世界坐标系
# ----------------------------
# 读取第一帧绝对位姿（Waymo）
first_ego_file = os.path.join(ego_pose_dir, f"{first_frame:03d}.txt")
if not os.path.exists(first_ego_file):
    raise FileNotFoundError(f"First ego pose missing: {first_ego_file}")

with open(first_ego_file, "r") as f:
    mat = [list(map(float, line.strip().split())) for line in f]
    T_world_ego_0_waymo = np.array(mat)  # 4x4

# 计算其逆（Waymo 坐标系下）
T_ego0_world_waymo = np.linalg.inv(T_world_ego_0_waymo)

# 构建每帧的相对 ego pose（OpenCV 坐标系）
ego_poses_rel_cv = {}
for frame_id in frame_ids:
    ego_file = os.path.join(ego_pose_dir, f"{frame_id:03d}.txt")
    if not os.path.exists(ego_file):
        raise FileNotFoundError(f"Ego pose file missing: {ego_file}")
    with open(ego_file, "r") as f:
        mat = [list(map(float, line.strip().split())) for line in f]
        T_world_ego_n_waymo = np.array(mat)

    # 相对位姿（Waymo）: T_rel = T_0^{-1} @ T_n
    T_rel_waymo = T_ego0_world_waymo @ T_world_ego_n_waymo

    # 转换到 OpenCV 坐标系（世界和 ego 都转）
    ego_poses_rel_cv[frame_id] = T_rel_waymo

# ----------------------------
# 5. 写 cameras.txt
# ----------------------------
os.makedirs(output_root, exist_ok=True)
with open(output_cameras_txt, "w") as f:
    f.write("# Camera list with one line of data per camera:\n")
    f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[fx, fy, cx, cy]\n")
    f.write(f"# Number of cameras: {len(CAM_IDS)}\n\n")
    for i, cam_id in enumerate(CAM_IDS):
        camera_id_colmap = i + 1
        fx, fy, cx, cy = intrinsics[cam_id]
        f.write(f"{camera_id_colmap} PINHOLE {WIDTH} {HEIGHT} {fx} {fy} {cx} {cy}\n")

# ----------------------------
# 6. 写 images.txt
# ----------------------------
cam_id_to_colmap = {cam_id: idx + 1 for idx, cam_id in enumerate(CAM_IDS)}

total_images = sum(len(cams) for cams in frames.values())
with open(output_images_txt, "w") as f:
    f.write("# Image list with two lines of data per image:\n")
    f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
    f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
    f.write(f"# Number of images: {total_images}\n\n")

    image_id = 1
    for frame_id in frame_ids:
        T_world_ego_cv = ego_poses_rel_cv[frame_id]  # OpenCV 相对世界 <- OpenCV ego
        for cam_id in sorted(frames[frame_id].keys()):
            if cam_id not in CAM_IDS:
                continue
            img_name = frames[frame_id][cam_id]
            T_ego_cam_cv = cam_T_ego[cam_id]  # OpenCV ego <- OpenCV cam

            # 合成：OpenCV world (relative to frame0) <- OpenCV cam
            T_world_cam = T_world_ego_cv @ T_ego_cam_cv

            R_wc = T_world_cam[:3, :3]
            t_wc = T_world_cam[:3, 3]

            # COLMAP uses: X_cam = R_cw @ X_world + t_cw
            R_cw = R_wc.T
            t_cw = -R_cw @ t_wc

            # Convert to quaternion [qw, qx, qy, qz]
            quat = R_scipy.from_matrix(R_cw).as_quat()  # [qx, qy, qz, qw]
            qvec = np.array([quat[3], quat[0], quat[1], quat[2]])

            camera_id_colmap = cam_id_to_colmap[cam_id]
            q_str = " ".join(f"{v:.15g}" for v in qvec)
            t_str = " ".join(f"{v:.15g}" for v in t_cw)
            f.write(f"{image_id} {q_str} {t_str} {camera_id_colmap} {img_name}\n")
            f.write("\n")  # no 2D-3D matches
            image_id += 1

print(f"✅ Done! Processed only cameras: {CAM_IDS}")
print(f"  cameras.txt -> {output_cameras_txt}")
print(f"  images.txt  -> {output_images_txt}")
print(f"  Total images: {total_images}")
print(f"  World origin set to frame_id = {first_frame}")