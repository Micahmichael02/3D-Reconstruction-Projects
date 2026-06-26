#%% 1. Imports
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import GLPNImageProcessor, GLPNForDepthEstimation
import open3d as o3d
from matplotlib import pyplot as plt

#%% 2. Parameters
EDITABLE_IMAGES_DIR = r"C:\Users\user\OneDrive\Pictures\data2"
EDITABLE_OUTPUT_PLY = r"point_360.ply"
EDITABLE_FX = 500.0
EDITABLE_FY = 500.0
EDITABLE_TARGET_H = 480
EDITABLE_DEPTH_TRUNC = 5.0
EDITABLE_VOXEL_SIZE = 0.005
EDITABLE_NB_NEIGHBORS = 20
EDITABLE_STD_RATIO = 2.0
EDITABLE_POSE_MODE = "turntable"
EDITABLE_POSES_FILE = None
EDITABLE_RADIUS = 1.0
EDITABLE_HEIGHT = 0.0
EDITABLE_NO_VIEW = False
EDITABLE_CLEAN_MODE = "both"
EDITABLE_RADIUS_NB_POINTS = 16
EDITABLE_RADIUS_R = 0.02
EDITABLE_KEEP_LARGEST = True
EDITABLE_CLUSTER_EPS = 0.02
EDITABLE_CLUSTER_MIN_POINTS = 30
EDITABLE_CROP_RADIUS = 0.0

#%% 3. Helpers
def load_image_resize_crop(path, target_h=480, pad=16):
    im = Image.open(path).convert("RGB")
    h = min(target_h, im.height)
    h -= h % 32
    w = int(h * im.width / im.height)
    d = w % 32
    w = w - d if d < 16 else w + 32 - d
    im = im.resize((w, h))
    return im, (w, h), pad


def predict_depth(processor, model, im, pad):
    with torch.no_grad():
        inputs = processor(images=im, return_tensors="pt")
        out = model(**inputs).predicted_depth.squeeze().cpu().numpy().astype(np.float32)
    depth = out[pad:-pad, pad:-pad]
    return depth


def make_rgbd(im, depth, pad, depth_trunc):
    color_np = np.array(im).astype(np.uint8)
    color_np = color_np[pad:-pad, pad:-pad]
    color_np = np.ascontiguousarray(color_np)
    depth_c = np.ascontiguousarray(depth)
    color_o3d = o3d.geometry.Image(color_np)
    depth_o3d = o3d.geometry.Image(depth_c)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d,
        depth_o3d,
        depth_scale=1.0,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )
    return rgbd, color_np.shape[1], color_np.shape[0]


def intrinsics(w, h, fx, fy):
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(w, h, fx, fy, w / 2.0, h / 2.0)
    return intr


def look_at(eye, center, up=(0.0, 1.0, 0.0)):
    e = np.asarray(eye, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    f = c - e
    f /= np.linalg.norm(f) + 1e-9
    u = u / (np.linalg.norm(u) + 1e-9)
    s = np.cross(f, u)
    s /= np.linalg.norm(s) + 1e-9
    u2 = np.cross(s, f)
    R = np.stack([s, u2, f], axis=1)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = e
    return T


def turntable_poses(n, radius=1.0, height=0.0, center=(0.0, 0.0, 0.0)):
    poses = []
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        eye = (radius * math.cos(theta), height, radius * math.sin(theta))
        poses.append(look_at(eye, center))
    return poses


def load_poses_json(json_path, image_dir):
    p = Path(json_path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = {}
    for item in data:
        fp = item.get("file") or item.get("image") or ""
        m = item.get("extrinsic")
        if isinstance(m, list) and len(m) == 16:
            M = np.array(m, dtype=np.float64).reshape(4, 4)
        elif isinstance(m, list) and len(m) == 4 and all(isinstance(row, list) and len(row) == 4 for row in m):
            M = np.array(m, dtype=np.float64)
        else:
            continue
        mapping[Path(fp).name] = M
    files = sorted([p for p in Path(image_dir).iterdir() if p.is_file()])
    poses = []
    for fpath in files:
        M = mapping.get(fpath.name)
        if M is not None:
            poses.append(M)
    if len(poses) != len(files):
        raise RuntimeError("poses.json does not cover all images")
    return poses


def collect_images(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    paths = [p for p in Path(image_dir).iterdir() if p.is_file() and p.suffix.lower() in exts]
    paths.sort()
    if not paths:
        raise RuntimeError("no images found")
    return paths


def build_point_cloud(paths, poses, fx, fy, target_h, depth_trunc, voxel_size, nb_neighbors, std_ratio, device,
                      clean_mode="both", radius_nb_points=16, radius_r=0.02, keep_largest=True,
                      cluster_eps=0.02, cluster_min_points=30, crop_radius=0.0):
    processor = GLPNImageProcessor.from_pretrained("vinvino02/glpn-nyu")
    model = GLPNForDepthEstimation.from_pretrained("vinvino02/glpn-nyu").to(device).eval()
    pad = 16
    pcd_all = None
    for idx, (ipath, T) in enumerate(zip(paths, poses)):
        im, _, _ = load_image_resize_crop(str(ipath), target_h=target_h, pad=pad)
        depth = predict_depth(processor, model, im, pad)
        rgbd, w, h = make_rgbd(im, depth, pad, depth_trunc)
        intr = intrinsics(w, h, fx, fy)
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr)
        pcd.transform(T)
        if pcd_all is None:
            pcd_all = pcd
        else:
            pcd_all += pcd
    flip = np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, -1.0, 0.0, 0.0],
                     [0.0, 0.0, -1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    pcd_all.transform(flip)
    if voxel_size > 0:
        pcd_all = pcd_all.voxel_down_sample(voxel_size=voxel_size)
    if clean_mode in ("statistical", "both"):
        pcd_all, _ = pcd_all.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    if clean_mode in ("radius", "both"):
        pcd_all, _ = pcd_all.remove_radius_outlier(nb_points=radius_nb_points, radius=radius_r)
    if crop_radius > 0.0:
        pts = np.asarray(pcd_all.points)
        center = pts.mean(axis=0)
        d = np.linalg.norm(pts - center, axis=1)
        idx = np.where(d <= crop_radius)[0].tolist()
        pcd_all = pcd_all.select_by_index(idx)
    if keep_largest:
        labels = np.array(pcd_all.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points))
        if labels.size > 0 and labels.max() >= 0:
            counts = np.bincount(labels[labels >= 0])
            largest = counts.argmax()
            keep = np.where(labels == largest)[0].tolist()
            pcd_all = pcd_all.select_by_index(keep)
    return pcd_all


#%% 4. Run Pipeline (Cell)
if 'get_ipython' in globals():
    try:
        _device = torch.device("cpu")
        _paths = collect_images(EDITABLE_IMAGES_DIR)
        if EDITABLE_POSE_MODE == "file" and EDITABLE_POSES_FILE:
            _poses = load_poses_json(EDITABLE_POSES_FILE, EDITABLE_IMAGES_DIR)
        else:
            _poses = turntable_poses(len(_paths), radius=EDITABLE_RADIUS, height=EDITABLE_HEIGHT, center=(0.0, 0.0, 0.0))
        _pcd = build_point_cloud(
            paths=_paths,
            poses=_poses,
            fx=EDITABLE_FX,
            fy=EDITABLE_FY,
            target_h=EDITABLE_TARGET_H,
            depth_trunc=EDITABLE_DEPTH_TRUNC,
            voxel_size=EDITABLE_VOXEL_SIZE,
            nb_neighbors=EDITABLE_NB_NEIGHBORS,
            std_ratio=EDITABLE_STD_RATIO,
            device=_device,
            clean_mode=EDITABLE_CLEAN_MODE,
            radius_nb_points=EDITABLE_RADIUS_NB_POINTS,
            radius_r=EDITABLE_RADIUS_R,
            keep_largest=EDITABLE_KEEP_LARGEST,
            cluster_eps=EDITABLE_CLUSTER_EPS,
            cluster_min_points=EDITABLE_CLUSTER_MIN_POINTS,
            crop_radius=EDITABLE_CROP_RADIUS,
        )
        o3d.io.write_point_cloud(EDITABLE_OUTPUT_PLY, _pcd)
        if not EDITABLE_NO_VIEW:
            o3d.visualization.draw_geometries([_pcd])
        _im0, _, _ = load_image_resize_crop(str(_paths[0]), target_h=EDITABLE_TARGET_H, pad=16)
        _processor = GLPNImageProcessor.from_pretrained("vinvino02/glpn-nyu")
        _model = GLPNForDepthEstimation.from_pretrained("vinvino02/glpn-nyu").to(_device).eval()
        _depth0 = predict_depth(_processor, _model, _im0, 16)
        _color0 = np.array(_im0)[16:-16, 16:-16]
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(_color0)
        plt.axis("off")
        plt.title("Image")
        plt.subplot(1, 2, 2)
        plt.imshow(_depth0, cmap="plasma")
        plt.axis("off")
        plt.title("Depth")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default=EDITABLE_IMAGES_DIR)
    ap.add_argument("--output", default=EDITABLE_OUTPUT_PLY)
    ap.add_argument("--fx", type=float, default=500.0)
    ap.add_argument("--fy", type=float, default=500.0)
    ap.add_argument("--target_h", type=int, default=480)
    ap.add_argument("--depth_trunc", type=float, default=5.0)
    ap.add_argument("--voxel_size", type=float, default=0.005)
    ap.add_argument("--nb_neighbors", type=int, default=20)
    ap.add_argument("--std_ratio", type=float, default=2.0)
    ap.add_argument("--pose_mode", choices=["turntable", "file"], default="turntable")
    ap.add_argument("--poses_file", default=None)
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--height", type=float, default=0.0)
    ap.add_argument("--no_view", action="store_true")
    ap.add_argument("--clean_mode", choices=["none", "statistical", "radius", "both"], default=EDITABLE_CLEAN_MODE)
    ap.add_argument("--radius_nb_points", type=int, default=EDITABLE_RADIUS_NB_POINTS)
    ap.add_argument("--radius_r", type=float, default=EDITABLE_RADIUS_R)
    ap.add_argument("--keep_largest", action="store_true", default=EDITABLE_KEEP_LARGEST)
    ap.add_argument("--cluster_eps", type=float, default=EDITABLE_CLUSTER_EPS)
    ap.add_argument("--cluster_min_points", type=int, default=EDITABLE_CLUSTER_MIN_POINTS)
    ap.add_argument("--crop_radius", type=float, default=EDITABLE_CROP_RADIUS)
    args = ap.parse_args()

    device = torch.device("cpu")
    paths = collect_images(args.images_dir)
    if args.pose_mode == "file":
        if not args.poses_file:
            raise RuntimeError("poses_file required for pose_mode=file")
        poses = load_poses_json(args.poses_file, args.images_dir)
    else:
        poses = turntable_poses(len(paths), radius=args.radius, height=args.height, center=(0.0, 0.0, 0.0))
    pcd = build_point_cloud(
        paths=paths,
        poses=poses,
        fx=args.fx,
        fy=args.fy,
        target_h=args.target_h,
        depth_trunc=args.depth_trunc,
        voxel_size=args.voxel_size,
        nb_neighbors=args.nb_neighbors,
        std_ratio=args.std_ratio,
        device=device,
        clean_mode=args.clean_mode,
        radius_nb_points=args.radius_nb_points,
        radius_r=args.radius_r,
        keep_largest=args.keep_largest,
        cluster_eps=args.cluster_eps,
        cluster_min_points=args.cluster_min_points,
        crop_radius=args.crop_radius,
    )
    o3d.io.write_point_cloud(args.output, pcd)
    if not args.no_view:
        o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    main()

# %%
