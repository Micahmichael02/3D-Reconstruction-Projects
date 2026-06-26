#%% 1. Imports
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from transformers import GLPNImageProcessor, GLPNForDepthEstimation
import open3d as o3d
from matplotlib import pyplot as plt
import math

#%% 2. Parameters
EDITABLE_IMAGES_DIR = [] #r"C:\Users\user\OneDrive\Pictures\data2"
EDITABLE_IMAGE_FILES = r"C:\Users\user\OneDrive\Pictures\3data" # optional explicit list of 3 files, else first 3 in folder
EDITABLE_OUTPUT_MESH = r"three_view_mesh.ply"
EDITABLE_OUTPUT_PLY = r"three_view_points.ply"
EDITABLE_FX = 500.0
EDITABLE_FY = 500.0
EDITABLE_TARGET_H = 480
EDITABLE_DEPTH_TRUNC = 3.0
EDITABLE_VOXEL = 0.004
EDITABLE_PAD = 16
EDITABLE_YAWS_DEG = [0.0, 120.0, 240.0]
EDITABLE_RADIUS = 1.0
EDITABLE_HEIGHT = 0.0
EDITABLE_DEPTH_MASK_Q = 0.7
EDITABLE_SAMPLE_POINTS = 120000
EDITABLE_SHOW = True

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

def mask_depth_by_quantile(depth, q):
    v = depth[depth > 0]
    if v.size == 0:
        return depth
    t = float(np.quantile(v, q))
    d2 = depth.copy()
    d2[d2 > t] = 0.0
    return d2

def make_rgbd(im, depth, pad, depth_trunc):
    color_np = np.array(im).astype(np.uint8)
    color_np = color_np[pad:-pad, pad:-pad]
    color_np = np.ascontiguousarray(color_np)
    depth_c = np.ascontiguousarray(depth)
    color_o3d = o3d.geometry.Image(color_np)
    depth_o3d = o3d.geometry.Image(depth_c)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, depth_o3d, depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False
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

def yaw_to_pose(deg, radius=1.0, height=0.0):
    th = math.radians(deg)
    eye = (radius * math.cos(th), height, radius * math.sin(th))
    return look_at(eye, (0.0, 0.0, 0.0))

def collect_three_images(images_dir, override_files):
    if override_files and len(override_files) == 3:
        return [Path(f) for f in override_files]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    paths = [p for p in Path(images_dir).iterdir() if p.is_file() and p.suffix.lower() in exts]
    paths.sort()
    if len(paths) < 3:
        raise RuntimeError("need at least three images")
    return paths[:3]

#%% 4. Run TSDF Mesh + Points
device = torch.device("cpu")
processor = GLPNImageProcessor.from_pretrained("vinvino02/glpn-nyu")
model = GLPNForDepthEstimation.from_pretrained("vinvino02/glpn-nyu").to(device).eval()
paths = collect_three_images(EDITABLE_IMAGES_DIR, EDITABLE_IMAGE_FILES)
poses = [yaw_to_pose(a, radius=EDITABLE_RADIUS, height=EDITABLE_HEIGHT) for a in EDITABLE_YAWS_DEG[:3]]
tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
    voxel_length=EDITABLE_VOXEL,
    sdf_trunc=EDITABLE_VOXEL * 5.0,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
)
for p, T in zip(paths, poses):
    im, _, _ = load_image_resize_crop(str(p), target_h=EDITABLE_TARGET_H, pad=EDITABLE_PAD)
    d = predict_depth(processor, model, im, EDITABLE_PAD)
    d = mask_depth_by_quantile(d, EDITABLE_DEPTH_MASK_Q)
    rgbd, w, h = make_rgbd(im, d, EDITABLE_PAD, EDITABLE_DEPTH_TRUNC)
    K = intrinsics(w, h, EDITABLE_FX, EDITABLE_FY)
    tsdf.integrate(rgbd, K, T)
mesh = tsdf.extract_triangle_mesh()
mesh.compute_vertex_normals()
flip = np.array([[1.0, 0.0, 0.0, 0.0],
                 [0.0, -1.0, 0.0, 0.0],
                 [0.0, 0.0, -1.0, 0.0],
                 [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
mesh.transform(flip)
o3d.io.write_triangle_mesh(EDITABLE_OUTPUT_MESH, mesh)
pcd = mesh.sample_points_poisson_disk(number_of_points=EDITABLE_SAMPLE_POINTS)
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
o3d.io.write_point_cloud(EDITABLE_OUTPUT_PLY, pcd)
if EDITABLE_SHOW:
    o3d.visualization.draw_geometries([mesh])
    o3d.visualization.draw_geometries([pcd])
im0, _, _ = load_image_resize_crop(str(paths[0]), target_h=EDITABLE_TARGET_H, pad=EDITABLE_PAD)
depth0 = predict_depth(processor, model, im0, EDITABLE_PAD)
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(np.array(im0)[EDITABLE_PAD:-EDITABLE_PAD, EDITABLE_PAD:-EDITABLE_PAD])
plt.axis("off")
plt.title("Image")
plt.subplot(1, 2, 2)
plt.imshow(depth0, cmap="plasma")
plt.axis("off")
plt.title("Depth")
plt.tight_layout()
plt.show()


# %%
