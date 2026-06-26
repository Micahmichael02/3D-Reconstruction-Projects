# 📐 Camera Calibration + Depth Estimation 3D Reconstruction

> Three ways to turn ordinary photos into metric-aware 3D: **calibrate** with a checkerboard, **stitch** into a panorama, or go **direct** — all powered by MiDaS monocular depth estimation.

---

## 📸 Example: Calibrated Volumetric Reconstruction

![Calibrated 3D reconstruction example](../assets/pre-1.gif)

*No sample outputs are bundled with this script yet — the CT-style volumetric render above (from the shared [`assets/`](../assets/) folder) illustrates the metric-accuracy use case this pipeline's "medical" application mode targets.*

---

## What This Does

Monocular depth estimation alone (see [`3d models from 2d images`](../3d%20models%20from%202d%20images/)) gives you *relative* depth — good for visualization, not for measurement. This script adds the missing piece: **camera calibration**, so back-projected 3D points are metric-accurate rather than approximate.

It supports three pipeline modes:

| Mode | What It Does | Best For |
|---|---|---|
| `calibrate` | Calibrates intrinsics + distortion from checkerboard photos, undistorts scene images, then runs per-image MiDaS depth + back-projection | Metric-accurate reconstruction (medical, AV, construction, e-commerce) |
| `stitch` | Stitches overlapping images into a panorama (OpenCV `Stitcher`), estimates virtual intrinsics, runs depth on the panorama | Architectural walkthroughs, real estate, wide scenes — no calibration target needed |
| `direct` | Skips calibration/stitching, assumes a pinhole camera from a given horizontal field-of-view | Quick tests when you don't have a checkerboard or overlapping images |

All three modes converge on the same shared post-processing: cleaning, Tesla-style coloring, Poisson surface meshing, and GLB/PLY export.

---

## Pipeline Architecture

```
Mode A — Calibrate                      Mode B — Stitch
┌─────────────────────────┐             ┌─────────────────────────┐
│ Checkerboard photos     │             │ Overlapping photos      │
│  → cv2.calibrateCamera  │             │  → cv2.Stitcher          │
│  → camera_matrix,       │             │  → panorama + virtual    │
│     dist_coeffs         │             │     intrinsics (90° HFOV)│
└────────────┬────────────┘             └────────────┬────────────┘
             │                                       │
             ▼                                       ▼
   Undistort scene images                  MiDaS depth on panorama
             │                                       │
             └───────────────┬───────────────────────┘
                             ▼
              MiDaS Depth Estimation (per image)
                             │
                             ▼
        Calibrated Back-Projection → 3D point cloud
                             │
                             ▼
       Voxel Downsample + Statistical Outlier Removal
                             │
                             ▼
         Tesla-Style Coloring (height/rgb/distance/normals)
                             │
                             ▼
            Poisson Surface Mesh Reconstruction
                             │
                             ▼
                  Export → PLY (cloud) + GLB (mesh)
```

---

## How Calibration Improves Accuracy

A real lens introduces radial/tangential distortion — straight lines bow outward or inward near the frame edges. `calibrate_camera()` photographs a printed checkerboard from 15–25 angles and solves for:

- **Camera matrix** `K = [[fx,0,cx],[0,fy,cy],[0,0,1]]` — focal lengths and principal point
- **Distortion coefficients** `[k1, k2, p1, p2, k3]` — radial and tangential distortion

Without calibration, back-projection uses guessed intrinsics and warped geometry. With it, images are undistorted first (`cv2.undistort`), so the pinhole back-projection formula `x = (u−cx)·depth/fx` is geometrically accurate — the difference between "looks like 3D" and "measures like 3D".

Calibration is cached to `camera_calibration.npz` so you only need to calibrate once per camera.

---

## Requirements

```bash
pip install opencv-python numpy open3d torch torchvision trimesh matplotlib pillow scipy
```

| Package | Role |
|---|---|
| `opencv-python` | Checkerboard detection, calibration, undistortion, panorama stitching |
| `torch` / `torchvision` | Runs MiDaS depth estimation (downloaded via `torch.hub`) |
| `open3d` | Point cloud cleaning, normal estimation, Poisson meshing |
| `trimesh` | GLB export |
| `scipy` | KD-tree for mesh color transfer |
| `matplotlib` | Depth visualization and Tesla-style colormaps |

> MiDaS model weights (`MiDaS_small`, `DPT_Hybrid`, or `DPT_Large`) download automatically from `intel-isl/MiDaS` on first run.

---

## Usage

### Mode A — Calibrated Reconstruction

```python
PIPELINE_MODE = "calibrate"
CALIBRATION_IMAGE_FOLDER = "calibration_images/"   # 15–25 checkerboard photos
SCENE_IMAGE_FOLDER = "scene_images/"               # Photos to reconstruct
```

1. Print a checkerboard ([calib.io](https://calib.io/pages/camera-calibration-tools)) and set `CHECKERBOARD_COLS`/`ROWS`/`SQUARE_SIZE_MM` to match it.
2. Photograph it from 15–25 angles, place those photos in `CALIBRATION_IMAGE_FOLDER`.
3. Place your scene photos in `SCENE_IMAGE_FOLDER`.
4. Run: `python script2_calibrated_depth.py`

### Mode B — Stitched Panorama

```python
PIPELINE_MODE = "stitch"
SCENE_IMAGE_FOLDER = "scene_images/"   # 30–50% overlap between images
```

### Mode C — Direct (No Calibration)

```python
PIPELINE_MODE = "direct"
HFOV_DEG = 65.0   # Set to your camera's horizontal field of view
```

View exported `.glb` results at [gltf-viewer.donmccurdy.com](https://gltf-viewer.donmccurdy.com).

---

## Key Parameters

| Parameter | Default | Effect |
|---|---|---|
| `APPLICATION_MODE` | `"general"` | Auto-tunes coloring/mesh settings: `general`, `architectural`, `medical`, `ecommerce`, `autonomous`, `construction` |
| `DEPTH_MODEL` | `"MiDaS_small"` | `MiDaS_small` (fast) → `DPT_Large` (best quality, slowest) |
| `VOXEL_SIZE` | `0.02` | Downsampling resolution (meters) |
| `SOR_NB_NEIGHBORS` / `SOR_STD_RATIO` | `20` / `2.0` | Statistical outlier removal strictness |
| `COLOR_MODE` | `"height"` | `height`, `rgb`, `distance`, or `normals` |
| `POISSON_DEPTH` | `9` | Mesh detail (8=fast/rough, 10–11=high detail) |
| `EXPORT_PLY` / `EXPORT_GLB` / `EXPORT_OBJ` | `True` / `True` / `False` | Which output formats to write |

---

## 🗂️ Project Structure

```
calibrated_depth/
├── script2_calibrated_depth.py   # Main pipeline (all 3 modes)
├── images/                        # (empty) — place reference/sample images here
└── README.md
```

Generated at runtime (not pre-populated):
```
output_script2/
├── camera_calibration.npz          # Cached calibration (Mode A)
├── undistorted/                    # Undistorted scene images (Mode A)
├── depth_visualization.png         # Original vs. depth map comparison
├── calibrated_reconstruction_pointcloud.ply
└── calibrated_reconstruction_surface.glb
```

---

## Output

```
======================================================================
  Complete
======================================================================
  Mode          : calibrate
  Total time    : 4.2 min
  Points        : 812,340
  Triangles     : 96,221
  Output folder : .../output_script2
  View GLB at: https://gltf-viewer.donmccurdy.com
```

---

## Known Limitations

- **Stitching mode loses per-image camera poses** — the virtual intrinsics for a panorama are estimated (assumed 90° HFOV), so depth in that mode is approximate, not metric.
- **Direct mode's HFOV is a guess** — accuracy depends on how closely `HFOV_DEG` matches your actual camera.
- **Multi-image calibrated mode has no inter-frame pose alignment** — each image's point cloud is generated independently in its own camera frame and simply concatenated; for multi-view ICP alignment, see [`sfm_reconstruction`](../sfm_reconstruction/).
- Reprojection error above ~1.0px during calibration suggests adding more/better checkerboard photos.

---

## Author

**Michael Chukwuemeka Micah** — Professional Computer Vision Pipeline
- GitHub: [Micahmichael03](https://github.com/Micahmichael03)
- LinkedIn: [michael-micah003](https://linkedin.com/in/michael-micah003)
- Email: makoflash05@gmail.com
