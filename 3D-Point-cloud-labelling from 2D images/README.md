# 🎨 3D Point Cloud Labelling from 2D Images

> Paint semantic labels on 2D photos, project them into 3D, and fuse multi-frame masks into one cleanly labelled point cloud — exported as `.ply` and `.glb`.

---

## 📸 Example: Multi-Class Segmentation in 3D

![Multi-class 3D segmentation example](../assets/h4-abhi.gif)

*No labelled examples are bundled with this script yet — the animation above (from the shared [`assets/`](../assets/) folder) illustrates the kind of multi-class, color-coded 3D segmentation this pipeline produces.*

---

## What This Does

Most 3D segmentation tools need a network trained on labelled 3D data, which is expensive to collect. This script flips the problem: label the **2D images** instead (fast, intuitive, pixel-painting) and let camera geometry carry those labels into 3D.

Given a multi-view 3D reconstruction (point cloud + per-frame depth, camera intrinsics/extrinsics, and source images), the pipeline:

1. **Loads** a prior reconstruction (`reconstruction_data.npz`) — the same output format produced by the [`3d-reconstruction-depth-anything-main`](../3d-reconstruction-depth-anything-main/) pipeline.
2. **Paints HD masks** on one or more source frames via an interactive multi-class painting tool.
3. **Projects** each 2D mask into 3D using the frame's depth map + camera intrinsics/extrinsics (pinhole back-projection).
4. **Fuses labels across frames** with a memory-efficient, batched KD-tree nearest-neighbor search, propagating labels from painted points to nearby unlabelled points (majority vote over neighbors).
5. **Filters by camera distance** to discard noisy far-field labels.
6. **Visualizes** before/after label coverage and prints fusion statistics (points labelled per class, % scene coverage).
7. **Exports** the final labelled point cloud as a colored `.ply` (with a custom `segment_label` vertex property) and as a semantic `.glb` scene (with camera frustums) for browser/AR viewing.

---

## Pipeline Architecture

```
reconstruction_data.npz (depth, conf, intrinsics, extrinsics, points_3d, colors_3d, processed_images)
     │
     ▼
[1] Interactive HD Mask Painting        ← paint_mask_hd() / mask_multiple_images_hd()
     │
     ▼
[2] 2D Mask → 3D Projection             ← pinhole back-projection per frame, confidence-filtered
     │
     ▼
[3] Multi-Frame Label Assembly          ← KD-tree match against full scene (1cm tolerance)
     │
     ▼
[4] Smart Label Fusion                  ← camera-distance filtering + batched KNN majority vote
     │
     ▼
[5] Visualization                       ← before/after label coverage, per-class stats
     │
     ▼
[6] Export                              ← labelled .ply (segment_label property) + semantic .glb
```

---

## Requirements

```bash
pip install numpy open3d matplotlib scipy trimesh opencv-python
```

| Package | Role |
|---|---|
| `open3d` | Point cloud I/O, KD-tree visualization, normal estimation |
| `numpy` | Array math, back-projection |
| `scipy` | `KDTree` / `cKDTree` for nearest-neighbor label matching |
| `matplotlib` | Mask/overlay visualization |
| `trimesh` | GLB scene export with camera frustums |
| `opencv-python` | Listed in `requirements.txt` (used by the painting tool) |

> **Companion dependency:** the script imports `paint_mask_hd` and `mask_multiple_images_hd` from a local module named `interactive_painting.py`. This module is **not included** in this folder — it's your interactive brush/mask-painting tool (e.g. an OpenCV or matplotlib-based UI for drawing class labels on an image). Add your own `interactive_painting.py` next to the script, exposing those two functions, before running the pipeline.

---

## 🗂️ Project Structure

```
3D-Point-cloud-labelling from 2D images/
├── 3D-point_cloud-labelling_2d_img.py   # Main pipeline (cell-based, run in VS Code/Jupyter)
├── requirements.txt
└── README.md
```

Expected input/output layout (relative to the script, matching the upstream reconstruction project):

```
../DATA/<SCENE>/                         # Source images
../RESULTS/<SCENE>/
├── reconstruction_data.npz              # Input: prior 3D reconstruction
├── masks/                               # Created automatically
├── smart_fused_labels-v2.ply            # Output: labelled point cloud
└── semantic_scene.glb                   # Output: labelled GLB scene
```

---

## Usage

1. Generate a reconstruction with [`3d-reconstruction-depth-anything-main`](../3d-reconstruction-depth-anything-main/) (or any pipeline that saves a compatible `reconstruction_data.npz`).
2. Set the scene name at the top of the script:
   ```python
   SCENE = "CAR"
   results_dir = f"../RESULTS/{SCENE}"
   ```
3. Provide your own `interactive_painting.py` implementing `paint_mask_hd()` and `mask_multiple_images_hd()`.
4. Run the script cell-by-cell (it's structured with `#%%` Jupyter-style cells) in VS Code, PyCharm, or Spyder — or execute top-to-bottom as a plain script.
5. Paint your class labels when prompted, close each Open3D viewer window to advance to the next step.

---

## Key Parameters

| Parameter | Location | Default | Effect |
|---|---|---|---|
| `num_classes` | HD masking | 5 | Number of paintable label classes |
| `target_height` | HD masking | 1080 | Resolution the painting canvas is upsampled to |
| `conf_thresh` | 3D projection | 0.4–0.5 | Minimum reconstruction confidence to trust a pixel's depth |
| `max_distance` | Label fusion | 0.05 m | Neighborhood radius for propagating labels to unlabelled points |
| `max_camera_dist` | Label fusion | 5.0 m | Discards labels on points farther than this from any camera |
| `min_neighbors` | Label fusion | 3 | Minimum labelled neighbors required to propagate a label |
| `batch_size` | Label fusion | 50,000–100,000 | Points processed per batch (lower if memory-constrained) |

---

## Output

- **`smart_fused_labels-v2.ply`** — binary PLY with `x, y, z, red, green, blue, segment_label` per vertex
- **`semantic_scene.glb`** — browser/AR-ready scene: labelled point cloud (as oriented micro-triangles so normals are preserved) + colored camera frustums per view
- **Console statistics** — per-class point counts before/after fusion and overall scene label coverage %

---

## Known Limitations

- Requires the `interactive_painting` module to be supplied separately — there is no headless/automatic labelling mode.
- Label fusion is a nearest-neighbor heuristic, not a learned model — thin or occluded structures can leak labels across class boundaries.
- Designed around the `reconstruction_data.npz` schema from the Depth-Anything-3 pipeline; adapting to a different upstream reconstruction format requires matching its `depth`, `conf`, `intrinsics`, `extrinsics`, `points_3d`, and `colors_3d` arrays.

---

## Author

**Michael Chukwuemeka Micah**
- GitHub: [Micahmichael03](https://github.com/Micahmichael03)
- LinkedIn: [michael-micah003](https://linkedin.com/in/michael-micah003)
- Email: makoflash05@gmail.com
