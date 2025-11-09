#!/usr/bin/env python3
"""
Mixar / SeamGPT – Mesh Normalization, Quantization, and Error Analysis
Tasks implemented (per PDF):
- Task 1: load .obj, print stats (count, min/max/mean/std per axis)
- Task 2: Min–Max + Unit-Sphere normalization; quantize with 1024 bins
- Task 3: dequantize + denormalize; MAE/MSE/RMSE + per-axis errors; plots

Notes:
- Min–Max: x' = (x - x_min) / (x_max - x_min)  (range [0,1])  [PDF Key Concepts]  # :contentReference[oaicite:1]{index=1}
- Unit Sphere: center at centroid, scale by max ||v|| so all points fit in radius 1 # :contentReference[oaicite:2]{index=2}
- Quantization: q = int(x' * (bins-1)), dequant: x'' = q/(bins-1)                 # :contentReference[oaicite:3]{index=3}
"""
import argparse, os, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import trimesh
import open3d as o3d

# --------------------- IO utilities ---------------------
def load_trimesh_any(path: Path) -> trimesh.Trimesh | None:
    """Load OBJ that may be a Scene; merge to a single Trimesh."""
    m = trimesh.load(str(path), force='mesh', skip_materials=True)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(m.dump())
    if not isinstance(m, trimesh.Trimesh):
        return None
    return m

def save_mesh(vertices: np.ndarray, faces: np.ndarray | None, out_path: Path):
    """
    Save as PLY. If faces are missing/empty, save a point cloud.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if faces is not None and len(faces) > 0:
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(faces.astype(np.int32))
        )
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out_path), mesh, write_vertex_normals=True)
    else:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(vertices))
        o3d.io.write_point_cloud(str(out_path), pcd)

# --------------------- stats & errors ---------------------
def axis_stats(vertices: np.ndarray) -> dict:
    stats = {}
    for i, ax in enumerate("xyz"):
        col = vertices[:, i]
        stats[f"{ax}_min"]  = float(np.min(col))
        stats[f"{ax}_max"]  = float(np.max(col))
        stats[f"{ax}_mean"] = float(np.mean(col))
        stats[f"{ax}_std"]  = float(np.std(col))
    return stats

def errors(original: np.ndarray, recon: np.ndarray) -> dict:
    diffs = original - recon
    per_axis_mae = np.mean(np.abs(diffs), axis=0)
    mae = float(np.mean(np.linalg.norm(diffs, axis=1)))
    mse = float(np.mean(np.sum(diffs**2, axis=1)))
    rmse = float(math.sqrt(mse))
    maxerr = float(np.max(np.linalg.norm(diffs, axis=1)))
    return {
        "MAE": mae, "MSE": mse, "RMSE": rmse, "MaxError": maxerr,
        "MAE_x": float(per_axis_mae[0]),
        "MAE_y": float(per_axis_mae[1]),
        "MAE_z": float(per_axis_mae[2]),
    }

def plot_axis_errors(err: dict, title: str, out_png: Path):
    vals = [err["MAE_x"], err["MAE_y"], err["MAE_z"]]
    plt.figure(figsize=(5,4))
    plt.bar(["x","y","z"], vals)
    plt.ylabel("Per-axis MAE")
    plt.title(title)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

# --------------------- normalization ---------------------
def normalize_minmax(vertices: np.ndarray):
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    denom = np.where((vmax - vmin) == 0, 1.0, (vmax - vmin))
    norm = (vertices - vmin) / denom          # in [0,1]
    params = {"type": "minmax", "vmin": vmin, "vmax": vmax, "denom": denom}
    return norm, params

def denormalize_minmax(normed: np.ndarray, params):
    vmin = params["vmin"]; denom = params["denom"]
    return normed * denom + vmin

def normalize_unitsphere(vertices: np.ndarray):
    centroid = vertices.mean(axis=0)
    centered = vertices - centroid
    scale = np.max(np.linalg.norm(centered, axis=1))
    scale = 1.0 if not np.isfinite(scale) or scale == 0 else scale
    norm = centered / scale                   # roughly in [-1,1]
    params = {"type": "unitsphere", "centroid": centroid, "scale": scale}
    return norm, params

def denormalize_unitsphere(normed: np.ndarray, params):
    return normed * params["scale"] + params["centroid"]

# --------------------- quantization ---------------------
def quantize_0_1(normed_0_1: np.ndarray, bins: int) -> np.ndarray:
    q = np.rint(normed_0_1 * (bins - 1)).astype(np.int32)
    return np.clip(q, 0, bins-1)

def dequantize_to_0_1(q: np.ndarray, bins: int) -> np.ndarray:
    return q.astype(np.float64) / (bins - 1)

# wrappers for two methods
def pipeline_minmax(vertices: np.ndarray, bins: int):
    # normalize to [0,1]
    norm, p = normalize_minmax(vertices)
    # quantize
    q = quantize_0_1(norm, bins)
    # dequantize to [0,1]
    deq = dequantize_to_0_1(q, bins)
    # denormalize back to original scale
    recon = denormalize_minmax(deq, p)
    return norm, q, deq, recon, p

def pipeline_unitsphere(vertices: np.ndarray, bins: int):
    # normalize to roughly [-1,1]; map to [0,1] to quantize
    norm, p = normalize_unitsphere(vertices)
    norm_01 = (norm + 1.0) * 0.5
    q = quantize_0_1(norm_01, bins)
    deq_01 = dequantize_to_0_1(q, bins)
    deq = deq_01 * 2.0 - 1.0          # back to [-1,1]
    recon = denormalize_unitsphere(deq, p)
    return norm, q, deq, recon, p

# --------------------- main runner ---------------------
def is_valid_obj(path: Path) -> bool:
    return path.suffix.lower() == ".obj" and not path.name.startswith("._") and path.stat().st_size > 512

def run(args):
    in_dir  = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = int(args.bins)

    # Task 1: global stats table
    overview_rows = []
    summary_rows  = []

    obj_paths = sorted([p for p in in_dir.iterdir() if is_valid_obj(p)])
    if not obj_paths:
        print(f"No valid OBJ files found in: {in_dir}")
        sys.exit(1)

    for obj_path in obj_paths:
        tm = load_trimesh_any(obj_path)
        if tm is None or tm.vertices is None or len(tm.vertices) == 0:
            print(f"Skipping empty/corrupt: {obj_path.name}")
            continue

        faces = tm.faces if (tm.faces is not None and len(tm.faces) > 0) else None
        V = tm.vertices.astype(np.float64)

        # Task 1: stats
        s = axis_stats(V)
        row = {"mesh": obj_path.name, "n_vertices": len(V)} | s
        overview_rows.append(row)
        print(f"[{obj_path.name}] vertices={len(V)}  "
              f"x[ {s['x_min']:.4f}, {s['x_max']:.4f} ]  "
              f"y[ {s['y_min']:.4f}, {s['y_max']:.4f} ]  "
              f"z[ {s['z_min']:.4f}, {s['z_max']:.4f} ]")

        # ---------- Method A: Min–Max ----------
        mdir = out_dir / obj_path.stem / "minmax"
        # normalized view (Task 2 export)
        normA, qA, deqA, reconA, pA = pipeline_minmax(V, bins)
        save_mesh(normA, faces, mdir / "normalized.ply")
        # quantized view (dequantized coords so it's viewable)
        save_mesh(deqA, faces, mdir / "quantized.ply")
        # reconstructed (after dequant+denorm)
        save_mesh(reconA, faces, mdir / "reconstructed.ply")
        errA = errors(V, reconA)
        (mdir / "errors.json").write_text(json.dumps(errA, indent=2))
        plot_axis_errors(errA, f"{obj_path.stem} – MinMax ({bins} bins)", mdir / "axis_error.png")
        summary_rows.append({"mesh": obj_path.name, "method": "minmax", **errA})

        # ---------- Method B: Unit-Sphere ----------
        sdir = out_dir / obj_path.stem / "unitsphere"
        normB, qB, deqB, reconB, pB = pipeline_unitsphere(V, bins)
        save_mesh(normB, faces, sdir / "normalized.ply")
        save_mesh(deqB, faces, sdir / "quantized.ply")
        save_mesh(reconB, faces, sdir / "reconstructed.ply")
        errB = errors(V, reconB)
        (sdir / "errors.json").write_text(json.dumps(errB, indent=2))
        plot_axis_errors(errB, f"{obj_path.stem} – UnitSphere ({bins} bins)", sdir / "axis_error.png")
        summary_rows.append({"mesh": obj_path.name, "method": "unitsphere", **errB})

    # write Task-1 overview + Task-3 summary tables
    pd.DataFrame(overview_rows).to_csv(out_dir / "stats_overview.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary_results.csv", index=False)
    print(f"\nDone. Results saved under: {out_dir}\n"
          f"- stats_overview.csv (Task 1)\n"
          f"- summary_results.csv (Task 3)\n"
          f"- per-mesh folders with meshes/plots/JSON errors")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", "-i", default="meshes", help="Folder with .obj meshes")
    ap.add_argument("--out", "-o", default="output", help="Output folder")
    ap.add_argument("--bins", "-b", default=1024, type=int, help="Quantization bins")
    args = ap.parse_args()
    run(args)
