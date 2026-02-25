#!/usr/bin/env python3
"""
Script to check if all .glb files for hot3dclip are watertight, and optionally
convert non-watertight meshes to watertight using Manifold.
Optionally generate SDFs from (watertight) meshes and cache to object_models_eval_sdf.

Usage:
    # Check only
    python scripts/check_watertight_glb.py [--object_mesh_dir PATH]
    
    # Check and convert non-watertight meshes
    python scripts/check_watertight_glb.py --convert [--object_mesh_dir PATH] [--output_dir PATH]
    
    # Generate SDFs and cache to object_models_eval_sdf
    python scripts/check_watertight_glb.py --sdf [--object_mesh_dir PATH] [--sdf_cache_dir PATH]
    
If object_mesh_dir is not provided, it will use the default from config/paths/move.yaml
or try common paths like data/HOT3D-CLIP/object_models_eval/ or 
/move/u/yufeiy2/data/HOT3D-CLIP/object_models_eval
"""

import argparse
import os
import os.path as osp
import shutil
import subprocess
import tempfile
from glob import glob
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh

from egorecon.manip.model.collision_optimizer import generate_sdf_from_mesh


def find_mesh_file(sdf_file_path):
    """
    Try to find the corresponding mesh file for an SDF file.
    
    Args:
        sdf_file_path: Path to SDF .npy file
        
    Returns:
        Path to mesh file if found, None otherwise
    """
    sdf_file = Path(sdf_file_path)
    sdf_stem = sdf_file.stem
    
    # Try different naming patterns
    # Pattern 1: obj_000001.npy -> obj_000001.glb
    # Pattern 2: 001874_000007_sdf.npy -> 001874_000007.glb
    if sdf_stem.endswith('_sdf'):
        mesh_stem = sdf_stem[:-4]  # Remove '_sdf'
    else:
        mesh_stem = sdf_stem
    
    # Try to find mesh in common locations
    sdf_dir = sdf_file.parent
    
    # Try watertight directory (replace _sdf_watertight with _watertight)
    if '_sdf_watertight' in str(sdf_dir):
        watertight_dir = Path(str(sdf_dir).replace('_sdf_watertight', '_watertight'))
        mesh_path = watertight_dir / f"{mesh_stem}.glb"
        if mesh_path.exists():
            return mesh_path
    
    # Try object_models_eval_watertight directory
    if 'object_models_eval_sdf' in str(sdf_dir):
        watertight_dir = Path(str(sdf_dir).replace('object_models_eval_sdf', 'object_models_eval_watertight'))
        mesh_path = watertight_dir / f"{mesh_stem}.glb"
        if mesh_path.exists():
            return mesh_path
    
    # Try parent directory structure
    parent = sdf_dir.parent
    watertight_dir = parent / "object_models_eval_watertight"
    if watertight_dir.exists():
        mesh_path = watertight_dir / f"{mesh_stem}.glb"
        if mesh_path.exists():
            return mesh_path
    
    # Try common absolute paths
    common_paths = [
        "/move/u/yufeiy2/egorecon/data/HOT3D-CLIP/object_models_eval_watertight/",
        "/move/u/yufeiy2/data/HOT3D-CLIP/object_models_eval_watertight/",
        "data/HOT3D-CLIP/object_models_eval_watertight/",
    ]
    for base_path in common_paths:
        mesh_path = Path(base_path) / f"{mesh_stem}.glb"
        if mesh_path.exists():
            return mesh_path
    
    return None


def visualize_sdf(sdf_dir, sample_density=2, surface_threshold=None, scale=1.2):
    """
    Visualize all SDF files as pointclouds with plotly.
    
    Args:
        sdf_dir: Directory containing .npy SDF files
        sample_density: How many points to sample per voxel dimension (default: 2)
        surface_threshold: If provided, only show points with |SDF| < threshold (default: None, show all)
        scale: Scaling factor used when generating the SDF (default: 1.2). Must match the scale used during SDF generation.
    """
    sdf_dir = Path(sdf_dir)
    if not sdf_dir.exists():
        print(f"ERROR: SDF directory does not exist: {sdf_dir}")
        return 1
    
    # Find all .npy files
    sdf_files = sorted(sdf_dir.glob("*.npy"))
    if len(sdf_files) == 0:
        print(f"ERROR: No .npy files found in {sdf_dir}")
        return 1
    
    print(f"Found {len(sdf_files)} SDF files")
    print("=" * 80)
    
    # Create vis directory
    vis_dir = sdf_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    
    # Process each SDF file separately
    for sdf_file in sdf_files:
        print(f"Processing {sdf_file.name}...")
        
        # Load SDF
        sdf_voxel = np.load(sdf_file, allow_pickle=True)
        if sdf_voxel.size == 1 and sdf_voxel.item() is None:
            print(f"  Skipping {sdf_file.name} (empty)")
            continue
        
        # Handle scalar case
        if sdf_voxel.ndim == 0:
            sdf_voxel = sdf_voxel.item()
            if sdf_voxel is None:
                print(f"  Skipping {sdf_file.name} (None)")
                continue
        
        # Ensure 3D array
        if sdf_voxel.ndim != 3:
            print(f"  Skipping {sdf_file.name} (unexpected shape: {sdf_voxel.shape})")
            continue
        
        voxel_resolution = sdf_voxel.shape[0]
        
        # Create grid of points in [-1, 1]^3 space
        # Sample at higher density for smoother visualization
        grid_size = voxel_resolution * sample_density
        x = np.linspace(-1, 1, grid_size)
        y = np.linspace(-1, 1, grid_size)
        z = np.linspace(-1, 1, grid_size)
        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
        
        # Flatten for pointcloud
        points = np.stack([xx.flatten(), yy.flatten(), zz.flatten()], axis=1)
        
        # Query SDF values using trilinear interpolation
        # Convert points from [-1, 1] to [0, R-1] voxel coordinates
        voxel_coords = (points + 1.0) * 0.5 * (voxel_resolution - 1)
        
        # Get integer coordinates
        x0 = np.floor(voxel_coords[:, 0]).astype(int).clip(0, voxel_resolution - 2)
        y0 = np.floor(voxel_coords[:, 1]).astype(int).clip(0, voxel_resolution - 2)
        z0 = np.floor(voxel_coords[:, 2]).astype(int).clip(0, voxel_resolution - 2)
        x1 = (x0 + 1).clip(0, voxel_resolution - 1)
        y1 = (y0 + 1).clip(0, voxel_resolution - 1)
        z1 = (z0 + 1).clip(0, voxel_resolution - 1)
        
        # Fractional parts
        xd = voxel_coords[:, 0] - x0
        yd = voxel_coords[:, 1] - y0
        zd = voxel_coords[:, 2] - z0
        
        # Trilinear interpolation
        c000 = sdf_voxel[x0, y0, z0]
        c001 = sdf_voxel[x0, y0, z1]
        c010 = sdf_voxel[x0, y1, z0]
        c011 = sdf_voxel[x0, y1, z1]
        c100 = sdf_voxel[x1, y0, z0]
        c101 = sdf_voxel[x1, y0, z1]
        c110 = sdf_voxel[x1, y1, z0]
        c111 = sdf_voxel[x1, y1, z1]
        
        c00 = c000 * (1 - xd) + c100 * xd
        c01 = c001 * (1 - xd) + c101 * xd
        c10 = c010 * (1 - xd) + c110 * xd
        c11 = c011 * (1 - xd) + c111 * xd
        
        c0 = c00 * (1 - yd) + c10 * yd
        c1 = c01 * (1 - yd) + c11 * yd
        
        sdf_values = c0 * (1 - zd) + c1 * zd
        
        # Optionally filter to surface points only
        if surface_threshold is not None:
            surface_mask = np.abs(sdf_values) < surface_threshold
            points = points[surface_mask]
            sdf_values = sdf_values[surface_mask]
        
        # Separate inside (negative) and outside (positive) points
        inside_mask = sdf_values < 0
        outside_mask = sdf_values >= 0
        
        inside_points = points[inside_mask]
        outside_points = points[outside_mask]
        
        # Downsample to at most 1000 points per trace
        max_points = 1000
        if len(inside_points) > max_points:
            indices = np.random.choice(len(inside_points), max_points, replace=False)
            inside_points = inside_points[indices]
        
        if len(outside_points) > max_points:
            indices = np.random.choice(len(outside_points), max_points, replace=False)
            outside_points = outside_points[indices]
        
        print(f"  Inside: {len(inside_points)}, Outside: {len(outside_points)}")
        
        # Try to load and visualize the corresponding mesh
        mesh_path = find_mesh_file(sdf_file)
        mesh_vertices_normalized = None
        mesh_faces = None
        
        if mesh_path is not None and mesh_path.exists():
            try:
                mesh = trimesh.load(str(mesh_path))
                
                # Handle trimesh Scene objects (GLB files load as scenes)
                if hasattr(mesh, "geometry") and mesh.geometry:
                    mesh = list(mesh.geometry.values())[0]
                
                if isinstance(mesh, trimesh.Trimesh):
                    # Transform mesh to SDF normalized space [-1, 1]^3
                    # Same transformation as in generate_sdf_from_mesh
                    obj_sdf_origin = mesh.bounding_box.centroid.copy()
                    # Scale factor to convert from object space to SDF space [-1/scale, 1/scale]^3
                    obj_sdf_scale = 2.0 / (scale * np.max(mesh.bounding_box.extents))
                    
                    # Transform vertices: (vertices - origin) * scale -> [-1/scale, 1/scale]^3 within [-1, 1]^3 SDF space
                    mesh_vertices = mesh.vertices
                    mesh_vertices_normalized = (mesh_vertices - obj_sdf_origin) * obj_sdf_scale
                    mesh_faces = mesh.faces
                    print(f"  Found mesh: {mesh_path.name} (scale={scale})")
            except Exception as e:
                print(f"  Warning: Could not load mesh {mesh_path}: {e}")
        
        # Create a new figure for this SDF
        fig = go.Figure()
        object_name = sdf_file.stem
        
        # Add mesh if available
        if mesh_vertices_normalized is not None and mesh_faces is not None:
            fig.add_trace(go.Mesh3d(
                x=mesh_vertices_normalized[:, 0],
                y=mesh_vertices_normalized[:, 1],
                z=mesh_vertices_normalized[:, 2],
                i=mesh_faces[:, 0],
                j=mesh_faces[:, 1],
                k=mesh_faces[:, 2],
                color='lightblue',
                opacity=0.5,
                name='Mesh',
            ))
        
        if len(inside_points) > 0:
            fig.add_trace(go.Scatter3d(
                x=inside_points[:, 0],
                y=inside_points[:, 1],
                z=inside_points[:, 2],
                mode='markers',
                marker=dict(
                    size=2,
                    color='red',
                    opacity=0.6,
                ),
                name='Inside',
            ))
        
        if len(outside_points) > 0:
            fig.add_trace(go.Scatter3d(
                x=outside_points[:, 0],
                y=outside_points[:, 1],
                z=outside_points[:, 2],
                mode='markers',
                marker=dict(
                    size=2,
                    color='green',
                    opacity=0.6,
                ),
                name='Outside',
            ))
        
        # Update layout
        fig.update_layout(
            title=f'SDF Visualization: {object_name} - Red: Inside, Green: Outside',
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='cube',
            ),
            width=1200,
            height=800,
        )
        
        # Save to HTML file
        html_path = vis_dir / f"{object_name}.html"
        fig.write_html(str(html_path))
        print(f"  ✓ Saved to {html_path}")
        saved_count += 1
    
    print("\n" + "=" * 80)
    print(f"Saved {saved_count} visualization(s) to {vis_dir}")
    
    return 0


def find_object_mesh_dir(default_paths=None):
    """Find the object_mesh_dir by trying common paths."""
    if default_paths is None:
        default_paths = [
            "data/HOT3D-CLIP/object_models_eval/",
            "/move/u/yufeiy2/data/HOT3D-CLIP/object_models_eval/",
            "/move/u/yufeiy2/egorecon/data/HOT3D-CLIP/object_models_eval/",
        ]
    
    for path in default_paths:
        if osp.exists(path) and osp.isdir(path):
            return path
    return None


def check_watertight(mesh_path):
    """Check if a mesh file is watertight."""
    try:
        mesh = trimesh.load(mesh_path)
        
        # Handle scene objects (multiple meshes)
        if isinstance(mesh, trimesh.Scene):
            meshes = list(mesh.geometry.values())
            if len(meshes) == 0:
                return False, "Empty scene"
            # Check all meshes in the scene
            all_watertight = all(m.is_watertight for m in meshes if isinstance(m, trimesh.Trimesh))
            return all_watertight, f"Scene with {len(meshes)} meshes"
        elif isinstance(mesh, trimesh.Trimesh):
            return mesh.is_watertight, "Single mesh"
        else:
            return False, f"Unknown mesh type: {type(mesh)}"
    except Exception as e:
        return False, f"Error loading mesh: {str(e)}"


def extract_mesh_from_scene(mesh_path):
    """Extract the main mesh from a .glb file (handles Scene objects)."""
    mesh = trimesh.load(mesh_path)
    
    if isinstance(mesh, trimesh.Scene):
        # Get the first Trimesh from the scene
        meshes = [m for m in mesh.geometry.values() if isinstance(m, trimesh.Trimesh)]
        if len(meshes) == 0:
            raise ValueError("No Trimesh found in scene")
        return meshes[0]
    elif isinstance(mesh, trimesh.Trimesh):
        return mesh
    else:
        raise ValueError(f"Unknown mesh type: {type(mesh)}")


def convert_glb_to_watertight(glb_path, output_glb_path, manifold_path, resolution=20000):
    """
    Convert a .glb file to watertight using Manifold.
    
    Args:
        glb_path: Path to input .glb file
        output_glb_path: Path to save output .glb file
        manifold_path: Path to manifold executable
        resolution: Resolution parameter for manifold (default 20000)
    
    Returns:
        True if successful, False otherwise
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Convert .glb to .obj
        input_obj = osp.join(tmpdir, "input.obj")
        output_obj = osp.join(tmpdir, "output.obj")
        
        try:
            # Load mesh and extract the main mesh
            mesh = extract_mesh_from_scene(glb_path)
            
            # Export to .obj
            mesh.export(input_obj)
            
            # Run manifold
            cmd = [manifold_path, input_obj, output_obj, str(resolution)]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )
            
            if result.returncode != 0:
                print(f"  ERROR: Manifold failed for {osp.basename(glb_path)}")
                print(f"    stderr: {result.stderr}")
                return False
            
            if not osp.exists(output_obj):
                print(f"  ERROR: Manifold did not produce output for {osp.basename(glb_path)}")
                return False
            
            # Load the watertight mesh and export as .glb
            watertight_mesh = trimesh.load(output_obj)
            
            # If original was a Scene, try to preserve structure
            # For now, just export as a simple mesh
            if isinstance(watertight_mesh, trimesh.Scene):
                watertight_mesh = list(watertight_mesh.geometry.values())[0]
            
            # Export to .glb
            watertight_mesh.export(output_glb_path)
            
            return True
            
        except Exception as e:
            print(f"  ERROR: Conversion failed for {osp.basename(glb_path)}: {str(e)}")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Check if all .glb files for hot3dclip are watertight, and optionally convert to watertight"
    )
    parser.add_argument(
        "--object_mesh_dir",
        type=str,
        default=None,
        help="Path to object mesh directory containing .glb files. "
             "If not provided, will try to find it automatically.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed information for each file",
    )
    parser.add_argument(
        "--convert",
        action="store_true",
        help="Convert non-watertight meshes to watertight using Manifold",
    )
    parser.add_argument(
        "--manifold_path",
        type=str,
        default="/move/u/yufeiy2/Package/Manifold/build/manifold",
        help="Path to manifold executable (default: /move/u/yufeiy2/Package/Manifold/build/manifold)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/move/u/yufeiy2/egorecon/data/HOT3D-CLIP/object_models_eval_watertight/",
        help="Output directory for watertight meshes (default: /move/u/yufeiy2/egorecon/data/HOT3D-CLIP/object_models_eval_watertight/)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=20000,
        help="Resolution parameter for Manifold (default: 20000)",
    )
    parser.add_argument(
        "--no_copy_watertight",
        action="store_true",
        help="Don't copy already-watertight files (only convert non-watertight). Default is to copy them.",
    )
    parser.add_argument(
        "--sdf",
        action="store_true",
        help="Generate SDFs from (watertight) meshes and cache to object_models_eval_sdf.",
    )
    parser.add_argument(
        "--sdf_resolution",
        type=int,
        default=64,
        help="SDF voxel resolution (default: 64).",
    )
    parser.add_argument(
        "--sdf_cache_dir",
        type=str,
        default=None,
        help="Directory to cache SDF .npy files (default: object_models_eval_sdf next to object_mesh_dir).",
    )
    parser.add_argument(
        "--sdf_device",
        type=str,
        default="cuda",
        choices=("cuda", "cpu"),
        help="Device for SDF generation (default: cuda).",
    )
    parser.add_argument(
        "--vis_sdf",
        type=str,
        default=None,
        help="Visualize SDF files from directory. Provide path to SDF directory.",
    )
    parser.add_argument(
        "--sdf_sample_density",
        type=int,
        default=2,
        help="Sample density for SDF visualization (points per voxel dimension, default: 2).",
    )
    parser.add_argument(
        "--sdf_surface_threshold",
        type=float,
        default=None,
        help="Only visualize points with |SDF| < threshold (e.g., 0.05 for surface points only).",
    )
    parser.add_argument(
        "--sdf_scale",
        type=float,
        default=1.5,
        help="Scaling factor for SDF mesh bounding box. The mesh will be scaled to fit within [-1/scale, 1/scale]^3 in SDF space (default: 1.2).",
    )
    
    args = parser.parse_args()
    
    # Handle SDF visualization mode
    if args.vis_sdf is not None:
        return visualize_sdf(
            args.vis_sdf,
            sample_density=args.sdf_sample_density,
            surface_threshold=args.sdf_surface_threshold,
            scale=args.sdf_scale,
        )
    
    # Default is to copy watertight files
    args.copy_watertight = not args.no_copy_watertight
    
    # Determine object_mesh_dir
    if args.object_mesh_dir:
        object_mesh_dir = args.object_mesh_dir
    else:
        object_mesh_dir = find_object_mesh_dir()
        if object_mesh_dir is None:
            print("ERROR: Could not find object_mesh_dir. Please specify --object_mesh_dir")
            return 1
        print(f"Using object_mesh_dir: {object_mesh_dir}")
    
    if not osp.exists(object_mesh_dir):
        print(f"ERROR: Directory does not exist: {object_mesh_dir}")
        return 1
    
    # Find all .glb files
    glob_pattern = osp.join(object_mesh_dir, "*.glb")
    glb_files = glob(glob_pattern)
    
    if len(glb_files) == 0:
        print(f"WARNING: No .glb files found in {object_mesh_dir}")
        return 1
    
    print(f"\nFound {len(glb_files)} .glb files")
    print("=" * 80)
    
    # Check each file
    results = []
    watertight_count = 0
    non_watertight_count = 0
    error_count = 0
    
    for glb_file in sorted(glb_files):
        filename = osp.basename(glb_file)
        is_watertight, info = check_watertight(glb_file)
        
        results.append({
            "file": filename,
            "path": glb_file,
            "watertight": is_watertight,
            "info": info,
        })
        
        if is_watertight:
            watertight_count += 1
            status = "✓ WATERTIGHT"
        else:
            non_watertight_count += 1
            status = "✗ NOT WATERTIGHT"
            if "Error" in info:
                error_count += 1
        
        if args.verbose or not is_watertight:
            print(f"{status:20s} | {filename:50s} | {info}")
    
    # Summary
    print("=" * 80)
    print("\nSummary:")
    print(f"  Total files:        {len(glb_files)}")
    print(f"  Watertight:         {watertight_count}")
    print(f"  Not watertight:     {non_watertight_count}")
    print(f"  Errors:             {error_count}")
    
    # Conversion logic
    if args.convert:
        print("\n" + "=" * 80)
        print("CONVERSION MODE")
        print("=" * 80)
        
        # Check manifold executable
        if not osp.exists(args.manifold_path):
            print(f"ERROR: Manifold executable not found at {args.manifold_path}")
            return 1
        
        if not os.access(args.manifold_path, os.X_OK):
            print(f"ERROR: Manifold executable is not executable: {args.manifold_path}")
            return 1
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
        
        # Copy models_info.json if it exists
        models_info_src = osp.join(object_mesh_dir, "models_info.json")
        models_info_dst = output_dir / "models_info.json"
        if osp.exists(models_info_src):
            shutil.copy2(models_info_src, models_info_dst)
            print("Copied models_info.json to output directory")
        
        converted_count = 0
        copied_count = 0
        failed_count = 0
        
        for result in results:
            filename = result["file"]
            input_path = result["path"]
            output_path = output_dir / filename
            
            if result["watertight"]:
                # Already watertight - copy if requested
                if args.copy_watertight:
                    shutil.copy2(input_path, output_path)
                    copied_count += 1
                    if args.verbose:
                        print(f"  Copied (watertight): {filename}")
            else:
                # Convert to watertight
                print(f"  Converting: {filename}...", end=" ", flush=True)
                success = convert_glb_to_watertight(
                    input_path,
                    str(output_path),
                    args.manifold_path,
                    args.resolution
                )
                
                if success:
                    # Verify the converted mesh is watertight
                    is_watertight, info = check_watertight(str(output_path))
                    if is_watertight:
                        converted_count += 1
                        print("✓ (verified watertight)")
                    else:
                        failed_count += 1
                        print(f"✗ (conversion succeeded but mesh is still not watertight: {info})")
                else:
                    failed_count += 1
                    print("✗")
        
        print("\n" + "=" * 80)
        print("Conversion Summary:")
        print(f"  Converted:         {converted_count}")
        print(f"  Copied (watertight): {copied_count}")
        print(f"  Failed:            {failed_count}")
        print(f"  Output directory:  {output_dir}")
        
        if failed_count > 0:
            return 1
        if not args.sdf:
            return 0
        # Use watertight output as mesh source for SDF
        sdf_mesh_dir = output_dir
    else:
        sdf_mesh_dir = None
    
    # SDF generation (--sdf)
    if args.sdf:
        print("\n" + "=" * 80)
        print("SDF GENERATION")
        print("=" * 80)
        
        if args.sdf_cache_dir:
            sdf_cache_dir = Path(args.sdf_cache_dir)
        else:
            base = object_mesh_dir.rstrip("/")
            if "object_models_eval" in base:
                sdf_cache_dir = Path(base.replace("object_models_eval", "object_models_eval_sdf"))
            else:
                sdf_cache_dir = Path(osp.dirname(base)) / "object_models_eval_sdf"
        
        if sdf_mesh_dir is None:
            base = object_mesh_dir.rstrip("/")
            if "object_models_eval" in base:
                wt = base.replace("object_models_eval", "object_models_eval_watertight")
                if osp.isdir(wt):
                    sdf_mesh_dir = Path(wt)
                else:
                    sdf_mesh_dir = Path(object_mesh_dir)
            else:
                sdf_mesh_dir = Path(object_mesh_dir)
        else:
            sdf_mesh_dir = Path(sdf_mesh_dir)
        
        sdf_cache_dir = Path(sdf_cache_dir)
        sdf_cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"SDF cache directory: {sdf_cache_dir}")
        print(f"Mesh source:         {sdf_mesh_dir}")
        
        device = args.sdf_device
        if device == "cuda":
            try:
                import torch
                assert torch.cuda.is_available()
            except Exception:
                device = "cpu"
                print("CUDA not available, using CPU for SDF.")
        
        sdf_ok = 0
        for res in results:
            fn = res["file"]
            stem = osp.splitext(fn)[0]
            mesh_path = sdf_mesh_dir / fn
            cache_path = sdf_cache_dir / f"{stem}.npy"
            if not mesh_path.exists():
                print(f"  Skip (no mesh): {fn}")
                continue
            generate_sdf_from_mesh(
                watertight_mesh_path=str(mesh_path),
                voxel_resolution=args.sdf_resolution,
                cache_path=str(cache_path),
                scale=args.sdf_scale,
                device=device,
            )
            sdf_ok += 1
            if args.verbose:
                print(f"  SDF cached: {stem}.npy")
        
        print("\n" + "=" * 80)
        print("SDF Summary:")
        print(f"  Cached: {sdf_ok}")
        print(f"  Cache:  {sdf_cache_dir}")
        return 0
    
    # Check-only mode
    if non_watertight_count > 0:
        print("\nNon-watertight files:")
        for result in results:
            if not result["watertight"]:
                print(f"  - {result['file']}: {result['info']}")
        return 1
    else:
        print("\n✓ All meshes are watertight!")
        return 0


if __name__ == "__main__":
    exit(main())
