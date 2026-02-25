# Collision Optimization Test Mode

## Overview

Add `opt.test_mode == 'collision'` that loads saved predictions from `post/` directory, optimizes wTo and hand parameters to reduce penetration and encourage contact, then saves to `collision/` directory with visualization. The core optimization function should be **VERY SIMILAR** to EasyHOI's stage 3 (`run_handpose_refine()`).

## Implementation Plan

### 1. Create PyTorch-based collision optimizer module

**File**: `egorecon/manip/model/collision_optimizer.py`

- Implement `CollisionOptimizer` class in PyTorch (not JAX)
- Core optimization function should be **VERY SIMILAR** to EasyHOI's stage 3 refine function
- Loss functions:
  - **Penetration loss**: Use SDF to compute signed distances between hand vertices and object mesh, penalize negative distances (penetration)
  - **Contact loss**: Use predicted contact values `contact[t, hand]` directly as weights (soft mask) to encourage hand-object proximity. Loss: `contact[t, hand] * distance_to_object` (weighted by predicted contact probability, NOT thresholded)
  - **Regularization loss**: Keep optimized parameters close to initial values (L2 distance): `||params - params_init||^2`
- Support configurable optimization targets via single parameter:
  - `optimize_target`: str - Either `"hands_only"` (only optimize hand parameters) or `"wto_and_hands"` (optimize both wTo and hand parameters)
- Use light optimization (fewer iterations, smaller learning rate)

### 2. Add SDF generation (similar to EasyHOI)

**File**: `egorecon/manip/model/collision_optimizer.py`

- Implement SDF generation function similar to EasyHOI lines 226-256:
  ```python
  # Process object mesh into SDF
  obj_mesh = trimesh.Trimesh(obj_verts.clone().cpu().numpy(), obj_faces)
  obj_sdf_origin = obj_mesh.bounding_box.centroid.copy()
  obj_sdf_scale = 2.0 / np.max(obj_mesh.bounding_box.extents)
  
  # Generate or load cached SDF voxel grid
  obj_sdf_voxel = mesh_to_voxels(
      mesh=obj_mesh,
      voxel_resolution=64,
      check_result=True,
      surface_point_method="sample",
      sample_point_count=500000,
  )
  
  obj_sdf = {
      "origin": torch.FloatTensor(obj_sdf_origin).cuda(),
      "scale": torch.FloatTensor([obj_sdf_scale]).cuda(),
      "voxel": torch.FloatTensor(obj_sdf_voxel).cuda()
  }
  ```

- Cache SDF to disk if needed (similar to EasyHOI's caching strategy)
- Generate SDF on-the-fly when needed

### 3. Add collision test mode function

**File**: `egorecon/training/test_hoi.py`

- Add `test_collision_optimization()` function:
  - **Use dataloader iteration pattern** (same as `test_guided_generation`):
    ```python
    for b, batch in enumerate(tqdm(dl)):
        if opt.test_num > 0 and b >= opt.test_num:
            break
        index = f"{batch['demo_id'][0]}_{batch['object_id'][0]}"
        # Load pkl from post/ directory
        post_file = osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl")
        if skip and osp.exists(post_file):
            continue
        # Load saved predictions from pkl
        # Get object mesh from batch data (batch["newMesh"])
        # Generate SDF for object mesh (with caching)
        # Initialize optimizer with loaded parameters
        # Run collision optimization (similar to EasyHOI stage 3)
        # Save optimized results to collision/ directory
        # Generate visualization
    ```

  - Load pkl files from `post/` directory for each batch (e.g., `/move/u/yufeiy2/egorecon/outputs/org/ours/post/002451_000017.pkl`)
  - Get object mesh from batch data (`batch["newMesh"]`)
  - Generate SDF for object mesh (with caching)
  - Initialize optimizer with loaded parameters from pkl
  - Run collision optimization (similar to EasyHOI stage 3)
  - Save optimized results to `collision/` directory with same format
  - Generate visualization using same visualization as `test_guided_generation`

### 4. Update main test function

**File**: `egorecon/training/test_hoi.py`

- Add `elif opt.test_mode == "collision":` branch in `main()` function
- Load model and dataloader (similar to other test modes)
- Call `test_collision_optimization()`

### 5. Add configuration options

**File**: `config/test.yaml` (or create `config/eval/collision.yaml`)

- Add `collision` section with:
  - `optimize_target`: str - Either `"hands_only"` or `"wto_and_hands"` (default: `"wto_and_hands"`)
  - `penetration_weight`: float (penetration loss weight)
  - `contact_weight`: float (contact loss weight)
  - `regularization_weight`: float (regularization loss weight)
  - `max_iters`: int (optimization iterations, keep light, e.g., 20-50)
  - `lr`: float (learning rate, e.g., 1e-3)
  - `sdf_voxel_resolution`: int (SDF voxel resolution, default: 64)
  - `sdf_cache_dir`: str (optional, directory to cache SDF files)

### 6. Visualization

**File**: `egorecon/training/test_hoi.py`

- Reuse `vis_one_from_cam_side()` from `trainer_hoi.py`
- Generate visualization similar to `test_guided_generation`:
  - Input video
  - GT visualization
  - Optimized result visualization
  - Save to `collision/` directory

## Key Implementation Details

### Data Flow

1. **Iterate through dataloader** (same pattern as `test_guided_generation`):
   ```python
   for b, batch in enumerate(tqdm(dl)):
       index = f"{batch['demo_id'][0]}_{batch['object_id'][0]}"
   ```

2. For each batch:

   - Load pkl from `post/{index}.pkl` containing:
     - `wTo`: (T, 9) or (T, 7) SE3 parameters
     - `left_hand_params`: (T, 48) MANO parameters
     - `right_hand_params`: (T, 48) MANO parameters
     - `contact`: (T, 2) contact predictions
     - `wTc`: camera pose
   - Get object mesh from `batch["newMesh"]` (from dataloader)
   - Generate SDF for object mesh (similar to EasyHOI lines 226-256)
   - Convert to PyTorch tensors and move to device
   - Run optimization (VERY SIMILAR to EasyHOI stage 3)
   - Save optimized parameters to `collision/{index}.pkl`

### Optimization Losses (PyTorch, similar to EasyHOI stage 3)

- **Penetration**: 
  - Use SDF voxel grid to compute signed distances
  - Query hand vertices against SDF
  - Penalize negative distances (points inside mesh)
  - Loss: `sum(max(0, -sdf_values))` for penetrating points

- **Contact**: 
  - Use predicted contact values `contact[t, hand]` directly as weights (soft mask, NOT thresholded)
  - Minimize distance between hand joints/vertices and nearest object points
  - Use KNN to find nearest object points
  - Loss: `contact[t, hand] * distance_to_object` (weighted by predicted contact probability)

- **Regularization**: 
  - Keep optimized parameters close to initial values
  - Loss: `||params - params_init||^2`

### SDF Generation (similar to EasyHOI)

- Use `mesh_to_voxels` from `mesh_to_sdf` package (same as EasyHOI)
- Compute SDF origin: `obj_mesh.bounding_box.centroid`
- Compute SDF scale: `2.0 / np.max(obj_mesh.bounding_box.extents)`
- Cache SDF to disk if `sdf_cache_dir` is provided
- Generate on-the-fly if not cached

### Files to Modify/Create

1. **New**: `egorecon/manip/model/collision_optimizer.py` - PyTorch optimizer (VERY SIMILAR to EasyHOI stage 3)
2. **Modify**: `egorecon/training/test_hoi.py` - Add test mode and function
3. **Modify**: `config/test.yaml` or create `config/eval/collision.yaml` - Add config

## Reference Implementation

- **EasyHOI stage 3**: `EasyHOI/src/optim_easyhoi.py` lines 226-256 (SDF generation), `run_handpose_refine()` method
- Use existing collision detection from `egorecon/utils/evaluation_metrics.py` as reference
- Follow PyTorch optimization patterns (Adam optimizer, gradient descent)
- Keep optimization light (20-50 iterations, small learning rate ~1e-3)
- Use `mesh_to_voxels` from `mesh_to_sdf` package for SDF generation (same as EasyHOI)