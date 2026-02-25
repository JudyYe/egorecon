"""
Collision optimization module for reducing penetration and encouraging contact.
Similar to EasyHOI's stage 3 refine optimization.
"""

import os
import os.path as osp
import pickle
from typing import Literal, Optional, Dict

import numpy as np
import torch
import trimesh
from mesh_to_sdf import mesh_to_voxels, get_surface_point_cloud
from pytorch3d.ops import knn_points
from pytorch3d.structures import Meshes

from jutils import geom_utils, mesh_utils
from egorecon.utils.motion_repr import HandWrapper


def generate_sdf_from_mesh(
    watertight_mesh_path: str,
    voxel_resolution: int = 64,
    cache_path: Optional[str] = None,
    scale: float = 1.5,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Generate SDF from watertight mesh file, similar to EasyHOI lines 226-256.
    
    Args:
        watertight_mesh_path: Path to watertight mesh file (e.g., .glb or .obj)
        voxel_resolution: Resolution of SDF voxel grid
        cache_path: Optional path to cache SDF
        scale: Scaling factor for mesh bounding box. The mesh will be scaled to fit
               within [-1/scale, 1/scale]^3 in the SDF space (which is [-1, 1]^3).
               Default is 1.2, meaning the mesh fits in [-0.833, 0.833]^3.
        device: Device to use
        
    Returns:
        Dictionary with 'origin', 'scale', 'voxel' keys
    """
    print(f"Generating SDF from {watertight_mesh_path} {cache_path} (scale={scale})")
    # Load watertight mesh from file
    obj_mesh = trimesh.load(watertight_mesh_path)
    
    # Handle trimesh Scene objects (GLB files load as scenes)
    if hasattr(obj_mesh, "geometry") and obj_mesh.geometry:
        # Get the first geometry from the scene
        obj_mesh = list(obj_mesh.geometry.values())[0]
    
    obj_sdf_origin = obj_mesh.bounding_box.centroid.copy()
    # Scale factor to convert from object space to SDF space [-1/scale, 1/scale]^3
    # The SDF voxels are always in [-1, 1]^3, so we scale by 2.0/scale to fit the mesh
    obj_sdf_scale = 2.0 / (scale * np.max(obj_mesh.bounding_box.extents))
    
    # Try to load cached SDF
    obj_sdf_voxel = None
    if cache_path is not None and osp.exists(cache_path):
        # try:
        obj_sdf_voxel = np.load(cache_path, allow_pickle=True)
        if obj_sdf_voxel.size == 1 and obj_sdf_voxel.item() is None:
            obj_sdf_voxel = None
        # except Exception as e:
        #     print(f"Failed to load cached SDF from {cache_path}: {e}")
        #     obj_sdf_voxel = None
    
    # Generate SDF if not cached
    if obj_sdf_voxel is None:
        # try:
        # Scale mesh to fit in [-1/scale, 1/scale]^3, which will be within [-1, 1]^3 SDF space
        # scale_to_unit_cube scales to [-scale_param, scale_param]^3, so we pass 1.0/scale
        # When scale=1.2, this scales to [-0.833, 0.833]^3
        obj_sdf_voxel = my_mesh_to_voxels(
            mesh=obj_mesh,
            voxel_resolution=voxel_resolution,
            # check_result=True,
            surface_point_method="sample",
            sample_point_count=500000,
            scale=1.0 / scale,
        )
        # Save cache if path provided
        if cache_path is not None:
            os.makedirs(osp.dirname(cache_path), exist_ok=True)
            np.save(cache_path, obj_sdf_voxel)
    # except Exception as e:
        # print(f"Failed to generate SDF: {e}")
        # raise
    
    obj_sdf = {
        "origin": torch.FloatTensor(obj_sdf_origin).to(device),
        "scale": torch.FloatTensor([obj_sdf_scale]).to(device),
        "voxel": torch.FloatTensor(obj_sdf_voxel).to(device),
    }
    
    return obj_sdf


def query_sdf(
    points: torch.Tensor,
    sdf_dict: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Query SDF values for given points using trilinear interpolation.
    
    Args:
        points: (N, 3) query points in the same frame as sdf_dict['origin'] (object-local frame)
        sdf_dict: Dictionary with 'origin', 'scale', 'voxel' keys (origin is in object-local frame)
                  The 'voxel' is always in [-1, 1]^3 space regardless of the scale parameter.
        
    Returns:
        (N,) signed distance values (negative inside, positive outside) in object-local frame units
    """
    # Normalize points to SDF space
    origin = sdf_dict["origin"]  # (3,)
    scale = sdf_dict["scale"]  # (1,)
    
    # Transform points to SDF local frame
    # SDF voxels are normalized to [-1, 1]^3, so we scale points to match
    points_local = (points - origin) * scale  # (N, 3)
    
    # Get voxel grid
    voxel = sdf_dict["voxel"]  # (R, R, R)
    voxel_resolution = voxel.shape[0]
    
    # Convert points from [-1, 1] to [0, R-1] voxel coordinates
    voxel_coords = (points_local + 1.0) * 0.5 * (voxel_resolution - 1)  # (N, 3)
    
    # Get integer coordinates and fractional parts for trilinear interpolation
    x0 = voxel_coords[:, 0].floor().long().clamp(0, voxel_resolution - 2)
    y0 = voxel_coords[:, 1].floor().long().clamp(0, voxel_resolution - 2)
    z0 = voxel_coords[:, 2].floor().long().clamp(0, voxel_resolution - 2)
    x1 = (x0 + 1).clamp(0, voxel_resolution - 1)
    y1 = (y0 + 1).clamp(0, voxel_resolution - 1)
    z1 = (z0 + 1).clamp(0, voxel_resolution - 1)
    
    xd = voxel_coords[:, 0] - x0.float()
    yd = voxel_coords[:, 1] - y0.float()
    zd = voxel_coords[:, 2] - z0.float()
    
    # Trilinear interpolation
    c000 = voxel[x0, y0, z0]
    c001 = voxel[x0, y0, z1]
    c010 = voxel[x0, y1, z0]
    c011 = voxel[x0, y1, z1]
    c100 = voxel[x1, y0, z0]
    c101 = voxel[x1, y0, z1]
    c110 = voxel[x1, y1, z0]
    c111 = voxel[x1, y1, z1]
    
    c00 = c000 * (1 - xd) + c100 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c11 = c011 * (1 - xd) + c111 * xd
    
    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd
    
    sdf_values = c0 * (1 - zd) + c1 * zd  # (N,)
    
    # Convert back to object-local frame units
    # The SDF values in voxel space are in [-1, 1]^3 units, so we divide by scale
    sdf_values = sdf_values / scale
    
    return sdf_values


class CollisionOptimizer:
    """
    PyTorch-based collision optimizer for reducing penetration and encouraging contact.
    Similar to EasyHOI's stage 3 refine optimization.
    """
    
    def __init__(
        self,
        hand_wrapper: HandWrapper,
        obj_mesh: Meshes,
        obj_sdf: Dict[str, torch.Tensor],
        obj_points: torch.Tensor,
        optimize_target: Literal["hands_only", "wto_and_hands"] = "wto_and_hands",
        penetration_weight: float = 1.0,
        contact_weight: float = 1.0,
        regularization_weight: float = 0.1,
        temporal_weight: float = 0.0,
        max_iters: int = 30,
        lr: float = 1e-3,
        device: str = "cuda",
        optimize_root: bool = True,
        use_contact_zone: bool = False,
        mano_dir: Optional[str] = None,
    ):
        """
        Initialize collision optimizer.
        
        Args:
            hand_wrapper: HandWrapper for MANO forward kinematics
            obj_mesh: Object mesh (Meshes object)
            obj_sdf: SDF dictionary with 'origin', 'scale', 'voxel'
            obj_points: (P, 3) object points in local frame
            optimize_target: What to optimize
            penetration_weight: Weight for penetration loss
            contact_weight: Weight for contact loss
            regularization_weight: Weight for regularization loss
            temporal_weight: Weight for temporal loss (acceleration penalty)
            max_iters: Maximum optimization iterations
            lr: Learning rate
            device: Device to use
            optimize_root: If True, optimize global translation only (not orientation) (default: True)
            use_contact_zone: If True, only use vertices in contact zone for contact loss
            mano_dir: Path to MANO directory (required if use_contact_zone=True)
        """
        self.hand_wrapper = hand_wrapper
        self.obj_mesh = obj_mesh
        self.obj_sdf = obj_sdf
        self.obj_points = obj_points.to(device)
        self.optimize_target = optimize_target
        self.penetration_weight = penetration_weight
        self.contact_weight = contact_weight
        self.regularization_weight = regularization_weight
        self.temporal_weight = temporal_weight
        self.max_iters = max_iters
        self.lr = lr
        self.device = device
        self.optimize_root = optimize_root
        self.use_contact_zone = use_contact_zone
        
        # Load contact zone if requested
        self.contact_zone_indices = None
        if use_contact_zone:
            if mano_dir is None:
                raise ValueError("mano_dir must be provided when use_contact_zone=True")
            contact_zone_path = osp.join(mano_dir, "contact_zones.pkl")
            
            with open(contact_zone_path, "rb") as f:
                contact_zone_data = pickle.load(f)            
            contact_zones = contact_zone_data["contact_zones"]
            # Combine all contact zones into a single list of vertex indices
            # The same contact zones work for both left and right hands (MANO is symmetric)
            contact_list = []
            for ind, verts_idx in contact_zones.items():
                contact_list.extend(verts_idx)
            
            contact_indices = np.array(contact_list, dtype=np.int64)
            
            self.contact_zone_indices = {
                "left": torch.from_numpy(contact_indices).to(device),
                "right": torch.from_numpy(contact_indices).to(device),
            }
            print(f"Loaded contact zone: {len(contact_indices)} vertices (same for left and right hands)")
        
        # Extract mano_dir from hand_wrapper for saving
        # The mano_dir is used in HandWrapper.__init__ to load models
        # We'll need to store it separately since HandWrapper doesn't store it
        self._mano_dir = mano_dir

    def save_debug_state(
        self,
        wTo_init: torch.Tensor,
        left_hand_params_init: torch.Tensor,
        right_hand_params_init: torch.Tensor,
        contact: torch.Tensor,
        mano_dir: str,
        save_path: str,
    ) -> None:
        """
        Save debug state for later loading and debugging.
        
        Args:
            wTo_init: Initial object pose parameters
            left_hand_params_init: Initial left hand parameters
            right_hand_params_init: Initial right hand parameters
            contact: Contact values
            mano_dir: Path to MANO model directory
            save_path: Path to save the debug state
        """
        os.makedirs(osp.dirname(save_path), exist_ok=True)
        
        # Extract mesh data from Meshes object
        obj_verts = self.obj_mesh.verts_padded()  # (B, V, 3)
        obj_faces = self.obj_mesh.faces_padded()  # (B, F, 3)
        
        debug_state = {
            "mano_dir": mano_dir,
            "obj_verts": obj_verts.detach().cpu(),
            "obj_faces": obj_faces.detach().cpu(),
            "obj_sdf": {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v 
                       for k, v in self.obj_sdf.items()},
            "obj_points": self.obj_points.detach().cpu(),
            "optimize_target": self.optimize_target,
            "penetration_weight": self.penetration_weight,
            "contact_weight": self.contact_weight,
            "regularization_weight": self.regularization_weight,
            "temporal_weight": self.temporal_weight,
            "max_iters": self.max_iters,
            "lr": self.lr,
            "device": self.device,
            "optimize_root": self.optimize_root,
            "use_contact_zone": self.use_contact_zone,
            "contact_zone_indices": {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                                    for k, v in (self.contact_zone_indices or {}).items()},
            "wTo_init": wTo_init.detach().cpu(),
            "left_hand_params_init": left_hand_params_init.detach().cpu(),
            "right_hand_params_init": right_hand_params_init.detach().cpu(),
            "contact": contact.detach().cpu(),
        }
        
        torch.save(debug_state, save_path)
        print(f"Saved debug state to {save_path}")
    
    @classmethod
    def load_debug_state(cls, load_path: str, device: str = "cuda") -> tuple:
        """
        Load debug state and reconstruct CollisionOptimizer and inputs.
        
        Args:
            load_path: Path to saved debug state
            device: Device to load tensors to
            
        Returns:
            Tuple of (optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact)
        """
        debug_state = torch.load(load_path, map_location=device)
        
        # Reconstruct HandWrapper
        mano_dir = debug_state["mano_dir"]
        hand_wrapper = HandWrapper(mano_dir).to(device)
        
        # Reconstruct obj_mesh
        obj_verts = debug_state["obj_verts"].to(device)
        obj_faces = debug_state["obj_faces"].to(device)
        # Ensure batch dimension exists
        if obj_verts.dim() == 2:
            obj_verts = obj_verts.unsqueeze(0)
        if obj_faces.dim() == 2:
            obj_faces = obj_faces.unsqueeze(0)
        obj_mesh = Meshes(verts=obj_verts, faces=obj_faces)
        
        # Reconstruct obj_sdf
        obj_sdf = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                  for k, v in debug_state["obj_sdf"].items()}
        
        # Reconstruct optimizer
        optimizer = cls(
            hand_wrapper=hand_wrapper,
            obj_mesh=obj_mesh,
            obj_sdf=obj_sdf,
            obj_points=debug_state["obj_points"].to(device),
            optimize_target=debug_state["optimize_target"],
            penetration_weight=debug_state["penetration_weight"],
            contact_weight=debug_state["contact_weight"],
            regularization_weight=debug_state["regularization_weight"],
            temporal_weight=debug_state.get("temporal_weight", 0.0),  # Default to 0.0 for backward compatibility
            max_iters=debug_state["max_iters"],
            lr=debug_state["lr"],
            device=device,
            optimize_root=debug_state.get("optimize_root", True),  # Default to True for backward compatibility
            use_contact_zone=debug_state.get("use_contact_zone", False),  # Default to False for backward compatibility
            mano_dir=mano_dir,
        )
        
        # Restore contact zone indices if they were saved
        if optimizer.use_contact_zone and "contact_zone_indices" in debug_state:
            optimizer.contact_zone_indices = {
                k: v.to(device) if isinstance(v, torch.Tensor) else torch.from_numpy(v).to(device)
                for k, v in debug_state["contact_zone_indices"].items()
            }
        
        # Extract inputs
        wTo_init = debug_state["wTo_init"].to(device)
        left_hand_params_init = debug_state["left_hand_params_init"].to(device)
        right_hand_params_init = debug_state["right_hand_params_init"].to(device)
        contact = debug_state["contact"].to(device)
        
        print(f"Loaded debug state from {load_path}")
        return optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact

    def optimize(
        self,
        wTo_init: torch.Tensor,
        left_hand_params_init: torch.Tensor,
        right_hand_params_init: torch.Tensor,
        contact: torch.Tensor,
        debug_save_path: Optional[str] = None,
        mano_dir: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Optimize hand articulation to reduce penetration and encourage contact.
        wTo and betas are kept fixed. When optimize_root=True, only translation (not orientation) is optimized.

        Hand params layout: [global_orient(3), transl(3), pca(15), betas(10)] = 31 dims,
        or 48 with betas concatenated.

        Args:
            wTo_init: (T, 9) or (T, 7) initial object pose parameters (fixed)
            left_hand_params_init: (T, 48) initial left hand parameters
            right_hand_params_init: (T, 48) initial right hand parameters
            contact: (T, 2) predicted contact values (used as weights)
            debug_save_path: Optional path to save debug state at the start of optimization
            mano_dir: Optional MANO directory path (required if debug_save_path is provided)

        Returns:
            Dictionary with optimized parameters
        """
        # Save debug state if requested
        if debug_save_path is not None:
            if mano_dir is None:
                raise ValueError("mano_dir must be provided when debug_save_path is set")
            self.save_debug_state(
                wTo_init=wTo_init,
                left_hand_params_init=left_hand_params_init,
                right_hand_params_init=right_hand_params_init,
                contact=contact,
                mano_dir=mano_dir,
                save_path=debug_save_path,
            )
        
        T = wTo_init.shape[0]

        # wTo: keep fixed, never optimize
        wTo_mat = geom_utils.se3_to_matrix_v2(wTo_init)  # (T, 4, 4)

        # Hand params: optimize PCA (indices 6:21) and optionally root translation (indices 3:6). Keep [21:] fixed.
        # When optimize_root=True, only optimize translation (3:6), not orientation (0:3).
        if self.optimize_root:
            # Keep global_orient fixed, only optimize transl
            left_global_orient = left_hand_params_init[..., :3].clone().detach()
            left_transl = left_hand_params_init[..., 3:6].clone().detach().requires_grad_(True)
            left_pca = left_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
            left_fixed_post = left_hand_params_init[..., 21:].clone().detach()
            
            right_global_orient = right_hand_params_init[..., :3].clone().detach()
            right_transl = right_hand_params_init[..., 3:6].clone().detach().requires_grad_(True)
            right_pca = right_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
            right_fixed_post = right_hand_params_init[..., 21:].clone().detach()
            
            left_transl_init = left_transl.clone().detach()
            right_transl_init = right_transl.clone().detach()
            optimizer_params = [left_transl, left_pca, right_transl, right_pca]
        else:
            # Keep global_orient and transl fixed
            left_fixed_pre = left_hand_params_init[..., :6].clone().detach()
            left_pca = left_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
            left_fixed_post = left_hand_params_init[..., 21:].clone().detach()
            
            right_fixed_pre = right_hand_params_init[..., :6].clone().detach()
            right_pca = right_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
            right_fixed_post = right_hand_params_init[..., 21:].clone().detach()
            
            optimizer_params = [left_pca, right_pca]

        left_pca_init = left_pca.clone().detach()
        right_pca_init = right_pca.clone().detach()

        # Create separate parameter groups: translation 10x slower, PCA at normal rate
        if self.optimize_root:
            optimizer = torch.optim.AdamW([
                {'params': [left_transl, right_transl], 'lr': self.lr / 10.0},  # Translation 10x slower
                {'params': [left_pca, right_pca], 'lr': self.lr}  # PCA at normal rate
            ])
        else:
            optimizer = torch.optim.AdamW(optimizer_params, lr=self.lr)

        for iteration in range(self.max_iters):
            optimizer.zero_grad()

            if self.optimize_root:
                left_hand_params = torch.cat([left_global_orient, left_transl, left_pca, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_global_orient, right_transl, right_pca, right_fixed_post], dim=-1)
            else:
                left_hand_params = torch.cat([left_fixed_pre, left_pca, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_fixed_pre, right_pca, right_fixed_post], dim=-1)

            obj_points_expanded = self.obj_points[None].expand(T, -1, -1)
            obj_points_world = mesh_utils.apply_transform(obj_points_expanded, wTo_mat)

            left_verts, left_faces, left_joints = self.hand_wrapper.hand_para2verts_faces_joints(
                left_hand_params, side="left"
            )
            right_verts, right_faces, right_joints = self.hand_wrapper.hand_para2verts_faces_joints(
                right_hand_params, side="right"
            )

            penetration_loss = self._compute_penetration_loss(
                left_verts, right_verts, wTo_mat
            )
            contact_loss = self._compute_contact_loss(
                left_joints, right_joints, obj_points_world, contact,
                left_verts=left_verts, right_verts=right_verts
            )
            if self.optimize_root:
                reg_loss = (
                    torch.mean((left_pca - left_pca_init) ** 2)
                    + torch.mean((right_pca - right_pca_init) ** 2)
                    + 10.0 * torch.mean((left_transl - left_transl_init) ** 2)  # 10x penalty for translation
                    + 10.0 * torch.mean((right_transl - right_transl_init) ** 2)  # 10x penalty for translation
                )
            else:
                reg_loss = (
                    torch.mean((left_pca - left_pca_init) ** 2)
                    + torch.mean((right_pca - right_pca_init) ** 2)
                )
            
            temporal_loss = self._compute_temporal_loss(
                left_hand_params, right_hand_params
            )

            total_loss = (
                self.penetration_weight * penetration_loss
                + self.contact_weight * contact_loss
                + self.regularization_weight * reg_loss
                + self.temporal_weight * temporal_loss
            )
            total_loss.backward()
            # print('grad', left_pca.grad.norm(), right_pca.grad.norm(), left_pca.norm(), right_pca.norm())
            optimizer.step()

            if iteration % 10 == 0:
                print(
                    f"Iteration {iteration}/{self.max_iters}: "
                    f"Loss={total_loss.item():.6f}, "
                    f"Pen={penetration_loss.item():.6f}, "
                    f"Contact={contact_loss.item():.6f}, "
                    f"Reg={reg_loss.item():.6f}, "
                    f"Temporal={temporal_loss.item():.6f}"
                )

        if self.optimize_root:
            left_hand_params_final = torch.cat(
                [left_global_orient, left_transl.detach(), left_pca.detach(), left_fixed_post], dim=-1
            )
            right_hand_params_final = torch.cat(
                [right_global_orient, right_transl.detach(), right_pca.detach(), right_fixed_post], dim=-1
            )
        else:
            left_hand_params_final = torch.cat(
                [left_fixed_pre, left_pca.detach(), left_fixed_post], dim=-1
            )
            right_hand_params_final = torch.cat(
                [right_fixed_pre, right_pca.detach(), right_fixed_post], dim=-1
            )

        return {
            "wTo": wTo_init.detach(),
            "left_hand_params": left_hand_params_final,
            "right_hand_params": right_hand_params_final,
        }
    
    def _compute_penetration_loss(
        self,
        left_verts: torch.Tensor,
        right_verts: torch.Tensor,
        wTo_mat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute penetration loss using SDF.
        
        Args:
            left_verts: (T, V, 3) left hand vertices
            right_verts: (T, V, 3) right hand vertices
            wTo_mat: (T, 4, 4) object poses
            
        Returns:
            Scalar penetration loss
        """
        # Flatten vertices
        all_verts = torch.cat([left_verts, right_verts], dim=1)  # (T, 2*V, 3)
        
        # Transform hand vertices from world frame to object frame
        # wTo_mat: (T, 4, 4) transforms object -> world
        # We need oTw = inv(wTo) to transform world -> object
        oTw_mat = geom_utils.inverse_rt_v2(wTo_mat)  # (T, 4, 4)
        all_verts_object = mesh_utils.apply_transform(all_verts, oTw_mat)  # (T, 2*V, 3)
        all_verts_flat = all_verts_object.reshape(-1, 3)  # (T*2*V, 3)

        # Query SDF for all vertices (now in object frame)
        sdf_values = query_sdf(all_verts_flat, self.obj_sdf)  # (T*2*V,)
        
        # Penetration: negative SDF values (points inside mesh)
        penetration_mask = sdf_values < -0.01
        penetration_depths = -sdf_values[penetration_mask]  # Only penetrating points
        
        if len(penetration_depths) > 0:
            penetration_loss = torch.mean(penetration_depths)
        else:
            penetration_loss = torch.tensor(0.0, device=self.device)
        
        return penetration_loss
    
    def _compute_contact_loss(
        self,
        left_joints: torch.Tensor,
        right_joints: torch.Tensor,
        obj_points_world: torch.Tensor,
        contact: torch.Tensor,
        left_verts: Optional[torch.Tensor] = None,
        right_verts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute contact loss using predicted contact values as weights.
        
        Args:
            left_joints: (T, 21, 3) left hand joints
            right_joints: (T, 21, 3) right hand joints
            obj_points_world: (T, P, 3) object points in world frame
            contact: (T, 2) predicted contact values (left, right)
            left_verts: (T, V, 3) left hand vertices (required if use_contact_zone=True)
            right_verts: (T, V, 3) right hand vertices (required if use_contact_zone=True)
            
        Returns:
            Scalar contact loss
        """
        T = left_joints.shape[0]
        
        if self.use_contact_zone:
            # Use vertices in contact zone instead of all joints
            if left_verts is None or right_verts is None:
                raise ValueError("left_verts and right_verts must be provided when use_contact_zone=True")
            
            # Select vertices in contact zone
            left_contact_verts = left_verts[:, self.contact_zone_indices["left"]]  # (T, N_left, 3)
            right_contact_verts = right_verts[:, self.contact_zone_indices["right"]]  # (T, N_right, 3)
            
            # Concatenate contact zone vertices
            all_contact_verts = torch.cat([left_contact_verts, right_contact_verts], dim=1)  # (T, N_left+N_right, 3)
            
            # Reshape for KNN
            all_contact_verts_flat = all_contact_verts.reshape(-1, 3)  # (T*(N_left+N_right), 3)
            obj_points_flat = obj_points_world.reshape(-1, 3)  # (T*P, 3)
            
            # Find nearest object points for each contact zone vertex
            dists_squared, _, _ = knn_points(
                all_contact_verts_flat[None],  # (1, T*(N_left+N_right), 3)
                obj_points_flat[None],  # (1, T*P, 3)
                K=1,
            )
            distances = torch.sqrt(dists_squared.squeeze(-1).squeeze(0))  # (T*(N_left+N_right),)
            
            # Reshape back to (T, N_left+N_right)
            n_left_contact = left_contact_verts.shape[1]
            n_right_contact = right_contact_verts.shape[1]
            distances = distances.reshape(T, n_left_contact + n_right_contact)
            
            # Split into left and right
            left_distances = distances[:, :n_left_contact]  # (T, N_left)
            right_distances = distances[:, n_left_contact:]  # (T, N_right)
            
            # Average distances per frame (since we have different numbers of vertices)
            left_distances = torch.mean(left_distances, dim=1, keepdim=True)  # (T, 1)
            right_distances = torch.mean(right_distances, dim=1, keepdim=True)  # (T, 1)
        else:
            # Original behavior: use all joints
            # Concatenate joints
            all_joints = torch.cat([left_joints, right_joints], dim=1)  # (T, 42, 3)
            
            # Reshape for KNN
            all_joints_flat = all_joints.reshape(-1, 3)  # (T*42, 3)
            obj_points_flat = obj_points_world.reshape(-1, 3)  # (T*P, 3)
            
            # Find nearest object points for each joint
            dists_squared, _, _ = knn_points(
                all_joints_flat[None],  # (1, T*42, 3)
                obj_points_flat[None],  # (1, T*P, 3)
                K=1,
            )
            distances = torch.sqrt(dists_squared.squeeze(-1).squeeze(0))  # (T*42,)
            
            # Reshape back to (T, 42)
            distances = distances.reshape(T, 42)
            
            # Split into left and right
            left_distances = distances[:, :21]  # (T, 21)
            right_distances = distances[:, 21:]  # (T, 21)
            
            # Average distances per frame
            left_distances = torch.mean(left_distances, dim=1, keepdim=True)  # (T, 1)
            right_distances = torch.mean(right_distances, dim=1, keepdim=True)  # (T, 1)
        
        # Use contact predictions as weights (NOT thresholded)
        left_contact_weights = contact[:, 0:1]  # (T, 1)
        right_contact_weights = contact[:, 1:2]  # (T, 1)
        
        # Weighted contact loss
        left_contact_loss = torch.mean(left_contact_weights * left_distances)
        right_contact_loss = torch.mean(right_contact_weights * right_distances)
        
        contact_loss = left_contact_loss + right_contact_loss
        
        return contact_loss
    
    def _compute_temporal_loss(
        self,
        left_hand_params: torch.Tensor,
        right_hand_params: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute temporal loss to penalize acceleration (second-order difference) in Cartesian space.
        Performs forward kinematics first to get joint positions, then computes acceleration in 3D space.
        
        Args:
            left_hand_params: (T, D) left hand parameters
            right_hand_params: (T, D) right hand parameters
            
        Returns:
            Scalar temporal loss (acceleration penalty in Cartesian space)
        """
        
        # Perform forward kinematics to get joint positions in Cartesian space
        _, _, left_joints = self.hand_wrapper.hand_para2verts_faces_joints(
            left_hand_params, side="left"
        )  # (T, 21, 3)
        _, _, right_joints = self.hand_wrapper.hand_para2verts_faces_joints(
            right_hand_params, side="right"
        )  # (T, 21, 3)
        
        # Compute velocity in Cartesian space (first-order difference)
        # velocity[t] = joints[t+1] - joints[t]
        left_velocity = left_joints[1:] - left_joints[:-1]  # (T-1, 21, 3)
        right_velocity = right_joints[1:] - right_joints[:-1]  # (T-1, 21, 3)
        
        # Compute acceleration in Cartesian space (second-order difference)
        # acceleration[t] = velocity[t+1] - velocity[t]
        left_acceleration = left_velocity[1:] - left_velocity[:-1]  # (T-2, 21, 3)
        right_acceleration = right_velocity[1:] - right_velocity[:-1]  # (T-2, 21, 3)
        
        # Penalize large accelerations (L2 norm per joint, then average)
        left_accel_norm = torch.mean(left_acceleration ** 2)
        right_accel_norm = torch.mean(right_acceleration ** 2)
        
        temporal_loss = left_accel_norm + right_accel_norm
        
        return temporal_loss


def _vis_penetration_test(
    verts_mesh: np.ndarray,
    faces_mesh: np.ndarray,
    points: torch.Tensor,
    sdf_values: torch.Tensor,
    out_path: str,
    title: str = "",
) -> None:
    """Visualize points: inside (sdf < 0) red, outside green; mesh as gray surface."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")

    triangles = verts_mesh[faces_mesh]
    coll = Poly3DCollection(triangles, alpha=0.2, facecolor="gray", edgecolor="none")
    ax.add_collection3d(coll)

    pts_np = points.detach().cpu().numpy()
    sdf_np = sdf_values.detach().cpu().numpy()
    inside = pts_np[sdf_np < 0]
    outside = pts_np[sdf_np >= 0]
    if len(inside) > 0:
        ax.scatter(inside[:, 0], inside[:, 1], inside[:, 2], c="red", s=8, alpha=0.8, label="inside")
    if len(outside) > 0:
        ax.scatter(outside[:, 0], outside[:, 1], outside[:, 2], c="green", s=8, alpha=0.8, label="outside")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title or "Penetration test")
    pts_all = np.vstack([verts_mesh, pts_np])
    mn, mx = pts_all.min(axis=0), pts_all.max(axis=0)
    r = (mx - mn).max() / 2
    c = (mn + mx) / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


def test_penetration_loss(
    mesh_path: str,
    n_points: int = 2000,
    max_iters: int = 100,
    lr: float = 1e-4,
    vis_every: int = 10,
    out_dir: str = "test_penetration_loss_vis",
    voxel_resolution: int = 64,
    device: str = "cuda",
    cache_path: Optional[str] = None,
    scale: float = 1.5,
) -> None:
    """
    Toy test for _compute_penetration_loss: load one object, randomly sample points,
    optimize them w.r.t. penetration loss, visualize inside (red) / outside (green) every vis_every iters.
    
    Args:
        mesh_path: Path to mesh file
        n_points: Number of points to sample
        max_iters: Maximum optimization iterations
        lr: Learning rate
        vis_every: Visualize every N iterations
        out_dir: Output directory for visualizations
        voxel_resolution: SDF voxel resolution
        device: Device to use
        cache_path: Optional path to cache SDF
        scale: Scaling factor for SDF mesh bounding box (default: 1.2)
    """
    import os

    os.makedirs(out_dir, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    mesh = trimesh.load(mesh_path)
    if hasattr(mesh, "geometry") and mesh.geometry:
        mesh = list(mesh.geometry.values())[0]
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    centroid = mesh.bounding_box.centroid
    extents = mesh.bounding_box.extents
    half = extents / 2.0
    # Sample points around object so many start inside
    rng = np.random.default_rng(42)
    pts = centroid + (rng.uniform(-1.2, 1.2, (n_points, 3)) * half)
    pts = pts.astype(np.float32)

    obj_sdf = generate_sdf_from_mesh(
        watertight_mesh_path=mesh_path,
        voxel_resolution=voxel_resolution,
        cache_path=cache_path,
        scale=scale,
        device=device,
    )

    points = torch.tensor(pts, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([points], lr=lr)

    for it in range(max_iters):
        optimizer.zero_grad()
        sdf_values = query_sdf(points, obj_sdf)
        penetration_mask = sdf_values < 0
        penetration_depths = -sdf_values[penetration_mask]
        if penetration_depths.numel() > 0:
            loss = torch.mean(penetration_depths)
        else:
            loss = 0.0 * points.sum()
        loss.backward()
        optimizer.step()

        if it % vis_every == 0:
            with torch.no_grad():
                sdf_vis = query_sdf(points, obj_sdf)
            path = osp.join(out_dir, f"iter_{it:04d}.png")
            _vis_penetration_test(
                verts, faces, points, sdf_vis, path,
                title=f"iter {it} loss={loss.item():.4f} n_inside={(sdf_vis < 0).sum().item()}",
            )
            print(f"iter {it}: loss={loss.item():.4f} n_inside={(sdf_values < 0).sum().item()} -> {path}")

    print(f"Done. Visualizations saved to {out_dir}")



def scale_to_unit_cube(mesh, scale=1.0):
    """
    Scale mesh to fit in a cube from [-scale, scale]^3 centered at origin.
    Default scale=1.0 means the mesh fits in [-1, 1]^3.
    
    Args:
        mesh: Trimesh mesh
        scale: Half-size of the cube (default: 1.0 for [-1, 1]^3)
    
    Returns:
        Scaled Trimesh mesh
    """
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump().sum()

    vertices = mesh.vertices - mesh.bounding_box.centroid
    vertices *= 2.0 * scale / np.max(mesh.bounding_box.extents)

    return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)


def my_mesh_to_voxels(mesh, voxel_resolution=64, surface_point_method='scan', sign_method='normal', scan_count=100, scan_resolution=400, sample_point_count=10000000, normal_sample_count=11, pad=False, check_result=False, return_gradients=False, scale=1.0, ):
    mesh = scale_to_unit_cube(mesh, scale=scale)

    surface_point_cloud = get_surface_point_cloud(mesh, surface_point_method, 3**0.5, scan_count, scan_resolution, sample_point_count, sign_method=='normal')

    return surface_point_cloud.get_voxels(voxel_resolution, sign_method=='depth', normal_sample_count, pad, check_result, return_gradients)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Test penetration loss: optimize random points w.r.t. SDF.")
    ap.add_argument("--mesh_path", type=str, default="data/HOT3D-CLIP/object_models_eval/obj_000001.glb")
    ap.add_argument("--n_points", type=int, default=500)
    ap.add_argument("--max_iters", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--vis_every", type=int, default=10)
    ap.add_argument("--out_dir", type=str, default="test_penetration_loss_vis")
    ap.add_argument("--voxel_resolution", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--cache_path", type=str, default=None)
    ap.add_argument("--scale", type=float, default=1.2, help="Scaling factor for SDF mesh bounding box (default: 1.2)")
    args = ap.parse_args()

    test_penetration_loss(
        mesh_path=args.mesh_path,
        n_points=args.n_points,
        max_iters=args.max_iters,
        lr=args.lr,
        vis_every=args.vis_every,
        out_dir=args.out_dir,
        voxel_resolution=args.voxel_resolution,
        device=args.device,
        cache_path=args.cache_path or None,
        scale=args.scale,
    )
