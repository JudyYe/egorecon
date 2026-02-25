"""
Debug script for comparing PCA vs Pose optimization in CollisionOptimizer.

This script loads a cached debug state and runs two optimization versions:
1. Version A: Optimize PCA parameters (current implementation)
2. Version B: Optimize full pose parameters directly

Then compares:
- Loss convergence speed (how fast loss drops)
- Final loss values
- Loss reduction rate
- Iterations to reach loss thresholds
"""

import os
import os.path as osp
import argparse

import torch
from jutils import geom_utils, mesh_utils

from egorecon.manip.model.collision_optimizer import CollisionOptimizer
from egorecon.utils.motion_repr import HandWrapper


def optimize_pca_version(optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact, optimize_root=False):
    """Version A: Optimize PCA parameters (current implementation)."""
    print("\n" + "="*80)
    print("VERSION A: Optimizing PCA Parameters" + (" (with root)" if optimize_root else ""))
    print("="*80)
    
    T = wTo_init.shape[0]
    device = optimizer.device
    
    # Track loss history
    loss_history = []
    penetration_history = []
    contact_history = []
    reg_history = []
    
    # Replicate the optimization loop to track losses
    wTo_mat = geom_utils.se3_to_matrix_v2(wTo_init)  # (T, 4, 4)
    
    if optimize_root:
        # Allow global_orient and transl to be optimized
        left_root = left_hand_params_init[..., :6].clone().detach().requires_grad_(True)
        left_pca = left_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
        left_fixed_post = left_hand_params_init[..., 21:].clone().detach()
        
        right_root = right_hand_params_init[..., :6].clone().detach().requires_grad_(True)
        right_pca = right_hand_params_init[..., 6:21].clone().detach().requires_grad_(True)
        right_fixed_post = right_hand_params_init[..., 21:].clone().detach()
        
        left_root_init = left_root.clone().detach()
        right_root_init = right_root.clone().detach()
        optimizer_params = [left_root, left_pca, right_root, right_pca]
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
    
    optimizer_pca = torch.optim.LBFGS(optimizer_params, lr=optimizer.lr, max_iter=20, history_size=100)
    
    def closure_pca():
        optimizer_pca.zero_grad()
        
        if optimize_root:
            left_hand_params = torch.cat([left_root, left_pca, left_fixed_post], dim=-1)
            right_hand_params = torch.cat([right_root, right_pca, right_fixed_post], dim=-1)
        else:
            left_hand_params = torch.cat([left_fixed_pre, left_pca, left_fixed_post], dim=-1)
            right_hand_params = torch.cat([right_fixed_pre, right_pca, right_fixed_post], dim=-1)
        
        obj_points_expanded = optimizer.obj_points[None].expand(T, -1, -1)
        obj_points_world = mesh_utils.apply_transform(obj_points_expanded, wTo_mat)
        
        left_verts, left_faces, left_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints(
            left_hand_params, side="left"
        )
        right_verts, right_faces, right_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints(
            right_hand_params, side="right"
        )
        
        penetration_loss = optimizer._compute_penetration_loss(
            left_verts, right_verts, wTo_mat
        )
        contact_loss = optimizer._compute_contact_loss(
            left_joints, right_joints, obj_points_world, contact
        )
        if optimize_root:
            reg_loss = (
                torch.mean((left_pca - left_pca_init) ** 2)
                + torch.mean((right_pca - right_pca_init) ** 2)
                + torch.mean((left_root - left_root_init) ** 2)
                + torch.mean((right_root - right_root_init) ** 2)
            )
        else:
            reg_loss = (
                torch.mean((left_pca - left_pca_init) ** 2)
                + torch.mean((right_pca - right_pca_init) ** 2)
            )
        
        total_loss = (
            optimizer.penetration_weight * penetration_loss
            + optimizer.contact_weight * contact_loss
            + optimizer.regularization_weight * reg_loss
        )
        
        total_loss.backward()
        return total_loss
    
    for iteration in range(optimizer.max_iters):
        # LBFGS requires calling step with closure
        loss_val = optimizer_pca.step(closure_pca)
        
        # Compute losses for tracking (need to recompute since closure doesn't return components)
        with torch.no_grad():
            if optimize_root:
                left_hand_params = torch.cat([left_root, left_pca, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_root, right_pca, right_fixed_post], dim=-1)
            else:
                left_hand_params = torch.cat([left_fixed_pre, left_pca, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_fixed_pre, right_pca, right_fixed_post], dim=-1)
            
            obj_points_expanded = optimizer.obj_points[None].expand(T, -1, -1)
            obj_points_world = mesh_utils.apply_transform(obj_points_expanded, wTo_mat)
            
            left_verts, left_faces, left_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints(
                left_hand_params, side="left"
            )
            right_verts, right_faces, right_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints(
                right_hand_params, side="right"
            )
            
            penetration_loss = optimizer._compute_penetration_loss(
                left_verts, right_verts, wTo_mat
            )
            contact_loss = optimizer._compute_contact_loss(
                left_joints, right_joints, obj_points_world, contact
            )
            reg_loss = (
                torch.mean((left_pca - left_pca_init) ** 2)
                + torch.mean((right_pca - right_pca_init) ** 2)
            )
            
            total_loss = (
                optimizer.penetration_weight * penetration_loss
                + optimizer.contact_weight * contact_loss
                + optimizer.regularization_weight * reg_loss
            )
        
        # Track losses
        loss_history.append(total_loss.item())
        penetration_history.append(penetration_loss.item())
        contact_history.append(contact_loss.item())
        reg_history.append(reg_loss.item())
        
        # Print loss at every iteration
        print(
            f"Iter {iteration:4d}/{optimizer.max_iters}: "
            f"Loss={total_loss.item():.6f}, "
            f"Pen={penetration_loss.item():.6f}, "
            f"Contact={contact_loss.item():.6f}, "
            f"Reg={reg_loss.item():.6f}"
        )
    
    if optimize_root:
        left_hand_params_final = torch.cat(
            [left_root.detach(), left_pca.detach(), left_fixed_post], dim=-1
        )
        right_hand_params_final = torch.cat(
            [right_root.detach(), right_pca.detach(), right_fixed_post], dim=-1
        )
    else:
        left_hand_params_final = torch.cat(
            [left_fixed_pre, left_pca.detach(), left_fixed_post], dim=-1
        )
        right_hand_params_final = torch.cat(
            [right_fixed_pre, right_pca.detach(), right_fixed_post], dim=-1
        )
    
    result = {
        "wTo": wTo_init.detach(),
        "left_hand_params": left_hand_params_final,
        "right_hand_params": right_hand_params_final,
    }
    
    return result, {
        "loss": loss_history,
        "penetration": penetration_history,
        "contact": contact_history,
        "reg": reg_history,
    }


def optimize_pose_version(optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact, optimize_root=False):
    """Version B: Optimize full pose parameters directly."""
    print("\n" + "="*80)
    print("VERSION B: Optimizing Full Pose Parameters" + (" (with root)" if optimize_root else ""))
    print("="*80)
    
    T = wTo_init.shape[0]
    device = optimizer.device
    
    # Convert PCA to full pose for initialization
    left_pca_init = left_hand_params_init[..., 6:21].clone().detach()
    right_pca_init = right_hand_params_init[..., 6:21].clone().detach()
    
    left_pose_init = optimizer.hand_wrapper.pca_to_pose(left_pca_init, side="left")  # (T, 45)
    right_pose_init = optimizer.hand_wrapper.pca_to_pose(right_pca_init, side="right")  # (T, 45)
    
    if optimize_root:
        # Allow global_orient and transl to be optimized
        left_root = left_hand_params_init[..., :6].clone().detach().requires_grad_(True)
        left_pose = left_pose_init.clone().detach().requires_grad_(True)
        left_fixed_post = left_hand_params_init[..., 21:].clone().detach()
        
        right_root = right_hand_params_init[..., :6].clone().detach().requires_grad_(True)
        right_pose = right_pose_init.clone().detach().requires_grad_(True)
        right_fixed_post = right_hand_params_init[..., 21:].clone().detach()
        
        left_root_init = left_root.clone().detach()
        right_root_init = right_root.clone().detach()
        optimizer_params = [left_root, left_pose, right_root, right_pose]
    else:
        # Keep global_orient and transl fixed
        left_fixed_pre = left_hand_params_init[..., :6].clone().detach()
        left_pose = left_pose_init.clone().detach().requires_grad_(True)
        left_fixed_post = left_hand_params_init[..., 21:].clone().detach()
        
        right_fixed_pre = right_hand_params_init[..., :6].clone().detach()
        right_pose = right_pose_init.clone().detach().requires_grad_(True)
        right_fixed_post = right_hand_params_init[..., 21:].clone().detach()
        
        optimizer_params = [left_pose, right_pose]
    
    left_pose_init_ref = left_pose.clone().detach()
    right_pose_init_ref = right_pose.clone().detach()
    
    optimizer_pose = torch.optim.LBFGS(optimizer_params, lr=optimizer.lr, max_iter=20, history_size=100)
    
    wTo_mat = geom_utils.se3_to_matrix_v2(wTo_init)  # (T, 4, 4)
    
    # Track loss history
    loss_history = []
    penetration_history = []
    contact_history = []
    reg_history = []
    
    def closure_pose():
        optimizer_pose.zero_grad()
        
        # Construct hand params with pose instead of PCA
        # hand_para: [global_orient(3), transl(3), pose(45), betas(10)] = 61 dims
        if optimize_root:
            left_hand_params = torch.cat([left_root, left_pose, left_fixed_post], dim=-1)
            right_hand_params = torch.cat([right_root, right_pose, right_fixed_post], dim=-1)
        else:
            left_hand_params = torch.cat([left_fixed_pre, left_pose, left_fixed_post], dim=-1)
            right_hand_params = torch.cat([right_fixed_pre, right_pose, right_fixed_post], dim=-1)
        
        obj_points_expanded = optimizer.obj_points[None].expand(T, -1, -1)
        obj_points_world = mesh_utils.apply_transform(obj_points_expanded, wTo_mat)
        
        # Use pose-aware forward kinematics
        left_verts, left_faces, left_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints_with_pose(
            left_hand_params, side="left"
        )
        right_verts, right_faces, right_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints_with_pose(
            right_hand_params, side="right"
        )
        
        penetration_loss = optimizer._compute_penetration_loss(
            left_verts, right_verts, wTo_mat
        )
        contact_loss = optimizer._compute_contact_loss(
            left_joints, right_joints, obj_points_world, contact
        )
        if optimize_root:
            reg_loss = (
                torch.mean((left_pose - left_pose_init_ref) ** 2)
                + torch.mean((right_pose - right_pose_init_ref) ** 2)
                + torch.mean((left_root - left_root_init) ** 2)
                + torch.mean((right_root - right_root_init) ** 2)
            )
        else:
            reg_loss = (
                torch.mean((left_pose - left_pose_init_ref) ** 2)
                + torch.mean((right_pose - right_pose_init_ref) ** 2)
            )
        
        total_loss = (
            optimizer.penetration_weight * penetration_loss
            + optimizer.contact_weight * contact_loss
            + optimizer.regularization_weight * reg_loss
        )
        
        total_loss.backward()
        return total_loss
    
    for iteration in range(optimizer.max_iters):
        # LBFGS requires calling step with closure
        loss_val = optimizer_pose.step(closure_pose)
        
        # Compute losses for tracking (need to recompute since closure doesn't return components)
        with torch.no_grad():
            if optimize_root:
                left_hand_params = torch.cat([left_root, left_pose, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_root, right_pose, right_fixed_post], dim=-1)
            else:
                left_hand_params = torch.cat([left_fixed_pre, left_pose, left_fixed_post], dim=-1)
                right_hand_params = torch.cat([right_fixed_pre, right_pose, right_fixed_post], dim=-1)
            
            obj_points_expanded = optimizer.obj_points[None].expand(T, -1, -1)
            obj_points_world = mesh_utils.apply_transform(obj_points_expanded, wTo_mat)
            
            left_verts, left_faces, left_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints_with_pose(
                left_hand_params, side="left"
            )
            right_verts, right_faces, right_joints = optimizer.hand_wrapper.hand_para2verts_faces_joints_with_pose(
                right_hand_params, side="right"
            )
            
            penetration_loss = optimizer._compute_penetration_loss(
                left_verts, right_verts, wTo_mat
            )
            contact_loss = optimizer._compute_contact_loss(
                left_joints, right_joints, obj_points_world, contact
            )
            if optimize_root:
                reg_loss = (
                    torch.mean((left_pose - left_pose_init_ref) ** 2)
                    + torch.mean((right_pose - right_pose_init_ref) ** 2)
                    + torch.mean((left_root - left_root_init) ** 2)
                    + torch.mean((right_root - right_root_init) ** 2)
                )
            else:
                reg_loss = (
                    torch.mean((left_pose - left_pose_init_ref) ** 2)
                    + torch.mean((right_pose - right_pose_init_ref) ** 2)
                )
            
            total_loss = (
                optimizer.penetration_weight * penetration_loss
                + optimizer.contact_weight * contact_loss
                + optimizer.regularization_weight * reg_loss
            )
        
        # Track losses
        loss_history.append(total_loss.item())
        penetration_history.append(penetration_loss.item())
        contact_history.append(contact_loss.item())
        reg_history.append(reg_loss.item())
        
        # Print loss at every iteration
        print(
            f"Iter {iteration:4d}/{optimizer.max_iters}: "
            f"Loss={total_loss.item():.6f}, "
            f"Pen={penetration_loss.item():.6f}, "
            f"Contact={contact_loss.item():.6f}, "
            f"Reg={reg_loss.item():.6f}"
        )
    
    # Convert optimized pose back to PCA for comparison
    left_pose_opt = left_pose.detach()
    right_pose_opt = right_pose.detach()
    
    left_pca_opt = optimizer.hand_wrapper.pose_to_pca(left_pose_opt, side="left")
    right_pca_opt = optimizer.hand_wrapper.pose_to_pca(right_pose_opt, side="right")
    
    if optimize_root:
        left_hand_params_final = torch.cat(
            [left_root.detach(), left_pca_opt, left_fixed_post], dim=-1
        )
        right_hand_params_final = torch.cat(
            [right_root.detach(), right_pca_opt, right_fixed_post], dim=-1
        )
    else:
        left_hand_params_final = torch.cat(
            [left_fixed_pre, left_pca_opt, left_fixed_post], dim=-1
        )
        right_hand_params_final = torch.cat(
            [right_fixed_pre, right_pca_opt, right_fixed_post], dim=-1
        )
    
    result = {
        "wTo": wTo_init.detach(),
        "left_hand_params": left_hand_params_final,
        "right_hand_params": right_hand_params_final,
    }
    
    return result, {
        "loss": loss_history,
        "penetration": penetration_history,
        "contact": contact_history,
        "reg": reg_history,
    }


def compare_results(result_pca, result_pose, history_pca, history_pose, max_iters):
    """Compare results from both optimization versions."""
    print("\n" + "="*80)
    print("COMPARISON RESULTS - LOSS CONVERGENCE")
    print("="*80)
    
    loss_pca = history_pca["loss"]
    loss_pose = history_pose["loss"]
    
    # Initial and final losses
    initial_loss_pca = loss_pca[0]
    final_loss_pca = loss_pca[-1]
    initial_loss_pose = loss_pose[0]
    final_loss_pose = loss_pose[-1]
    
    print(f"\nInitial Loss:")
    print(f"  PCA version:  {initial_loss_pca:.6f}")
    print(f"  Pose version: {initial_loss_pose:.6f}")
    
    print(f"\nFinal Loss:")
    print(f"  PCA version:  {final_loss_pca:.6f}")
    print(f"  Pose version: {final_loss_pose:.6f}")
    
    # Loss reduction
    reduction_pca = (initial_loss_pca - final_loss_pca) / initial_loss_pca * 100
    reduction_pose = (initial_loss_pose - final_loss_pose) / initial_loss_pose * 100
    
    print(f"\nLoss Reduction:")
    print(f"  PCA version:  {reduction_pca:.2f}% ({initial_loss_pca:.6f} -> {final_loss_pca:.6f})")
    print(f"  Pose version: {reduction_pose:.2f}% ({initial_loss_pose:.6f} -> {final_loss_pose:.6f})")
    
    # Loss reduction rate (average loss drop per iteration)
    avg_drop_pca = (initial_loss_pca - final_loss_pca) / max_iters
    avg_drop_pose = (initial_loss_pose - final_loss_pose) / max_iters
    
    print(f"\nAverage Loss Drop per Iteration:")
    print(f"  PCA version:  {avg_drop_pca:.8f}")
    print(f"  Pose version: {avg_drop_pose:.8f}")
    if avg_drop_pose > 0:
        print(f"  Pose is {avg_drop_pose / avg_drop_pca:.2f}x faster at dropping loss")
    
    # Find iterations to reach certain loss thresholds
    thresholds = [0.9, 0.75, 0.5, 0.25, 0.1]  # Fractions of initial loss
    print(f"\nIterations to Reach Loss Thresholds (as fraction of initial loss):")
    for threshold in thresholds:
        target_pca = initial_loss_pca * threshold
        target_pose = initial_loss_pose * threshold
        
        iter_pca = next((i for i, l in enumerate(loss_pca) if l <= target_pca), max_iters)
        iter_pose = next((i for i, l in enumerate(loss_pose) if l <= target_pose), max_iters)
        
        print(f"  {threshold*100:.0f}% of initial: PCA={iter_pca}, Pose={iter_pose}")
    
    # Loss components comparison
    print(f"\nFinal Loss Components:")
    print(f"  PCA - Penetration: {history_pca['penetration'][-1]:.6f}, Contact: {history_pca['contact'][-1]:.6f}, Reg: {history_pca['reg'][-1]:.6f}")
    print(f"  Pose - Penetration: {history_pose['penetration'][-1]:.6f}, Contact: {history_pose['contact'][-1]:.6f}, Reg: {history_pose['reg'][-1]:.6f}")
    
    # Compare final parameters
    left_diff = torch.mean((result_pca["left_hand_params"] - result_pose["left_hand_params"]) ** 2)
    right_diff = torch.mean((result_pca["right_hand_params"] - result_pose["right_hand_params"]) ** 2)
    
    print(f"\nParameter Differences (MSE):")
    print(f"  Left hand:  {left_diff.item():.6f}")
    print(f"  Right hand: {right_diff.item():.6f}")
    
    # Compare PCA components specifically
    left_pca_pca = result_pca["left_hand_params"][..., 6:21]
    left_pca_pose = result_pose["left_hand_params"][..., 6:21]
    right_pca_pca = result_pca["right_hand_params"][..., 6:21]
    right_pca_pose = result_pose["right_hand_params"][..., 6:21]
    
    left_pca_diff = torch.mean((left_pca_pca - left_pca_pose) ** 2)
    right_pca_diff = torch.mean((right_pca_pca - right_pca_pose) ** 2)
    
    print(f"\nPCA Component Differences (MSE):")
    print(f"  Left hand:  {left_pca_diff.item():.6f}")
    print(f"  Right hand: {right_pca_diff.item():.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Debug CollisionOptimizer: Compare PCA vs Pose optimization"
    )
    parser.add_argument(
        "--debug_state_path",
        type=str,
        required=True,
        help="Path to saved debug state file"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)"
    )
    parser.add_argument(
        "--run_pca",
        action="store_true",
        help="Run PCA optimization version"
    )
    parser.add_argument(
        "--run_pose",
        action="store_true",
        help="Run pose optimization version"
    )
    parser.add_argument(
        "--max_iters",
        type=int,
        default=None,
        help="Override max iterations (default: use value from debug state)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate (default: use value from debug state)"
    )
    parser.add_argument(
        "--root",
        action="store_true",
        help="Also optimize global orientation and translation (root parameters)"
    )
    args = parser.parse_args()
    
    # If neither flag is set, run both
    if not args.run_pca and not args.run_pose:
        args.run_pca = True
        args.run_pose = True
    
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    
    # Load debug state
    print(f"Loading debug state from {args.debug_state_path}...")
    optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact = (
        CollisionOptimizer.load_debug_state(args.debug_state_path, device=args.device)
    )
    
    # Override max_iters if provided
    if args.max_iters is not None:
        optimizer.max_iters = args.max_iters
        print(f"Overriding max_iters to {args.max_iters}")
    
    # Override lr if provided
    if args.lr is not None:
        optimizer.lr = args.lr
        print(f"Overriding lr to {args.lr}")
    
    print(f"Loaded state:")
    print(f"  Sequence length: {wTo_init.shape[0]}")
    print(f"  Max iterations: {optimizer.max_iters}")
    print(f"  Learning rate: {optimizer.lr}")
    print(f"  Device: {optimizer.device}")
    
    result_pca = None
    result_pose = None
    history_pca = None
    history_pose = None
    
    # Run PCA version
    if args.run_pca:
        result_pca, history_pca = optimize_pca_version(
            optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact,
            optimize_root=args.root
        )
    
    # Run pose version
    if args.run_pose:
        result_pose, history_pose = optimize_pose_version(
            optimizer, wTo_init, left_hand_params_init, right_hand_params_init, contact,
            optimize_root=args.root
        )
    
    # Compare results if both versions were run
    if result_pca is not None and result_pose is not None:
        compare_results(result_pca, result_pose, history_pca, history_pose, optimizer.max_iters)
    
    print("\n" + "="*80)
    print("Debug session complete!")
    print("="*80)


if __name__ == "__main__":
    main()
