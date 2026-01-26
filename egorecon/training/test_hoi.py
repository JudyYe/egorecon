import os
import os.path as osp
# print compute node name
import pickle
from copy import deepcopy
from glob import glob
from pathlib import Path
import json

import hydra
import imageio
import numpy as np
import torch
from jutils import geom_utils, model_utils
from move_utils import slurm_utils
from omegaconf import OmegaConf
from PIL import Image
from pytorch3d.structures import Meshes
from tqdm import tqdm
from eval.eval_hoi import eval_hotclip_pose6d, eval_hotclip_joints, eval_hotclip_hoi
from ..manip.data import build_dataloader
from ..manip.data.hand2obj_w_geom_motion import _get_image_dir_path
from ..manip.model import build_model, fncmano_jax
from ..manip.model.guidance_optimizer_hoi_jax import (
    do_guidance_optimization, JaxGuidanceParams
)
from ..manip.model.transformer_hand_to_object_diffusion_model import (
    CondGaussianDiffusion,
)
from ..utils.motion_repr import HandWrapper
from ..visualization.pt3d_visualizer import Pt3dVisualizer
from .trainer_hoi import (
    vis_gen_process,
    vis_one_from_cam_side,
)

device = torch.device("cuda:0")


def _pt3d_viz_dataset_kwargs(opt):
    """Return Pt3dVisualizer kwargs from testdata (lib, dataset_name, object_mesh_dir) for H2O etc."""
    out = {}
    if not hasattr(opt, "testdata"):
        return out
    td = opt.testdata
    out["lib"] = td.name
    out["dataset_name"] = td.name
    if OmegaConf.select(td, "object_mesh_dir") is not None:
        out["object_mesh_dir"] = str(td.object_mesh_dir)
    return out


def build_model_from_ckpt(opt):
    cfg_file = os.path.join(opt.exp_dir, "opt.yaml")
    with open(cfg_file, "r") as f:
        cfg = OmegaConf.load(f)
    diffusion_model = build_model(cfg)

    ckpt = torch.load(opt.ckpt)
    model_utils.load_my_state_dict(diffusion_model, ckpt["model"])
    diffusion_model.to(device)
    return diffusion_model


def extract_hoi(
    demo_id,
    fname,
    data_cfg=None,
):
    if data_cfg is None:
        # Default to HOT3D-CLIP format for backward compatibility
        image_dir = f"data/HOT3D-CLIP/extract_images-rot90/clip-{demo_id}"
        target_size = (360, 360)
    else:
        image_dir = _get_image_dir_path(data_cfg, demo_id)
        # Handle different image dimensions based on dataset
        dataset_name = data_cfg.name
        if dataset_name == "h2o":
            # H2O: 720x1080 -> maintain aspect ratio (2:3) -> (360, 540)
            target_size = (360, 540)
        else:
            # HOT3D-CLIP: 1408x1408 square -> (360, 360)
            target_size = (360, 360)
    
    image_paths = glob(osp.join(image_dir, "*.*g"))
    print(f"query {osp.join(image_dir, '*.*g')}, found {len(image_paths)} images")
    image_paths = sorted(image_paths)
    images = [Image.open(image_path) for image_path in image_paths]
    images = [image.convert("RGB") for image in images]
    images = [image.resize(target_size) for image in images]
    os.makedirs(osp.dirname(fname), exist_ok=True)
    imageio.mimwrite(fname, images, fps=30)


@torch.no_grad()
def patch_wTc(diffusion_model: CondGaussianDiffusion, dl, opt):
    model_cfg = diffusion_model.opt

    # add guidance
    for b, batch in enumerate(tqdm(dl)):
        if opt.test_num > 0 and b >= opt.test_num:
            break
        b = batch["ind"][0]
        # if b.item() != 484:
        #     continue
        index = f"{batch['demo_id'][0]}_{batch['object_id'][0]}"
        save_file = osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl")
        with open(save_file, "rb") as f:
            pred_dict = pickle.load(f)

        pred_dict["wTc"] = batch["wTc"][0].cpu().numpy()

        with open(save_file, "wb") as f:
            pickle.dump(pred_dict, f)


def get_pred_obs_from_fp(sample, model_cfg):
    obs = CondGaussianDiffusion.get_obs(
        model_cfg, guide=True, batch=sample, shape=sample["target"].shape
    )
    device = sample["target"].device
    B, T = sample["condition"].shape[:2]

    pred = {
        "wTo": sample["wTo_shelf"],
        "left_hand_params": sample["noisy_left_hand_params"],
        "right_hand_params": sample["noisy_right_hand_params"],
        "contact": torch.zeros(
            [B, T, 2], device=device
        ),  # nothing just for consistency
    }
    return pred, obs


def test_fp(dl, opt, model_cfg):
    hand_wrapper = HandWrapper(opt.paths.mano_dir).to(device)
    viz_kw = {
        "exp_name": opt.expname,
        "save_dir": osp.join(opt.exp_dir, opt.test_folder),
        "mano_models_dir": opt.paths.mano_dir,
        "object_mesh_dir": opt.paths.object_mesh_dir,
    }
    viz_kw.update(_pt3d_viz_dataset_kwargs(opt))
    viz_off = Pt3dVisualizer(**viz_kw)
    left_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="left")
    right_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="right")

    for b, batch in enumerate(tqdm(dl)):
        if opt.test_num > 0 and b >= opt.test_num:
            break
        b = batch["ind"][0]
        # 001890_000030
        index = f"{batch['demo_id'][0]}_{batch['object_id'][0]}"
        B, T = batch["condition"].shape[:2]
        post_file = osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl")
        if osp.exists(post_file):
            continue
        sample = batch = model_utils.to_cuda(batch)
        # guide FP !
        pred_dict, obs = get_pred_obs_from_fp(sample, model_cfg)

        # vis GT here:
        if "wTo" in sample:
            wTo = sample["wTo"][0]
        elif "target_raw" in sample:
            wTo = sample["target_raw"][0]
        else:
            wTo = None
        
        # gt_dict = {
        #     "wTo": wTo,
        #     "left_hand_params": sample["left_hand_params"][0],
        #     "right_hand_params": sample["right_hand_params"][0],
        #     "contact": sample["contact"][0] if "contact" in sample else None,
        #     "newMesh": sample["newMesh"],
        # }
        if opt.vis_x:
            verts, faces, joints = hand_wrapper.hand_para2verts_faces_joints(
                sample["left_hand_params"][0], side="left"
            )
            left_hand_meshes = Meshes(verts=verts, faces=faces).to(device)
            verts, faces, joints = hand_wrapper.hand_para2verts_faces_joints(
                sample["right_hand_params"][0], side="right"
            )
            right_hand_meshes = Meshes(verts=verts, faces=faces).to(device)
            gt_hand_meshes = [left_hand_meshes, right_hand_meshes]
            
            vis_one_from_cam_side(
                None,
                viz_off,
                model_cfg,
                step=0,
                output=sample,
                camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                name=f"{index}_gt",
                hand_meshes=gt_hand_meshes,
            )
        
        # vis input here:
        fname = osp.join(
            model_cfg.exp_dir, opt.test_folder, "log", f"{index}_input.mp4"
        )
        extract_hoi(sample["demo_id"][0], fname, data_cfg=opt.testdata)

        post_dict, debug_info = do_guidance_optimization(
            pred_dict=pred_dict,
            obs=obs,
            left_mano_model=left_mano_model,
            right_mano_model=right_mano_model,
            guidance_mode=opt.guide.hint,
            phase="post",
            verbose=True,
        )
        info_per_time = get_info_str(debug_info, B, T)
        save_dict = deepcopy(post_dict)  # for now
        if opt.vis_x:
            post_dict["newMesh"] = sample["newMesh"]
            verts, faces, joints = hand_wrapper.hand_para2verts_faces_joints(
                post_dict["left_hand_params"][0], side="left"
            )
            left_hand_meshes = Meshes(verts=verts, faces=faces).to(device)
            verts, faces, joints = hand_wrapper.hand_para2verts_faces_joints(
                post_dict["right_hand_params"][0], side="right"
            )
            right_hand_meshes = Meshes(verts=verts, faces=faces).to(device)
            hand_meshes = [left_hand_meshes, right_hand_meshes]

            vis_one_from_cam_side(
                None,
                viz_off,
                model_cfg,
                step=0,
                output=post_dict,
                camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                name=f"{index}_fp",
                debug_info=info_per_time,
                hand_meshes=hand_meshes,
            )
            save_prediction(
                save_dict,
                index,
                osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl"),
                wTc=sample["wTc"][0],
            )


def get_info_str(info, B, T):
    # B, T = sample["condition"].shape[:2]
    info_per_time = [[] for _ in range(T)]
    for t in range(T):
        for b in range(B):
            info_str = f"t={t:04d} x1000\n"
            for k, v in info.items():
                info_str += f"  {k}={v[b, t] * 1000:.4f} \n"
            info_per_time[t].append(info_str)

    return info_per_time

def test_guide_hand(diffusion_model: CondGaussianDiffusion, dl, opt, skip=False):
    model_cfg = diffusion_model.opt
    viz_kw = {
        "exp_name": opt.expname,
        "save_dir": osp.join(model_cfg.exp_dir, opt.test_folder),
        "mano_models_dir": opt.paths.mano_dir,
        "object_mesh_dir": opt.paths.object_mesh_dir,
    }
    viz_kw.update(_pt3d_viz_dataset_kwargs(opt))
    viz_off = Pt3dVisualizer(**viz_kw)

    for b, batch in enumerate(tqdm(dl)):
        if opt.test_num > 0 and b >= opt.test_num:
            break
        b = batch["ind"][0]
        
        B, T = batch["condition"].shape[:2]

        # post_file = osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl")
        # if skip and osp.exists(post_file):
        #     continue

        batch = model_utils.to_cuda(batch)

        for i in range(2):
            sample = {}
            for k, v in batch.items():
                sample[k] = v[i:i+1]
            index = f"{sample['demo_id'][0]}_{sample['object_id'][0]}_orig"
            guide_hand_one_sample(diffusion_model, opt, viz_off, sample, index)

        swap_batch = deepcopy(batch)
        # just swap out contact label for observation!!! for guidance 
        # if opt.guide.swap_hand:
        #     # also swap hand params
        #     swap_batch["left_hand_params"] = torch.flip(swap_batch["left_hand_params"], dims=[0])
        #     swap_batch["right_hand_params"] = torch.flip(swap_batch["right_hand_params"], dims=[0])
        swap_batch["contact"] = torch.flip(swap_batch["contact"], dims=[0])
        if opt.get('vlm', False):
            swap_batch["vlm_contact"] = torch.flip(swap_batch["vlm_contact"], dims=[0])
            swap_batch["vlm_vis"] = torch.flip(swap_batch["vlm_vis"], dims=[0])

        for i in range(2):
            swap_sample = {}
            for k, v in swap_batch.items():
                swap_sample[k] = v[i:i+1]
            index = f"{swap_sample['demo_id'][0]}_{swap_sample['object_id'][0]}_swap"
            guide_hand_one_sample(diffusion_model, opt, viz_off, swap_sample, index)

    
def guide_hand_one_sample(diffusion_model: CondGaussianDiffusion, opt, viz_off, sample, index, suffix=""):
    B, T = sample["condition"].shape[:2]
    padding_mask = None

    index = f"{index}{suffix}"

    model_cfg = diffusion_model.opt

    target_point_num = opt.guide.num_target_points
    if target_point_num is not None:
        # randomly sample target_point_num points from batch['newPoints']
        inds = torch.randperm(sample["newPoints"].shape[1])[:target_point_num]
        target_points = sample["newPoints"][:, inds, :]  # (B, target_point_num, 3)
        sample["newPoints"] = target_points
    else:
        target_points = sample["newPoints"]  # (B, 5000, 3)
    if opt.inner_guidance:
        guided_object_pred_raw, info = diffusion_model.sample_raw(
            torch.randn_like(sample["target"]),
            sample["condition"],
            padding_mask=padding_mask,
            guide=opt.inner_guidance,
            obs=sample,
            newPoints=target_points,
            hand_raw=sample["hand_raw"],
            rtn_x_list=True,
        )
        save_prediction(
            diffusion_model.decode_dict(guided_object_pred_raw),
            index,
            osp.join(model_cfg.exp_dir, opt.test_folder, "guided", f"{index}.pkl"),
            wTc=sample["wTc"][0],
        )

        if opt.vis_x:
            info_per_time = get_info_str(info["info_inner"][-1], B, T)
            pred_dict = diffusion_model.decode_dict(guided_object_pred_raw)
            pred_dict["newMesh"] = sample["newMesh"]
            vis_one_from_cam_side(
                diffusion_model,
                viz_off,
                model_cfg,
                step=0,
                output=pred_dict,
                camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                name=f"{index}_guided",
                debug_info=info_per_time,
            )

    left_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="left")
    right_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="right")

    if opt.post_guidance:
        # directly guide object_pred_raw
        obs = diffusion_model.get_obs(
            model_cfg,
            guide=True, batch=sample, shape=guided_object_pred_raw.shape
        )
        post_params = JaxGuidanceParams(**model_cfg.post)

        post_pred_dict, debug_info = do_guidance_optimization(
            pred_dict=diffusion_model.decode_dict(guided_object_pred_raw),
            obs=obs,
            left_mano_model=left_mano_model,
            right_mano_model=right_mano_model,
            guidance_mode=opt.guide.hint,
            phase="post",
            verbose=True,
            guidance_params=post_params,
        )
        info_per_time = get_info_str(debug_info, B, T)
        post_object_pred_raw = diffusion_model.encode_dict_to_params(post_pred_dict)
        pred_dict = diffusion_model.decode_dict(post_object_pred_raw)
        if opt.vis_x:
            pred_dict["newMesh"] = sample["newMesh"]
            vis_one_from_cam_side(
                diffusion_model,
                viz_off,
                model_cfg,
                step=0,
                output=pred_dict,
                camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                name=f"{index}_post",
                debug_info=info_per_time,
            )
        save_prediction(
            post_pred_dict,
            index,
            osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl"),
            wTc=sample["wTc"][0],
        )


@torch.no_grad()
def test_guided_generation(diffusion_model: CondGaussianDiffusion, dl, opt, skip=False):
    model_cfg = diffusion_model.opt
    viz_kw = {
        "exp_name": opt.expname,
        "save_dir": osp.join(model_cfg.exp_dir, opt.test_folder),
        "mano_models_dir": opt.paths.mano_dir,
        "object_mesh_dir": opt.paths.object_mesh_dir,
    }
    viz_kw.update(_pt3d_viz_dataset_kwargs(opt))
    viz_off = Pt3dVisualizer(**viz_kw)

    # add guidance
    for b, batch in enumerate(tqdm(dl)):
        if opt.test_num > 0 and b >= opt.test_num:
            break
        b = batch["ind"][0]
        # list of example 001890_000030, 002858_000011, 001874_000007
        # if batch["demo_id"][0] not in ["001890", "002858", "001874"] or batch["object_id"][0] not in ["000030", "000011", "000007"]:
        #     continue
        # if batch["demo_id"][0] != "001890" or batch["object_id"][0] != "000030":
        #     continue
        # if b.item() != 484:
        #     continue
        index = f"{batch['demo_id'][0]}_{batch['object_id'][0]}"
        B, T = batch["condition"].shape[:2]

        post_file = osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl")
        if skip and osp.exists(post_file):
            continue

        sample = batch = model_utils.to_cuda(batch)

        seq_len = torch.tensor([sample["condition"].shape[1]]).to(device)
        if model_cfg.get("legacy_mask", True):
            actual_seq_len = seq_len + 2
            tmp_mask = torch.arange(model_cfg.model.window + 2, device=device).expand(
                1, model_cfg.model.window + 2
            ) < actual_seq_len[:, None].repeat(1, model_cfg.model.window + 2)
            padding_mask = tmp_mask[:, None, :]
        else:
            padding_mask = None
        padding_mask = None

        # visualize real RGB
        fname = osp.join(
            model_cfg.exp_dir, opt.test_folder, "log", f"{index}_input.mp4"
        )
        extract_hoi(sample["demo_id"][0], fname, data_cfg=opt.testdata)

        # visualize gt
        gt = diffusion_model.decode_dict(
            diffusion_model.denormalize_data(sample["target"])
        )
        gt["newMesh"] = sample["newMesh"]
        gt["contact"] = sample["contact"]
        vis_one_from_cam_side(
            diffusion_model,
            viz_off,
            model_cfg,
            step=0,
            output=gt,
            camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
            name=f"{index}_gt",
        )

        for i in range(opt.sample_num):
            guided_object_pred_raw, info = diffusion_model.sample_raw(
                torch.randn_like(sample["target"]),
                sample["condition"],
                padding_mask=padding_mask,
                guide=False,
                obs=sample,
                newPoints=sample["newPoints"],
                hand_raw=sample["hand_raw"],
                rtn_x_list=True,
            )

            pred_dict = diffusion_model.decode_dict(guided_object_pred_raw)
            pred_dict["newMesh"] = sample["newMesh"]
            if opt.vis_x:
                vis_one_from_cam_side(
                    diffusion_model,
                    viz_off,
                    model_cfg,
                    step=0,
                    output=pred_dict,
                    camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                    name=f"{index}_{i}_sample",
                )
            save_prediction(
                pred_dict,
                index,
                osp.join(model_cfg.exp_dir, opt.test_folder, f"sample_{i}", f"{index}.pkl"),
                wTc=sample["wTc"][0],
            )

        if opt.inner_guidance:
            guided_object_pred_raw, info = diffusion_model.sample_raw(
                torch.randn_like(sample["target"]),
                sample["condition"],
                padding_mask=padding_mask,
                guide=opt.inner_guidance,
                obs=sample,
                newPoints=sample["newPoints"],
                hand_raw=sample["hand_raw"],
                rtn_x_list=True,
            )
            save_prediction(
                diffusion_model.decode_dict(guided_object_pred_raw),
                index,
                osp.join(model_cfg.exp_dir, opt.test_folder, "guided", f"{index}.pkl"),
                wTc=sample["wTc"][0],
            )

            if opt.vis_x:
                info_per_time = get_info_str(info["info_inner"][-1], B, T)
                pred_dict = diffusion_model.decode_dict(guided_object_pred_raw)
                pred_dict["newMesh"] = sample["newMesh"]
                vis_one_from_cam_side(
                    diffusion_model,
                    viz_off,
                    model_cfg,
                    step=0,
                    output=pred_dict,
                    camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                    name=f"{index}_guided",
                    debug_info=info_per_time,
                )
            # save for debug
            # tmp_file = "outputs/tmp.pkl"
            # with open(tmp_file, "wb") as f:
            #     pickle.dump(
            #         {
            #             "sample": sample,
            #             "pred_raw": guided_object_pred_raw,
            #         },
            #         f,
            #     )
            # # assert False

            if opt.vis_x0_list:
                vis_gen_process(
                    info["x_0_packed_pred"],
                    diffusion_model,
                    viz_off,
                    model_cfg,
                    step=0,
                    batch=sample,
                    pref=f"{index}_x0",
                )

        left_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="left")
        right_mano_model = fncmano_jax.MANOModel.load(Path("assets/mano"), side="right")

        if opt.post_guidance:
            # directly guide object_pred_raw
            obs = diffusion_model.get_obs(
                model_cfg,
                guide=True, batch=sample, shape=guided_object_pred_raw.shape
            )
            post_params = JaxGuidanceParams(**model_cfg.post)

            post_pred_dict, debug_info = do_guidance_optimization(
                pred_dict=diffusion_model.decode_dict(guided_object_pred_raw),
                obs=obs,
                left_mano_model=left_mano_model,
                right_mano_model=right_mano_model,
                guidance_mode=opt.guide.hint,
                phase="post",
                verbose=True,
                guidance_params=post_params,
            )
            info_per_time = get_info_str(debug_info, B, T)
            post_object_pred_raw = diffusion_model.encode_dict_to_params(post_pred_dict)
            pred_dict = diffusion_model.decode_dict(post_object_pred_raw)
            if opt.vis_x:
                pred_dict["newMesh"] = sample["newMesh"]
                vis_one_from_cam_side(
                    diffusion_model,
                    viz_off,
                    model_cfg,
                    step=0,
                    output=pred_dict,
                    camera={"intr": sample["intr"][0], "wTc": sample["wTc"][0]},
                    name=f"{index}_post",
                    debug_info=info_per_time,
                )
            save_prediction(
                post_pred_dict,
                index,
                osp.join(model_cfg.exp_dir, opt.test_folder, "post", f"{index}.pkl"),
                wTc=sample["wTc"][0],
            )


def save_prediction(pred_dict, index, fname, wTc):
    os.makedirs(osp.dirname(fname), exist_ok=True)
    to_save = {}
    for key in [
        "wTo",
        "left_hand_params",
        "right_hand_params",
        "contact",
        "left_joints",
        "right_joints",
    ]:
        value = pred_dict.get(key, None)
        if value is not None:
            to_save[key] = value.detach().cpu().numpy()
    to_save["index"] = index
    to_save["wTc"] = wTc.detach().cpu().numpy()  # GT

    with open(fname, "wb") as f:
        pickle.dump(to_save, f)
    print(f"Saved to {fname}")


def aggregate_prediction(opt):
    if opt.dir is None:
        save_dir = osp.join(opt.exp_dir, opt.test_folder, "post")
    else:
        save_dir = opt.dir

    with open(opt.testdata.split_file, "r") as f:
        split_dict = json.load(f)
    seq_obj_list = split_dict[opt.testdata.testsplit]

    if opt.testdata.name == "h2o":
        pred_list = []
        for seq_obj in seq_obj_list:
            pred_list += glob(osp.join(save_dir, f"{seq_obj}*.pkl"))
    else:
        pred_list = [
            osp.join(save_dir, f"{seq_obj}.pkl")
            for seq_obj in seq_obj_list
            if osp.exists(osp.join(save_dir, f"{seq_obj}.pkl"))
        ]
    # for hand, ignore object id
    seq_dict = {}
    # for object evaluation, save with object id
    seq_obj_dict = {}

    for pred_file in pred_list:
        with open(pred_file, "rb") as f:
            pred_dict = pickle.load(f)
        index = pred_dict["index"]
        seq = "_".join(index.split("_")[:-1])
        obj_id = index.split("_")[-1]

        for k, v in pred_dict.items():
            if isinstance(v, np.ndarray) and v.shape[0] == 1:
                pred_dict[k] = v[0]
        seq_dict[seq] = pred_dict
        # Aggregate for object evaluation (with object id)

        if seq not in seq_obj_dict:
            seq_obj_dict[seq] = {}
        # Save wTo with object ID as key
        wTo = (
            geom_utils.se3_to_matrix_v2(torch.FloatTensor(pred_dict["wTo"]))
            .cpu()
            .numpy()
        )
        seq_obj_dict[seq][f"obj_{obj_id}_wTo"] = wTo  # (T, 4,)
        seq_obj_dict[seq]["wTc"] = pred_dict["wTc"]

    # Save hand evaluation format
    save_file = save_dir.rstrip("/") + ".pkl"
    print(f"Saving hand predictions to {save_file}")
    with open(save_file, "wb") as f:
        pickle.dump(seq_dict, f)

    # Save object evaluation format
    save_file_obj = save_dir.rstrip("/") + "_objects.pkl"
    print(f"Saving object predictions to {save_file_obj}")
    with open(save_file_obj, "wb") as f:
        pickle.dump(seq_obj_dict, f)

    return save_file, save_file_obj


def set_test_cfg(opt, model_cfg):
    # resolve model_cfg first
    OmegaConf.resolve(model_cfg)
    model_cfg.guide = opt.guide
    model_cfg.sample = opt.sample
    model_cfg.post_guidance = opt.post_guidance

    model_cfg.datasets.window = opt.datasets.window
    model_cfg.datasets.use_cache = opt.datasets.use_cache
    model_cfg.datasets.save_cache = opt.datasets.save_cache
    model_cfg.dyn_only = opt.dyn_only
    model_cfg.oracle_cond = opt.oracle_cond

    model_cfg.inner = opt.inner
    model_cfg.post = opt.post

    model_cfg.datasets.slam = opt.datasets.slam


@hydra.main(config_path="../../config", config_name="test", version_base=None)
@slurm_utils.slurm_engine()
def main(opt):
    if "SLURM_JOB_NAME" in os.environ:
        print(f"Running on SLURM node: {os.environ['SLURM_JOB_NAME']}")
    else:
        print("Not running on SLURM")


    if opt.test_mode == "guided":
        diffusion_model = build_model_from_ckpt(opt)
        set_test_cfg(opt, diffusion_model.opt)

        torch.manual_seed(123)

        dl, ds = build_dataloader(
            opt.testdata,
            diffusion_model.opt,
            is_train=False,
            shuffle=True,
            batch_size=1,
            num_workers=1,
            load_obs=True,
        )
        test_guided_generation(diffusion_model, dl, opt, skip=opt.skip)
    
    if opt.test_mode == "guide_hand":
        diffusion_model = build_model_from_ckpt(opt)
        set_test_cfg(opt, diffusion_model.opt)

        torch.manual_seed(123)

        dl, ds = build_dataloader(
            opt.testdata,
            diffusion_model.opt,
            is_train=False,
            shuffle=True,
            batch_size=2,
            num_workers=1,
            load_obs=True,
        )
        test_guide_hand(diffusion_model, dl, opt, skip=opt.skip)
    elif opt.test_mode == "patch":
        diffusion_model = build_model_from_ckpt(opt)
        set_test_cfg(opt, diffusion_model.opt)

        torch.manual_seed(123)

        dl, ds = build_dataloader(
            opt.testdata,
            diffusion_model.opt,
            is_train=False,
            shuffle=True,
            batch_size=1,
            num_workers=1,
        )
        patch_wTc(diffusion_model, dl, opt)
    elif opt.test_mode == "fp":
        model_cfg = OmegaConf.load(opt.dir)
        set_test_cfg(opt, model_cfg)
        dl, ds = build_dataloader(
            opt.testdata,
            model_cfg,
            is_train=False,
            shuffle=True,
            batch_size=1,
            num_workers=1,
            load_obs=True,
        )
        test_fp(dl, opt, model_cfg)

    hand_file, obj_file = aggregate_prediction(opt)
    
    # Prepare dataset-specific kwargs for evaluation
    dataset_name = getattr(opt.testdata, "name", "hotclip")
    ds_param = "h2o" if dataset_name == "h2o" else "hotclip"
    
    eval_kwargs = {
        "gt_file": opt.testdata.data_path,
        "split": opt.testdata.testsplit,
        "skip_not_there": True,
        "ds": ds_param,
    }
    
    eval_hotclip_pose6d(pred_file=obj_file, **eval_kwargs, align_rt=True)
    eval_hotclip_hoi(obj_pred_file=obj_file, hand_pred_file=hand_file, **eval_kwargs)
    eval_hotclip_joints(pred_file=hand_file, **eval_kwargs)

    return


if __name__ == "__main__":
    main()
