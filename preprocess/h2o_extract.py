"""
H2O dataset preprocessing utilities.
Loads npz files and merges them into pkl files.
"""
import argparse
import os
import os.path as osp
import pickle
from glob import glob

import numpy as np
from tqdm import tqdm


def merge_h2o_hawor_npz(npz_dir, output_pkl_path):
    """
    Load all npz files from npz_dir and save them into a single pkl file.
    Similar to merge_preprocess() but for H2O hawor data.
    
    Args:
        npz_dir: Directory containing *.npz files (e.g., /move/u/yufeiy2/data/H2O/hawor_camGT_gt)
        output_pkl_path: Path to save the output pkl file
    """
    meta_list = glob(osp.join(npz_dir, "*.npz"))
    data = {}
    
    print(f"Found {len(meta_list)} npz files in {npz_dir}")
    
    for meta_file in tqdm(meta_list, desc="Loading npz files"):
        # Extract sequence name from filename (e.g., "subject3_k2_1_0.npz" -> "subject3_k2_1_0")
        seq = os.path.basename(meta_file).replace(".npz", "")
        
        # Use context manager to ensure file is properly closed
        with np.load(meta_file) as npz_file:
            meta = dict(npz_file)
        
        # Add "ready" key to match HOT3D-CLIP convention
        meta["ready"] = True
        
        data[seq] = meta
    
    # Create output directory if it doesn't exist
    os.makedirs(osp.dirname(output_pkl_path), exist_ok=True)
    
    # Save to pkl file
    with open(output_pkl_path, "wb") as f:
        pickle.dump(data, f)
    
    print(f"Saved {len(data)} sequences to {output_pkl_path}")
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge H2O hawor npz files into pkl")
    parser.add_argument(
        "--npz_dir",
        type=str,
        default="/move/u/yufeiy2/data/H2O/hawor_camGT_gt",
        help="Directory containing *.npz files",
    )
    parser.add_argument(
        "--output_pkl",
        type=str,
        default="/move/u/yufeiy2/data/H2O/preprocess/dataset_contact_patched_hawor_camGT_gt.pkl",
        help="Path to save the output pkl file",
    )
    args = parser.parse_args()
    
    merge_h2o_hawor_npz(args.npz_dir, args.output_pkl)
