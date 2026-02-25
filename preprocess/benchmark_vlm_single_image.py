#!/usr/bin/env python3
"""
Benchmark average running time for querying the VLM on a single image.
Usage:
  python -m preprocess.benchmark_vlm_single_image --overlay path/to/overlay.jpg [--num-runs 5]
  python -m preprocess.benchmark_vlm_single_image --overlay outputs/debug_vlm/002043/overlay/0085.jpg --num-runs 3
"""
import argparse
import os
import os.path as osp
import time

import numpy as np

from preprocess.eval_vlm import (
    DEFAULT_VLM_MODEL,
    SUPPORTED_VLM_MODELS,
    call_vlm_for_contact,
    save_dir,
)


def get_object_names_from_overlay_path(overlay_path):
    """Infer seq dir from overlay path (e.g. .../outputs/debug_vlm/002043/overlay/0085.jpg) and load object names."""
    overlay_path = osp.abspath(overlay_path)
    overlay_dir = osp.dirname(overlay_path)
    seq_dir = osp.dirname(overlay_dir)
    annotation_file = osp.join(seq_dir, "annotation.npz")
    if not osp.exists(annotation_file):
        return None
    data = np.load(annotation_file, allow_pickle=True)
    names = data["name"]
    object_names = [str(n) for n in names if n not in ("left_hand", "right_hand")]
    return object_names if object_names else None


def main():
    parser = argparse.ArgumentParser(description="Benchmark VLM query time for one image.")
    parser.add_argument(
        "--overlay",
        type=str,
        default=None,
        help="Path to overlay image (e.g. outputs/debug_vlm/002043/overlay/0085.jpg). "
        "If not set, uses first available under save_dir.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of VLM queries to run for averaging (default: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_VLM_MODEL,
        choices=sorted(SUPPORTED_VLM_MODELS),
        help="VLM model to use.",
    )
    parser.add_argument(
        "--object-names",
        type=str,
        nargs="+",
        default=None,
        help="Object names for the prompt (if not inferred from annotation.npz). Default: ['object1'].",
    )
    args = parser.parse_args()

    overlay_path = args.overlay
    if overlay_path is None:
        # Try to find one overlay under save_dir
        for seq in ("002043", "001874", "003034", "001917"):
            cand = osp.join(save_dir, seq, "overlay", "0000.jpg")
            if osp.isfile(cand):
                overlay_path = cand
                break
        if overlay_path is None:
            # List any overlay
            for root, _dirs, files in os.walk(save_dir):
                for f in files:
                    if f.endswith(".jpg"):
                        overlay_path = osp.join(root, f)
                        break
                if overlay_path is not None:
                    break
    if not overlay_path or not osp.isfile(overlay_path):
        print("No overlay image found. Use --overlay path/to/overlay.jpg")
        return 1

    overlay_path = osp.abspath(overlay_path)
    object_names = args.object_names
    if object_names is None:
        object_names = get_object_names_from_overlay_path(overlay_path)
    if not object_names:
        object_names = ["object1"]

    # Original image path (same dir structure as query_image_list)
    overlay_dir = osp.dirname(overlay_path)
    seq_dir = osp.dirname(overlay_dir)
    frame_idx_str = osp.splitext(osp.basename(overlay_path))[0]
    try:
        frame_idx = int(frame_idx_str)
    except ValueError:
        frame_idx = 0
    original_path = osp.join(seq_dir, "images", f"{frame_idx:04d}.jpg")
    if not osp.isfile(original_path):
        original_path = overlay_path

    print(f"Overlay: {overlay_path}")
    print(f"Original: {original_path}")
    print(f"Object names: {object_names}")
    print(f"Model: {args.model}")
    print(f"Num runs: {args.num_runs}")
    print("Running VLM queries (no few-shot)...")

    times_sec = []
    for i in range(args.num_runs):
        t0 = time.perf_counter()
        call_vlm_for_contact(
            image_path=original_path,
            overlay_image_path=overlay_path,
            object_names=object_names,
            model=args.model,
            temperature=0.1,
            few_shot_examples=None,
        )
        t1 = time.perf_counter()
        elapsed = t1 - t0
        times_sec.append(elapsed)
        print(f"  Run {i + 1}/{args.num_runs}: {elapsed:.2f}s")

    times_sec = np.array(times_sec)
    print("\n--- VLM single-image query time (seconds) ---")
    print(f"  Average: {float(np.mean(times_sec)):.2f}s")
    print(f"  Min:     {float(np.min(times_sec)):.2f}s")
    print(f"  Max:     {float(np.max(times_sec)):.2f}s")
    print(f"  Std:     {float(np.std(times_sec)):.2f}s")
    return 0


if __name__ == "__main__":
    exit(main())
