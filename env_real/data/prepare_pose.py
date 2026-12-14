# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Modified for DOLBi (bimanual manipulation).

import os
import sys
sys.path.insert(0, os.getcwd())

from foundation_pose.wrapper import FoundationPoseWrapper
from pathlib import Path
import glob
import numpy as np
import imageio
import cv2
from PIL import Image
import trimesh
from foundation_pose.Utils import draw_posed_3d_box, draw_xyz_axis
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter
from tqdm import tqdm
from collections import deque
import open3d as o3d
from env_real.utils.realworld_objects import real_task_object_dict
import pickle

from env_real.utils.realworld_descriptions import real_task_description_dict

import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

SAM3_SCORE_THRESHOLD = 0.3


def segment_with_sam3(sam3_processor, rgb, prompt_list, score_threshold=SAM3_SCORE_THRESHOLD):
    """SAM3 text-prompt segmentation.
    Tries each prompt in prompt_list and selects the instance with the highest score.
    Returns (mask uint8 HxW, box xyxy np.ndarray, score), or None if detection fails."""
    # FoundationPose (Utils.py) switches the default tensor type to CUDA, so restore it here
    # (SAM3 creates CPU tensors internally and then calls pin_memory()).
    torch.set_default_tensor_type(torch.FloatTensor)
    # SAM3 is designed to run under bfloat16 AMP (same as the official example).
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = sam3_processor.set_image(Image.fromarray(rgb))
        outputs = [sam3_processor.set_text_prompt(state=state, prompt=p) for p in prompt_list]
    best = None
    for output in outputs:
        masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
        if scores is None or len(scores) == 0:
            continue
        scores_np = np.asarray(scores.detach().float().cpu() if torch.is_tensor(scores) else scores).reshape(-1)
        idx = int(np.argmax(scores_np))
        score = float(scores_np[idx])
        if score < score_threshold or (best is not None and score <= best[2]):
            continue
        mask_np = masks[idx]
        if torch.is_tensor(mask_np):
            mask_np = mask_np.detach().float().cpu().numpy()
        mask_np = (np.squeeze(mask_np) > 0.5).astype(np.uint8)
        box_np = np.asarray(boxes[idx].detach().float().cpu() if torch.is_tensor(boxes[idx]) else boxes[idx]).reshape(-1)
        best = (mask_np, box_np, score)
    return best

ROTATION_JUMP_THRESHOLD = np.radians(10)  # 10 deg, same as inference
TRANSLATION_JUMP_THRESHOLD = 0.10
MAX_CONSECUTIVE_FAILURES = 3
MAX_REREGISTER_ATTEMPTS = 3
TRACK_ITER = int(os.environ.get("FP_TRACK_ITER", "2"))  # number of track_one refinement iterations
FP_FEED_BGR = os.environ.get("FP_FEED_BGR", "0") == "1"  # feed BGR instead of RGB to FoundationPose (for A/B experiments)
NO_GATE = os.environ.get("FP_NO_GATE", "0") == "1"  # if 1, vanilla FoundationPose: accept the track output as-is, without gating or re-registration (for comparison)
REREGISTER_RETRY_PERIOD = 30          # after the attempts are exhausted, still retry re-registration every N frames
REREGISTER_MASK_DIST_THRESHOLD = 0.12  # max allowed distance between the registered pose and the mask 3D centroid (m)
RELAX_PER_FAILURE = 0.5               # relaxation of the tracking gate thresholds per consecutive failure
RELAX_MAX = 5.0

# Savitzky-Golay smoothing settings (same as inference)
POSE_BUFFER_SIZE = 15
SAVGOL_WINDOW = 7
SAVGOL_POLYORDER = 3

# Offline non-causal (centered) trajectory smoothing: all frames are available, so future frames
# are used as well to remove jitter without lag. Mitigates bbox jitter caused by r3d LiDAR depth noise.
OFFLINE_SMOOTH = os.environ.get("FP_OFFLINE_SMOOTH", "1") == "1"
OFFLINE_SMOOTH_WINDOW = int(os.environ.get("FP_SMOOTH_WINDOW", "15"))  # odd; larger = stronger smoothing
OFFLINE_SMOOTH_POLYORDER = 3


def interpolate_stuck_poses(poses_7d, pos_threshold=1e-4):
    """
    Detect segments where the pose is stuck in place due to tracking failure and fill them
    by linear interpolation. A frame counts as stuck when its position is almost identical
    (< pos_threshold) to the previous frame.
    """
    n = len(poses_7d)
    if n < 3:
        return poses_7d

    # Detect stuck frames: position difference from the previous frame is almost zero
    is_stuck = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if np.linalg.norm(poses_7d[i, :3] - poses_7d[i-1, :3]) < pos_threshold:
            is_stuck[i] = True

    stuck_count = is_stuck.sum()
    if stuck_count == 0:
        return poses_7d

    print(f"  [Interp] {stuck_count}/{n} frames detected as stuck -> applying interpolation")

    # Find the start/end of each stuck segment and interpolate
    result = poses_7d.copy()
    i = 1
    while i < n:
        if is_stuck[i]:
            # start of a stuck segment
            start = i - 1  # last valid frame
            while i < n and is_stuck[i]:
                i += 1
            end = min(i, n - 1)  # next valid frame

            if end >= n - 1 and is_stuck[end]:
                # Stuck until the very end: keep the last valid pose (cannot interpolate)
                continue

            # Interpolate between start and end
            num_interp = end - start
            for j in range(1, num_interp):
                t = j / num_interp
                # Position: linear interpolation
                result[start + j, :3] = (1 - t) * poses_7d[start, :3] + t * poses_7d[end, :3]
                # Rotation: SLERP
                r0 = Rotation.from_quat(poses_7d[start, 3:])
                r1 = Rotation.from_quat(poses_7d[end, 3:])
                from scipy.spatial.transform import Slerp
                slerp = Slerp([0, 1], Rotation.concatenate([r0, r1]))
                result[start + j, 3:] = slerp(t).as_quat()
        else:
            i += 1

    return result


def smooth_pose_buffer(buffer_7d, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLYORDER):
    """
    Apply the same causal Savitzky-Golay smoothing used at inference time
    during preprocessing as well.
    """
    arr = np.array(buffer_7d)
    n = len(arr)
    if n < window_length:
        return arr[-1].copy()

    smoothed = np.zeros(7)
    # Position smoothing
    for i in range(3):
        smoothed[i] = savgol_filter(arr[:, i], window_length, polyorder)[-1]

    # Quaternion: sign continuity + savgol + renormalize
    quats = arr[:, 3:].copy()
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i-1]) < 0:
            quats[i] *= -1
    for i in range(4):
        smoothed[3+i] = savgol_filter(quats[:, i], window_length, polyorder)[-1]
    smoothed[3:] /= np.linalg.norm(smoothed[3:])
    return smoothed


def smooth_trajectory_offline(poses_7d, window=OFFLINE_SMOOTH_WINDOW, polyorder=OFFLINE_SMOOTH_POLYORDER):
    """Remove jitter by applying a non-causal (centered) Savitzky-Golay filter to the whole trajectory.

    smooth_pose_buffer is a causal filter that only takes the last value of a buffer of past
    poses, so it removes jitter weakly and introduces lag. Offline preprocessing knows the future
    frames too, so a centered filter can be applied over the full sequence, giving much stronger
    smoothing without lag. (Only mm/degree-level jitter, far smaller than the actual hand motion,
    is removed; large motions are preserved.)"""
    arr = np.asarray(poses_7d, dtype=float).copy()
    n = len(arr)
    if n < 5:
        return arr
    w = min(window, n)
    if w % 2 == 0:
        w -= 1
    if w <= polyorder:
        return arr
    out = arr.copy()
    # Position
    for i in range(3):
        out[:, i] = savgol_filter(arr[:, i], w, polyorder)
    # Quaternion: enforce sign continuity, apply savgol per component, then renormalize
    q = arr[:, 3:].copy()
    for i in range(1, n):
        if np.dot(q[i], q[i-1]) < 0:
            q[i] *= -1
    for i in range(4):
        q[:, i] = savgol_filter(q[:, i], w, polyorder)
    q /= np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    out[:, 3:] = q
    return out


def reregister_fp(pose_estimator, sam3_processor, rgb, depth, K, H, W, prompt_list):
    result = segment_with_sam3(sam3_processor, rgb, prompt_list, score_threshold=0.25)
    if result is None:
        print(f"  [Reregister] SAM3 could not find the object")
        return None
    mask, _, _ = result
    mask_bool = (mask > 0).astype(bool).astype(np.uint8)

    if mask_bool.sum() < 100:
        print(f"  [Reregister] mask too small ({mask_bool.sum()} px)")
        return None

    fp_mat = pose_estimator.register(K=K, rgb=rgb, depth=depth, ob_mask=mask_bool, iteration=5)

    # Validation: compare against the current-frame observation (3D centroid of the masked depth)
    # instead of the stale last_valid_pose. Since the reference is a fresh observation, recovery
    # is not blocked even if the object has been lost for a long time.
    vs, us = np.where(mask_bool > 0)
    ds = depth[vs, us]
    valid = (ds > 0.1) & (ds < 2.0)
    if valid.sum() < 50:
        print(f"  [Reregister] not enough valid depth in the mask region")
        return None
    us, vs, ds = us[valid], vs[valid], ds[valid]
    xs = (us - K[0, 2]) / K[0, 0] * ds
    ys = (vs - K[1, 2]) / K[1, 1] * ds
    mask_centroid = np.array([np.median(xs), np.median(ys), np.median(ds)])
    dist = np.linalg.norm(fp_mat[:3, 3] - mask_centroid)
    if dist > REREGISTER_MASK_DIST_THRESHOLD:
        print(f"  [Reregister] registered pose does not match the mask centroid ({dist:.3f}m)")
        return None
    return fp_mat


def is_pose_valid(fp_mat, last_valid_pose, relax=1.0):
    """relax: loosens the thresholds as consecutive failures accumulate (1.0 = no relaxation).
    The comparison is against a stale last_valid_pose, and the longer the failure lasts the
    farther the object may have moved, so the thresholds must grow for tracking to re-latch."""
    if not np.isfinite(fp_mat).all():
        return False
    if last_valid_pose is not None:
        trans_diff = np.linalg.norm(fp_mat[:3, 3] - last_valid_pose[:3, 3])
        if trans_diff > TRANSLATION_JUMP_THRESHOLD * relax:
            return False

        # Z-axis rotation jump check (same as inference)
        rot_curr = Rotation.from_matrix(fp_mat[:3, :3])
        rot_last = Rotation.from_matrix(last_valid_pose[:3, :3])
        delta_euler = (rot_last.inv() * rot_curr).as_euler('xyz', degrees=True)
        z_angle_diff_deg = abs(delta_euler[2])
        if z_angle_diff_deg > 10.0 * relax:
            return False

        # Overall rotation difference check
        angle_diff = np.linalg.norm((rot_curr * rot_last.inv()).as_rotvec())
        if angle_diff > ROTATION_JUMP_THRESHOLD * relax:
            return False

    return True


def reset_tracker_pose(pose_estimator, output_pose):
    """Reset the FoundationPose tracker's internal state (pose_last) to the given output pose.

    track_one always starts from self.pose_last and writes its result back to self.pose_last.
    If the gate rejects a pose and only the output is reverted to last_valid_pose while pose_last
    is left untouched, the tracker keeps going from the rejected (drifted) pose while the output
    stays frozen at the old pose; their difference then exceeds the thresholds every frame and the
    pose is rejected forever. Reverting pose_last as well makes the tracker restart from the last
    valid pose on the next frame.

    track_one returns pose_last @ get_tf_to_centered_mesh(), so pose_last is recovered as
    output_pose @ inv(tf)."""
    tf = pose_estimator.get_tf_to_centered_mesh()
    tf_np = tf.data.cpu().numpy() if torch.is_tensor(tf) else np.asarray(tf)
    pose_estimator.pose_last = torch.as_tensor(
        output_pose @ np.linalg.inv(tf_np), device="cuda", dtype=torch.float
    )


def get_vis_pose(pose, color, K, mesh):
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

    center_pose = pose @ np.linalg.inv(to_origin)

    vis = draw_posed_3d_box(K, img=color, ob_in_cam=center_pose, bbox=bbox)
    vis = draw_xyz_axis(vis, ob_in_cam=pose, scale=0.1, K=K, thickness=3, transparency=0, is_input_rgb=True)

    return vis

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('task_name', type=str)
    args = parser.parse_args()
    task_name = args.task_name
    print(f"Task Name: {task_name}")
    real_data_root = os.environ.get("DOLBI_REAL_DATA_ROOT", "/data/real")
    dataset_path = f"{real_data_root}/{task_name}/r3d/"
    r3d_path_list = glob.glob(os.path.join(dataset_path, '*.r3d'))
    r3d_path_list.sort()

    # Save the description pickle
    if task_name in real_task_description_dict:
        desc_content = real_task_description_dict[task_name]
        desc_list = list(desc_content) if isinstance(desc_content, set) else [desc_content] if isinstance(desc_content, str) else desc_content
        descriptions_pkl_data = {0: desc_list}
        pkl_save_path = os.path.join(dataset_path, "all_variation_descriptions.pkl")
        os.makedirs(dataset_path, exist_ok=True)
        with open(pkl_save_path, "wb") as f:
            pickle.dump(descriptions_pkl_data, f)
        print(f"[Info] Saved description pickle to: {pkl_save_path}")

    # Load the vision model
    print("Loading SAM3...")
    sam3_model = build_sam3_image_model()  # checkpoint is downloaded automatically from HF facebook/sam3
    sam3_processor = Sam3Processor(sam3_model)

    # Storage for combined video generation
    all_cam_poses = {}  # {r3d_stem: {obj: [fp_mat per frame]}}
    all_meshes = {}     # {obj: mesh}

    mesh_subdir = os.environ.get("FP_MESH_SUBDIR", "mesh")  # mesh sub-directory; can be overridden to compare different meshes
    for obj in ['object1', 'object0']:
        obj_name = real_task_object_dict[task_name][f"grasp_{obj}_name"]
        current_mesh_dir = f"{real_data_root}/{task_name}/{mesh_subdir}/{obj_name}"

        pose_estimation_wrapper = FoundationPoseWrapper(mesh_dir=current_mesh_dir)
        pose_estimation_wrapper.update_grasp_obj_name(obj_name)
        pose_estimation_wrapper.load_mesh()
        print(f"Mesh loaded. Visual kind: {pose_estimation_wrapper.mesh.visual.kind}")
        all_meshes[obj] = pose_estimation_wrapper.mesh

        for r3d_file in r3d_path_list:
            print(f"Processing: {r3d_file}")

            # Create a fresh estimator for every episode
            pose_estimator = pose_estimation_wrapper.create_estimator(debug_level=0)

            extract_path = os.path.join(dataset_path, Path(r3d_file).stem)
            rgb_path_list = glob.glob(os.path.join(extract_path, 'rgb', '*.jpg'))
            object_poses = []
            cam_poses_this_ep = []
            extrinsics_this_ep = []  # used to map the smoothed world poses back to the camera frame for visualization

            K_path = os.path.join(extract_path, 'K.txt')
            K = np.loadtxt(K_path).reshape(3,3)

            H, W = cv2.imread(os.path.join(extract_path, 'rgb', f'0.jpg')).shape[:2]

            last_valid_pose = None
            consecutive_failures = 0
            reregister_count = 0
            pose_buffer = deque(maxlen=POSE_BUFFER_SIZE)
            object_poses_raw = []  # raw poses before smoothing (for comparison)

            for frame_idx in tqdm(range(len(rgb_path_list))):
                rgb_path = os.path.join(extract_path, 'rgb', f'{frame_idx}.jpg')
                fname = Path(rgb_path).stem
                rgb = imageio.imread(rgb_path)[...,:3]
                if FP_FEED_BGR:  # feed BGR to FoundationPose as-is (for A/B experiments)
                    rgb = rgb[..., ::-1].copy()

                depth_path = os.path.join(extract_path, 'depth', f'{frame_idx}.png')
                depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH) / 1000.
                if depth.shape != rgb.shape[:2]:
                    depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

                if frame_idx == 0:
                    # Generate the mask with a SAM3 text prompt
                    prompt_list = real_task_object_dict[task_name][f"grasp_{obj}_prompt"]
                    sam3_result = segment_with_sam3(sam3_processor, rgb, prompt_list)

                    if sam3_result is not None:
                        mask, box, _ = sam3_result
                        x1, y1, x2, y2 = box
                        kernel = np.ones((3,3), np.uint8)
                        mask = cv2.erode(mask, kernel, iterations=1)
                        mask_bool = (mask > 0).astype(bool).astype(np.uint8)
                    else:
                        print(f"[Warning] SAM3 could not find the object!")
                        mask = np.zeros((H, W), dtype=np.uint8)

                    # Save the mask
                    mask_dir = os.path.join(extract_path, f'mask_{obj}')
                    os.makedirs(mask_dir, exist_ok=True)
                    save_mask = mask * 255
                    pallet = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
                    mask_image = Image.fromarray(save_mask).convert('P')
                    mask_image.putpalette(pallet)
                    mask_image.save(os.path.join(mask_dir, f'{fname}.png'))

                    # Save the crop
                    if sam3_result is not None and x2 > x1 and y2 > y1:
                        target_size = 224
                        x1_sq, y1_sq = int(x1), int(y1)
                        x2_sq, y2_sq = int(x2), int(y2)
                        h_crop = y2_sq - y1_sq
                        w_crop = x2_sq - x1_sq
                        if h_crop > w_crop:
                            center_x = (x1_sq + x2_sq) // 2
                            half = h_crop // 2
                            x1_sq = max(0, center_x - half)
                            x2_sq = min(W, center_x + half)
                        else:
                            center_y = (y1_sq + y2_sq) // 2
                            half = w_crop // 2
                            y1_sq = max(0, center_y - half)
                            y2_sq = min(H, center_y + half)

                        crop = rgb[y1_sq:y2_sq, x1_sq:x2_sq]
                        if crop.size > 0:
                            final_img = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
                            crop_dir = os.path.join(extract_path, f'crop_224_{obj}')
                            os.makedirs(crop_dir, exist_ok=True)
                            final_img_bgr = cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
                            cv2.imwrite(os.path.join(crop_dir, f'{fname}.png'), final_img_bgr)

                    mask_bool = (mask > 0).astype(bool).astype(np.uint8)
                    fp_mat = pose_estimator.register(K=K, rgb=rgb, depth=depth, ob_mask=mask_bool, iteration=5)
                    last_valid_pose = fp_mat
                    consecutive_failures = 0
                    reregister_count = 0
                else:
                    # Tracking, with re-registration recovery on failure.
                    # iteration=2 by default: 5 over-refines to each frame's observation and increases
                    # frame-to-frame jitter.
                    try:
                        fp_mat = pose_estimator.track_one(rgb=rgb, depth=depth, K=K, iteration=TRACK_ITER)
                    except Exception as e:
                        print(f"  [Frame {frame_idx}] track_one exception: {type(e).__name__}: {e}")
                        fp_mat = None

                    # Relax the gate as consecutive failures accumulate -> lets tracking re-latch
                    relax = min(1.0 + RELAX_PER_FAILURE * consecutive_failures, RELAX_MAX)
                    if NO_GATE:
                        # vanilla FoundationPose: accept any finite pose (gating/re-registration disabled)
                        pose_ok = fp_mat is not None and np.isfinite(fp_mat).all()
                    else:
                        pose_ok = fp_mat is not None and is_pose_valid(fp_mat, last_valid_pose, relax=relax)
                    if pose_ok:
                        consecutive_failures = 0
                        reregister_count = 0  # tracking recovered: also reset the re-registration attempts
                        last_valid_pose = fp_mat
                    else:
                        consecutive_failures += 1
                        fp_mat = last_valid_pose
                        # Revert not only the output but also the tracker's internal state (pose_last) to the last
                        # valid pose -> on the next frame the tracker restarts from the anchor, not the drifted pose
                        if last_valid_pose is not None:
                            reset_tracker_pose(pose_estimator, last_valid_pose)

                        # Even after the attempts are exhausted, retry every REREGISTER_RETRY_PERIOD frames
                        allow_retry = (reregister_count < MAX_REREGISTER_ATTEMPTS
                                       or consecutive_failures % REREGISTER_RETRY_PERIOD == 0)
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES and allow_retry:
                            prompt_list = real_task_object_dict[task_name][f"grasp_{obj}_prompt"]
                            print(f"  [Frame {frame_idx}] {consecutive_failures} consecutive failures, "
                                  f"trying re-registration (attempt {reregister_count+1})")
                            new_pose = reregister_fp(
                                pose_estimator, sam3_processor,
                                rgb, depth, K, H, W, prompt_list,
                            )
                            reregister_count += 1
                            # Already validated inside reregister_fp against the current-frame mask
                            # -> accept without comparing against the stale last_valid_pose
                            if new_pose is not None:
                                fp_mat = new_pose
                                last_valid_pose = new_pose
                                consecutive_failures = 0
                                reregister_count = 0
                                print(f"  [Frame {frame_idx}] re-registration succeeded!")
                            else:
                                print(f"  [Frame {frame_idx}] re-registration failed")

                if fp_mat is None:
                    fp_mat = np.eye(4)

                # Transform to the world frame
                extrinsic_path = os.path.join(extract_path, 'cam_in_ob', fname + '.txt')
                extrinsic = np.loadtxt(extrinsic_path).reshape(4, 4)
                pose_in_world = np.matmul(extrinsic, fp_mat)
                pose_in_world_quat = np.concatenate([
                    pose_in_world[:3, 3],
                    Rotation.from_matrix(pose_in_world[:3, :3]).as_quat(),
                ])
                extrinsics_this_ep.append(extrinsic.copy())

                # Save the raw (pre-smoothing) pose
                object_poses_raw.append(pose_in_world_quat.copy())

                # Savitzky-Golay smoothing (same as inference)
                pose_buffer.append(pose_in_world_quat.copy())
                if frame_idx == 0:
                    # the registration frame is used as-is, without smoothing
                    smoothed_quat = pose_in_world_quat
                else:
                    smoothed_quat = smooth_pose_buffer(list(pose_buffer))
                object_poses.append(smoothed_quat)

                cam_poses_this_ep.append(fp_mat)

            assert len(object_poses) == len(rgb_path_list), f"{len(object_poses)} {len(rgb_path_list)}"

            # Post-processing: interpolate tracking-failure (stuck) segments, then smooth offline
            object_poses = np.array(object_poses)
            object_poses = interpolate_stuck_poses(object_poses)
            if OFFLINE_SMOOTH:
                object_poses = smooth_trajectory_offline(object_poses)

            np.save(os.path.join(extract_path, f"grasp_{obj}_poses.npy"), object_poses)
            np.save(os.path.join(extract_path, f"grasp_{obj}_poses_raw.npy"), np.array(object_poses_raw))
            object_poses = np.load(os.path.join(extract_path, f"grasp_{obj}_poses.npy"))

            # For visualization: transform the final saved poses (smoothed, world frame) back to the camera
            # frame, so the video shows what is actually stored rather than the jittery raw fp_mat
            cam_poses_for_vis = []
            for fidx in range(len(object_poses)):
                wp = np.eye(4)
                wp[:3, 3] = object_poses[fidx, :3]
                wp[:3, :3] = Rotation.from_quat(object_poses[fidx, 3:]).as_matrix()
                cam_poses_for_vis.append(np.linalg.inv(extrinsics_this_ep[fidx]) @ wp)

            r3d_stem = Path(r3d_file).stem
            if r3d_stem not in all_cam_poses:
                all_cam_poses[r3d_stem] = {}
            all_cam_poses[r3d_stem][obj] = cam_poses_for_vis

    # Combined video: draw the 3D boxes of both objects in a single video
    print("\n[Combined Video] Combining both objects into one video...")
    for r3d_file in r3d_path_list:
        r3d_stem = Path(r3d_file).stem
        extract_path = os.path.join(dataset_path, r3d_stem)
        ep_data = all_cam_poses.get(r3d_stem, {})
        if 'object0' not in ep_data or 'object1' not in ep_data:
            print(f"  [Warning] {r3d_stem}: object0 or object1 pose missing, skipping")
            continue

        K_path = os.path.join(extract_path, 'K.txt')
        K = np.loadtxt(K_path).reshape(3, 3)
        n_frames = min(len(ep_data['object0']), len(ep_data['object1']))

        combined_video_path = os.path.join(extract_path, 'vis', 'pose_track_combined.mp4')
        os.makedirs(os.path.join(extract_path, 'vis'), exist_ok=True)
        video_writer = imageio.get_writer(combined_video_path, fps=40)
        for frame_idx in range(n_frames):
            rgb_path = os.path.join(extract_path, 'rgb', f'{frame_idx}.jpg')
            rgb = imageio.imread(rgb_path)[..., :3]
            vis = get_vis_pose(pose=ep_data['object0'][frame_idx], color=rgb, K=K, mesh=all_meshes['object0'])
            vis = get_vis_pose(pose=ep_data['object1'][frame_idx], color=vis, K=K, mesh=all_meshes['object1'])
            video_writer.append_data(vis)
        video_writer.close()
        print(f"  Combined video saved: {combined_video_path}")

    # Save the point cloud
    for r3d_file in r3d_path_list:
        print(r3d_file)
        extract_path = os.path.join(dataset_path, Path(r3d_file).stem)
        pcd = o3d.io.read_point_cloud(f'{extract_path}/pc_original_in_world.ply')
        points = np.asarray(pcd.points)

        from utils.pose_utils import compute_rel_transform
        import utils.transform_utils as T

        grasp_obj0_pose = np.load(os.path.join(extract_path, f"grasp_object0_poses.npy"))[0]
        grasp_obj1_pose = np.load(os.path.join(extract_path, f"grasp_object1_poses.npy"))[0]
        points = np.vstack([
                compute_rel_transform(grasp_obj1_pose[:3], T.quat2mat(grasp_obj1_pose[3:]), p[:3], T.quat2mat(grasp_obj0_pose[3:]))[0]
                for p in points
            ]
        )
        pcd.points = o3d.utility.Vector3dVector(points.reshape(-1, 3))
        o3d.io.write_point_cloud(f"{extract_path}/scene_in_target.ply", pcd)
