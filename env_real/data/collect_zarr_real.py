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

import glob
from pathlib import Path
import shutil
import copy
import zarr
import pickle
import json
import math
import numpy as np
from PIL import Image
from termcolor import cprint
from scipy.spatial.transform import Rotation as R
from scipy.signal import savgol_filter

# --- Visualization library setup ---
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# utils imports
from utils.pose_utils import get_rel_pose, euler_from_quaternion, quaternion_from_euler, calculate_action

# =========================================================
# 1. Helper Functions
# =========================================================

def normalize(v, epsilon=1e-8):
    norm = np.linalg.norm(v)
    if norm < epsilon: return np.zeros_like(v)
    return v / norm

def crop_object_image(rgb_path, mask_path, target_size=(512, 512), padding=10):
    if not os.path.exists(rgb_path):
        return Image.new('RGB', target_size, (0, 0, 0))
    
    rgb = Image.open(rgb_path).convert("RGB")
    
    if not os.path.exists(mask_path):
        return rgb.resize(target_size, Image.LANCZOS)

    mask = Image.open(mask_path).convert("L")
    mask_np = np.array(mask)
    coords = np.argwhere(mask_np > 128)
    
    if len(coords) == 0:
        return rgb.resize(target_size, Image.LANCZOS)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    
    y0 = max(0, y0 - padding)
    x0 = max(0, x0 - padding)
    y1 = min(mask_np.shape[0], y1 + padding)
    x1 = min(mask_np.shape[1], x1 + padding)
    
    h = y1 - y0; w = x1 - x0
    if h > w:
        center_x = (x0 + x1) // 2; half_h = h // 2
        x0 = max(0, center_x - half_h); x1 = min(mask_np.shape[1], center_x + half_h)
    else:
        center_y = (y0 + y1) // 2; half_w = w // 2
        y0 = max(0, center_y - half_w); y1 = min(mask_np.shape[0], center_y + half_w)

    cropped = rgb.crop((x0, y0, x1, y1))
    resized = cropped.resize(target_size, Image.LANCZOS)
    
    return resized

def get_average_pose(pose0, pose1):
    """Same planar-projection scheme as pose_utils.py. Preserves the Z axis (v_up)."""
    pos0, quat0 = pose0[:3], pose0[3:]; pos1, quat1 = pose1[:3], pose1[3:]
    try: rot0 = R.from_quat(quat0); rot1 = R.from_quat(quat1)
    except: raise ValueError("Invalid quaternion")

    mid_position = (pos0 + pos1) / 2.0

    # Z axis: mean of the two objects' local Z axes -> up direction (preserved)
    z_vec_local = np.array([0.0, 0.0, 1.0])
    v_z1 = rot0.apply(z_vec_local); v_z2 = rot1.apply(z_vec_local)
    v_up = normalize(v_z1 + v_z2)
    if np.linalg.norm(v_up) < 1e-8: v_up = np.array([0.0, 0.0, 1.0])

    # X axis: pos0->pos1 with the v_up component removed (projected onto the horizontal plane)
    vec = pos1 - pos0
    vec_flat = vec - np.dot(vec, v_up) * v_up
    x_axis = normalize(vec_flat)
    if np.linalg.norm(x_axis) < 1e-8: x_axis = np.array([1.0, 0.0, 0.0])

    # Y and Z axes: enforce orthogonality
    y_axis = normalize(np.cross(v_up, x_axis))
    z_axis_final = normalize(np.cross(x_axis, y_axis))

    rotation_matrix = np.column_stack([x_axis, y_axis, z_axis_final])
    return np.concatenate([mid_position, R.from_matrix(rotation_matrix).as_quat()])

def transform_to_anchor_frame(poses_7d, T_anchor_world):
    transformed_poses = []
    for p in poses_7d:
        T_world_obj = np.eye(4); T_world_obj[:3, 3] = p[:3]; T_world_obj[:3, :3] = R.from_quat(p[3:]).as_matrix()
        T_anchor_obj = T_anchor_world @ T_world_obj
        transformed_poses.append(np.concatenate([T_anchor_obj[:3, 3], R.from_matrix(T_anchor_obj[:3, :3]).as_quat()]))
    return np.array(transformed_poses)

def check_pose_diff(pose1, pose2, trans_threshold, rot_threshold):
    action = calculate_action(pose1, pose2); dist = np.linalg.norm(action[:3])
    angle_diff = R.from_quat(pose2[3:]).as_rotvec() - R.from_quat(pose1[3:]).as_rotvec()
    return dist >= trans_threshold or np.max(angle_diff) >= rot_threshold

def clean_keyframe(key_frame_idx_list, obj_anchor_pose, trans_threshold=0.3, rot_threshold=np.radians(30)):
    new_frame_idx_list = []
    if not key_frame_idx_list: return []
    prev = key_frame_idx_list[0]; new_frame_idx_list.append(prev)
    for idx in range(1, len(key_frame_idx_list)):
        curr = key_frame_idx_list[idx]
        if check_pose_diff(obj_anchor_pose[prev], obj_anchor_pose[curr], trans_threshold, rot_threshold):
            new_frame_idx_list.append(curr); prev = curr
    # Keep the last frame: append it if the pose differs enough, otherwise replace the last keyframe with it
    if len(key_frame_idx_list) > 1 and new_frame_idx_list[-1] != key_frame_idx_list[-1]:
        last_candidate = key_frame_idx_list[-1]
        if check_pose_diff(obj_anchor_pose[new_frame_idx_list[-1]], obj_anchor_pose[last_candidate],
                           trans_threshold, rot_threshold):
            new_frame_idx_list.append(last_candidate)
        else:
            new_frame_idx_list[-1] = last_candidate  # small difference -> overwrite
    return new_frame_idx_list

# =========================================================
# 2. Keyframe Extraction
# =========================================================

def clean_keyframe_by_dynamics(key_frame_idx_list, poses, thresholds=None, k=5):
    if len(poses) == 0: return key_frame_idx_list
    if thresholds is None: thresholds = { 'linear_score_min': 0.02, 'angular_score_min': 0.1 }

    poses_arr = np.array(poses)
    for i in range(1, len(poses_arr)):
        if np.dot(poses_arr[i, 3:], poses_arr[i-1, 3:]) < 0: poses_arr[i, 3:] *= -1

    smoothed = np.zeros_like(poses_arr)
    if len(poses_arr) > 15:
        for i in range(3): smoothed[:, i] = savgol_filter(poses_arr[:, i], window_length=15, polyorder=2)
        for i in range(3, 7): smoothed[:, i] = savgol_filter(poses_arr[:, i], window_length=15, polyorder=2)
        quats = smoothed[:, 3:] / np.linalg.norm(smoothed[:, 3:], axis=1, keepdims=True)
        smoothed[:, 3:] = quats
    else: smoothed = poses_arr

    n = len(poses); scores = np.zeros((n, 2))
    for t in range(k, n - k):
        v_in = smoothed[t][:3] - smoothed[t-k][:3]; v_out = smoothed[t+k][:3] - smoothed[t][:3]
        if np.linalg.norm(v_in) > 0.01 or np.linalg.norm(v_out) > 0.01: scores[t, 0] = np.linalg.norm(v_out - v_in)
        
        q_prev = R.from_quat(smoothed[t-k][3:]); q_curr = R.from_quat(smoothed[t][3:]); q_next = R.from_quat(smoothed[t+k][3:])
        w_in = (q_curr * q_prev.inv()).as_rotvec(); w_out = (q_next * q_curr.inv()).as_rotvec()
        if np.linalg.norm(w_in) > 0.035 or np.linalg.norm(w_out) > 0.035: scores[t, 1] = np.linalg.norm(w_out - w_in)

    new_idx = []; 
    if key_frame_idx_list: new_idx.append(key_frame_idx_list[0])
    candidates = [idx for idx in key_frame_idx_list if k < idx < n - k]
    for t in candidates:
        if (scores[t, 0] > thresholds['linear_score_min'] and scores[t, 0] > scores[t-1, 0] and scores[t, 0] > scores[t+1, 0]) or \
           (scores[t, 1] > thresholds['angular_score_min'] and scores[t, 1] > scores[t-1, 1] and scores[t, 1] > scores[t+1, 1]):
            new_idx.append(t)
            
    if key_frame_idx_list and key_frame_idx_list[-1] not in new_idx: new_idx.append(key_frame_idx_list[-1])
    new_idx.sort()
    return new_idx

def merge_keyframes_with_priority(static_indices, dynamic_indices, min_interval=15):
    dynamics_set = set(dynamic_indices); statics_set = set(static_indices)
    all_cand = sorted(list(dynamics_set | statics_set))
    if not all_cand: return []

    final = []
    for idx in all_cand:
        if not final: final.append(idx); continue
        if idx - final[-1] >= min_interval: final.append(idx)
        elif idx in dynamics_set:
            if final[-1] not in dynamics_set: final.pop(); final.append(idx)
    # Keep the last frame: append it if the interval is large enough, otherwise replace the last keyframe with it
    last_cand = all_cand[-1]
    if final and last_cand != final[-1]:
        if last_cand - final[-1] >= min_interval:
            final.append(last_cand)
        else:
            final[-1] = last_cand  # interval too small -> overwrite
    return final

# =========================================================
# 3. Visualization
# =========================================================

def save_keyframe_visualization(episode_path, key_indices):
    images_dir = os.path.join(episode_path, 'rgb')
    save_path = os.path.join(episode_path, 'keyframe_vis.png')
    if not os.path.exists(images_dir) or not key_indices: return
    cols = 5; rows = math.ceil(len(key_indices) / cols)
    plt.figure(figsize=(4 * cols, 4 * rows))
    plt.suptitle(f"Keyframes: {key_indices}", fontsize=16)
    for i, idx in enumerate(key_indices):
        ax = plt.subplot(rows, cols, i + 1)
        path = os.path.join(images_dir, f"{idx}.jpg")
        if not os.path.exists(path): path = os.path.join(images_dir, f"{idx}.png")
        if os.path.exists(path):
            try: ax.imshow(Image.open(path)); ax.set_title(f"Frame: {idx}", fontsize=12)
            except: pass
        ax.axis('off')
    plt.tight_layout(); plt.savefig(save_path); plt.close()

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d(); y_limits = ax.get_ylim3d(); z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0]); y_range = abs(y_limits[1] - y_limits[0]); z_range = abs(z_limits[1] - z_limits[0])
    plot_radius = 0.5 * max([x_range, y_range, z_range])
    x_mid = np.mean(x_limits); y_mid = np.mean(y_limits); z_mid = np.mean(z_limits)
    ax.set_xlim3d([x_mid - plot_radius, x_mid + plot_radius])
    ax.set_ylim3d([y_mid - plot_radius, y_mid + plot_radius])
    ax.set_zlim3d([z_mid - plot_radius, z_mid + plot_radius])

def visualize_anchor_poses_3d(data_dict, save_dir, filename="debug_anchor_poses_3d.png", skip_step=1, view_elev=30, view_azim=120):
    obj0 = np.array(data_dict["obj0_state_in_anchor_arrays"])
    obj1 = np.array(data_dict["obj1_state_in_anchor_arrays"])
    if len(obj0) == 0: return

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f"3D Trajectory (Keyframes: {len(obj0)})")

    def plot(poses, c, lbl):
        pos = poses[:, :3]; ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], c=c, label=lbl, alpha=0.6)
        for i in range(0, len(poses), skip_step):
            p = pos[i]; m = R.from_quat(poses[i, 3:]).as_matrix() * 0.05
            ax.quiver(p[0], p[1], p[2], m[0,0], m[0,1], m[0,2], color='r')
            ax.quiver(p[0], p[1], p[2], m[1,0], m[1,1], m[1,2], color='g')
            ax.quiver(p[0], p[1], p[2], m[2,0], m[2,1], m[2,2], color='b')
            ax.text(p[0], p[1], p[2], str(i), fontsize=8)
            if i==0: ax.scatter(p[0], p[1], p[2], c='k', s=50)

    plot(obj0, 'cyan', 'Object 0'); plot(obj1, 'magenta', 'Object 1')
    # Draw the anchor origin and axes (orientation of the anchor frame)
    ax.scatter(0, 0, 0, c='k', marker='x', s=100, label='Origin')
    anchor_len = 0.08
    ax.quiver(0, 0, 0, anchor_len, 0, 0, color='r', linewidth=3, label='Anchor X')
    ax.quiver(0, 0, 0, 0, anchor_len, 0, color='g', linewidth=3, label='Anchor Y')
    ax.quiver(0, 0, 0, 0, 0, anchor_len, color='b', linewidth=3, label='Anchor Z')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z'); ax.legend()
    ax.view_init(elev=view_elev, azim=view_azim)
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    r = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0])); c = np.mean(limits, axis=1)
    ax.set_xlim3d([c[0]-r, c[0]+r]); ax.set_ylim3d([c[1]-r, c[1]+r]); ax.set_zlim3d([c[2]-r, c[2]+r])
    plt.savefig(os.path.join(save_dir, filename)); plt.close()
    print(f"   [Vis] Saved 3D plot to: {os.path.join(save_dir, filename)}")

# =========================================================
# 4. Main Collection
# =========================================================

def collect_narr_function(poses_dict_list, episode_paths, intermediate_frame_length=8, task_name=None):
    arrays_sub_dict_list = []
    total_count_sub_list = []

    for i, (poses_dict, episode_path) in enumerate(zip(poses_dict_list, episode_paths)):
        arrays_sub_dict = {
            "obj0_to_obj1_state": [], "obj0_state_in_anchor": [],
            "obj1_to_obj0_state": [], "obj1_state_in_anchor": [],
            "obj0_to_obj1_state_next": [], "obj0_state_next_in_anchor": [],
            "obj1_to_obj0_state_next": [], "obj1_state_next_in_anchor": [],
            "obj0_to_obj1_action": [], "obj1_to_obj0_action": [],
            "obj0_anchor_action": [], "obj1_anchor_action": [],
            "progress": [], "progress_binary": [],
        }
        total_count_sub = 0

        obj0_pose = poses_dict["grasp_obj0_pose"]; obj1_pose = poses_dict["grasp_obj1_pose"]
        rel0 = poses_dict["grasp_obj0_pose_relative_to_grasp_obj1"]
        rel1 = poses_dict["grasp_obj1_pose_relative_to_grasp_obj0"]
        original_indices = poses_dict.get("original_demo_index")

        seq_len = len(obj0_pose)
        sample_idx = range(0, seq_len, intermediate_frame_length)

        # Dynamics (velocity/acceleration change) thresholds for keyframe detection
        dyn_thresholds = { 'linear_score_min': 0.03, 'angular_score_min': 0.15 } 
        
        obj0_key = clean_keyframe_by_dynamics(sample_idx, obj0_pose, thresholds=dyn_thresholds)
        obj1_key = clean_keyframe_by_dynamics(sample_idx, obj1_pose, thresholds=dyn_thresholds)
        
        # Pose-difference (translation/rotation) thresholds for keyframe detection
        trans_th = 0.06
        rot_th = np.radians(30)

        rel0_key = clean_keyframe(range(0, len(rel0), intermediate_frame_length), rel0, trans_threshold=trans_th, rot_threshold=rot_th)
        rel1_key = clean_keyframe(range(0, len(rel1), intermediate_frame_length), rel1, trans_threshold=trans_th, rot_threshold=rot_th)

        # Minimum frame interval between keyframes (prevents keyframes that are too close together)
        key_indices = merge_keyframes_with_priority(
            sorted(list(set(rel0_key) | set(rel1_key))), 
            sorted(list(set(obj0_key) | set(obj1_key))), 
            min_interval=15
        )

        if episode_path and original_indices:
            try:
                final_indices = [int(original_indices[k]) for k in key_indices]
                with open(os.path.join(episode_path, 'keyframelist.json'), 'w') as f: json.dump(final_indices, f, indent=4)
                print(f"[Success] Saved keyframelist.json (Count: {len(final_indices)})")
                save_keyframe_visualization(episode_path, final_indices)
            except: pass

        for idx in range(len(key_indices)-1):
            cur = key_indices[idx]; nxt = key_indices[idx+1]
            obj0_rel_act = calculate_action(rel0[cur], rel0[nxt]); obj1_rel_act = calculate_action(rel1[cur], rel1[nxt])
            obj0_anch_act = calculate_action(obj0_pose[cur], obj0_pose[nxt]); obj1_anch_act = calculate_action(obj1_pose[cur], obj1_pose[nxt])

            # put_truck: keep the basket (obj0) rotation fixed.
            # The rotation action is zero and the state/state_next rotations are identical -> the model trains on consistent data
            if task_name == 'put_truck_toy_in_basket':
                obj0_anch_act[3:] = np.array([0.0, 0.0, 0.0, 1.0])
                obj0_rel_act[3:] = np.array([0.0, 0.0, 0.0, 1.0])
                # make the state_next rotation identical to the current state
                obj0_pose_nxt_fixed = obj0_pose[nxt].copy()
                obj0_pose_nxt_fixed[3:] = obj0_pose[cur][3:]  # rotation = current
                rel0_nxt_fixed = rel0[nxt].copy()
                rel0_nxt_fixed[3:] = rel0[cur][3:]
            else:
                obj0_pose_nxt_fixed = obj0_pose[nxt]
                rel0_nxt_fixed = rel0[nxt]

            total_count_sub += 1
            arrays_sub_dict["obj0_to_obj1_state"].append(rel0[cur]); arrays_sub_dict["obj0_state_in_anchor"].append(obj0_pose[cur])
            arrays_sub_dict["obj1_to_obj0_state"].append(rel1[cur]); arrays_sub_dict["obj1_state_in_anchor"].append(obj1_pose[cur])
            arrays_sub_dict["obj0_to_obj1_state_next"].append(rel0_nxt_fixed); arrays_sub_dict["obj0_state_next_in_anchor"].append(obj0_pose_nxt_fixed)
            arrays_sub_dict["obj1_to_obj0_state_next"].append(rel1[nxt]); arrays_sub_dict["obj1_state_next_in_anchor"].append(obj1_pose[nxt])
            arrays_sub_dict["obj0_to_obj1_action"].append(obj0_rel_act); arrays_sub_dict["obj1_to_obj0_action"].append(obj1_rel_act)
            arrays_sub_dict["obj0_anchor_action"].append(obj0_anch_act); arrays_sub_dict["obj1_anchor_action"].append(obj1_anch_act)

        if key_indices:
            last = key_indices[-1]; total_count_sub += 1
            zero = calculate_action(obj0_pose[last], obj0_pose[last])
            arrays_sub_dict["obj0_to_obj1_state"].append(rel0[last]); arrays_sub_dict["obj0_state_in_anchor"].append(obj0_pose[last])
            arrays_sub_dict["obj1_to_obj0_state"].append(rel1[last]); arrays_sub_dict["obj1_state_in_anchor"].append(obj1_pose[last])
            arrays_sub_dict["obj0_to_obj1_state_next"].append(rel0[last]); arrays_sub_dict["obj0_state_next_in_anchor"].append(obj0_pose[last])
            arrays_sub_dict["obj1_to_obj0_state_next"].append(rel1[last]); arrays_sub_dict["obj1_state_next_in_anchor"].append(obj1_pose[last])
            arrays_sub_dict["obj0_to_obj1_action"].append(zero); arrays_sub_dict["obj1_to_obj0_action"].append(zero)
            arrays_sub_dict["obj0_anchor_action"].append(zero); arrays_sub_dict["obj1_anchor_action"].append(zero)

        if total_count_sub > 0:
            prog = np.linspace(0., 1., total_count_sub).reshape(-1, 1)
            arrays_sub_dict["progress"].extend(prog)
            bin_prog = np.zeros_like(prog); bin_prog[-1] = 1.
            arrays_sub_dict["progress_binary"].extend(bin_prog)

        arrays_sub_dict_list.append(arrays_sub_dict)
        total_count_sub_list.append(total_count_sub)

    return arrays_sub_dict_list, total_count_sub_list

def save_zarr(save_dir, *args):
    (obj0_to_obj1_state_arrays, obj0_state_in_anchor_arrays, obj0_to_obj1_state_next_arrays, 
     obj0_state_next_in_anchor_arrays, obj1_to_obj0_state_arrays, obj1_state_in_anchor_arrays, 
     obj1_to_obj0_state_next_arrays, obj1_state_next_in_anchor_arrays, obj0_anchor_action_arrays, 
     obj1_anchor_action_arrays, progress_arrays, progress_binary_arrays, variation_arrays, episode_ends_arrays) = args
    
    if len(obj0_to_obj1_state_arrays) == 0:
        print("[Warning] No data to save!"); return

    # Do not delete the folder here; keep it if it exists (protects the saved images).
    cprint(f'Saved zarr file to {save_dir}', 'green')
    os.makedirs(save_dir, exist_ok=True) # keep the existing folder

    def stack(x): return np.stack(x, axis=0)
    root = zarr.group(save_dir); data = root.require_group('data'); meta = root.require_group('meta')
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1); ch = 100

    data.create_dataset('obj0_to_obj1_state', data=stack(obj0_to_obj1_state_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj0_state_in_anchor', data=stack(obj0_state_in_anchor_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj0_to_obj1_state_next', data=stack(obj0_to_obj1_state_next_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj0_state_next_in_anchor', data=stack(obj0_state_next_in_anchor_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)

    data.create_dataset('obj1_to_obj0_state', data=stack(obj1_to_obj0_state_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj1_state_in_anchor', data=stack(obj1_state_in_anchor_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj1_to_obj0_state_next', data=stack(obj1_to_obj0_state_next_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj1_state_next_in_anchor', data=stack(obj1_state_next_in_anchor_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)

    data.create_dataset('obj0_anchor_action', data=stack(obj0_anchor_action_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('obj1_anchor_action', data=stack(obj1_anchor_action_arrays), chunks=(ch, 7), dtype='float32', overwrite=True, compressor=comp)

    data.create_dataset('progress', data=stack(progress_arrays), chunks=(ch, 1), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('progress_binary', data=stack(progress_binary_arrays), chunks=(ch, 1), dtype='float32', overwrite=True, compressor=comp)
    data.create_dataset('variation', data=stack(variation_arrays), chunks=(ch, 1), dtype='int64', overwrite=True, compressor=comp)
    meta.create_dataset('episode_ends', data=np.array(episode_ends_arrays), dtype='int64', overwrite=True, compressor=comp)

# =========================================================
# 5. Execution
# =========================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('task_name', type=str)
    parser.add_argument('dataset_path', default="/tmp/record3d/[task_name]/r3d/", type=str)
    args = parser.parse_args()

    task_name = args.task_name; dataset_path = args.dataset_path
    print(f"Task: {task_name}\nPath: {dataset_path}")
    
    r3d_path_list = sorted(glob.glob(os.path.join(dataset_path, '*.r3d')))

    # Clean the output directory once at startup
    real_data_root = os.environ.get("DOLBI_REAL_DATA_ROOT", "/data/real")
    save_dir = f"{real_data_root}/{task_name}/zarr/"
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir) # remove the existing zarr (including images)
        
    image_save_dir = os.path.join(save_dir, "images")
    os.makedirs(image_save_dir, exist_ok=True) # recreate the folder

    cur_data_dict = {
        "total_count": 0,
        "obj0_state_arrays": [], "obj0_state_in_anchor_arrays": [],
        "obj0_state_next_arrays": [], "obj0_state_next_in_anchor_arrays": [],
        "obj1_state_arrays": [], "obj1_state_in_anchor_arrays": [],
        "obj1_state_next_arrays": [], "obj1_state_next_in_anchor_arrays": [],
        "obj0_anchor_action_arrays": [], "obj1_anchor_action_arrays": [],
        "progress_arrays": [], "progress_binary_arrays": [],
        "variation_arrays": [], "episode_ends_arrays": [],
        "lang_list": [],  
    }
    variation = 0 

    for episode_idx, r3d_file in enumerate(r3d_path_list):
        print(f"\nProcessing [{episode_idx}]: {r3d_file}")
        extract_path = os.path.join(dataset_path, Path(r3d_file).stem)
        episode_path = extract_path

        try:
            obj0_poses = np.load(os.path.join(extract_path, "grasp_object0_poses.npy"))
            obj1_poses = np.load(os.path.join(extract_path, "grasp_object1_poses.npy"))
        except FileNotFoundError:
            print("Skipping (Pose not found)"); continue

        anchor_7d = get_average_pose(obj0_poses[0], obj1_poses[0])
        T_world_anchor = anchor_7d
        pos = anchor_7d[:3]; quat = anchor_7d[3:]
        rot = R.from_quat(quat).as_matrix()
        T_anchor_world = np.eye(4); T_anchor_world[:3, :3] = rot.T; T_anchor_world[:3, 3] = -rot.T @ pos

        obj0_anchor = transform_to_anchor_frame(obj0_poses, T_anchor_world)
        obj1_anchor = transform_to_anchor_frame(obj1_poses, T_anchor_world)

        # pour_water_to_cup: remove the spin of the pitcher (obj1) about its local Z axis.
        # Tilt (change in the Z-axis direction) is kept; only the spin around the Z axis is removed.
        # Implemented via swing-twist decomposition: projecting the initial X axis instead is singular
        # at tilt ~ 90 deg and flips sign for tilt > 90 deg (exactly the range a pouring motion covers).
        if task_name == 'pour_water_to_cup':
            init_R = R.from_quat(obj1_anchor[0, 3:]).as_matrix()
            init_z = init_R[:, 2]

            for i in range(len(obj1_anchor)):
                curr_R = R.from_quat(obj1_anchor[i, 3:]).as_matrix()
                curr_z = curr_R[:, 2]

                # Apply to init_R the shortest rotation (swing) that takes init_z to curr_z
                # = keeps the tilt, removes the twist (spin) about curr_z
                cos_a = float(np.clip(np.dot(init_z, curr_z), -1.0, 1.0))
                axis = np.cross(init_z, curr_z)
                axis_n = np.linalg.norm(axis)
                if axis_n < 1e-8:
                    if cos_a > 0:
                        swing = np.eye(3)  # identical
                    else:
                        # 180 deg flip: rotate about an arbitrary axis perpendicular to curr_z
                        tmp = np.array([1.0, 0.0, 0.0])
                        if abs(np.dot(tmp, init_z)) > 0.9:
                            tmp = np.array([0.0, 1.0, 0.0])
                        perp = tmp - np.dot(tmp, init_z) * init_z
                        perp /= np.linalg.norm(perp)
                        swing = R.from_rotvec(perp * np.pi).as_matrix()
                else:
                    angle = np.arccos(cos_a)
                    swing = R.from_rotvec(axis / axis_n * angle).as_matrix()

                new_R = swing @ init_R  # twist removed, swing only
                # Numerical error may leave it slightly off curr_z, so force the last column to curr_z
                new_x = new_R[:, 0]
                new_x = new_x - np.dot(new_x, curr_z) * curr_z
                nx = np.linalg.norm(new_x)
                if nx > 1e-8:
                    new_x = new_x / nx
                else:
                    new_x = new_R[:, 0]
                new_y = np.cross(curr_z, new_x)
                new_y = new_y / np.linalg.norm(new_y)

                obj1_anchor[i, 3:] = R.from_matrix(np.column_stack([new_x, new_y, curr_z])).as_quat()

        full_trajectory_data = {
            "obj0_state_in_anchor_arrays": obj0_anchor,
            "obj1_state_in_anchor_arrays": obj1_anchor
        }
        
        # Save under a separate file name ("full_trajectory_3d.png").
        # skip_step=5 keeps the plot from getting too dense, since there are many frames.
        visualize_anchor_poses_3d(
            full_trajectory_data, 
            save_dir=extract_path, 
            filename="full_trajectory_3d.png", 
            skip_step=5
        )
        
        # Save Images
        first_frame = 0 
        rgb_path = os.path.join(episode_path, 'rgb', f'{first_frame}.jpg')
        if not os.path.exists(rgb_path): rgb_path = os.path.join(episode_path, 'rgb', f'{first_frame}.png')
        mask0 = os.path.join(episode_path, 'mask_object0', f'{first_frame}.png')
        mask1 = os.path.join(episode_path, 'mask_object1', f'{first_frame}.png')
        
        img0 = crop_object_image(rgb_path, mask0, target_size=(512, 512))
        img1 = crop_object_image(rgb_path, mask1, target_size=(512, 512))
        
        img0.save(os.path.join(image_save_dir, f"{episode_idx}_obj0.png"))
        img1.save(os.path.join(image_save_dir, f"{episode_idx}_obj1.png"))
        print(f"   [Img] Saved images to {image_save_dir}")

        # Data Prep
        poses_dict = {
            "grasp_obj0_pose": [], "grasp_obj1_pose": [],
            "grasp_obj0_pose_relative_to_grasp_obj1": [], "grasp_obj1_pose_relative_to_grasp_obj0": [],
            "original_demo_index": []
        }
        for i, (p0, p1) in enumerate(zip(obj0_anchor, obj1_anchor)):
            poses_dict["grasp_obj0_pose"].append(p0); poses_dict["grasp_obj1_pose"].append(p1)
            poses_dict["grasp_obj0_pose_relative_to_grasp_obj1"].append(get_rel_pose(p1, p0))
            poses_dict["grasp_obj1_pose_relative_to_grasp_obj0"].append(get_rel_pose(p0, p1))
            poses_dict["original_demo_index"].append(i)

        arrays_list, counts_list = collect_narr_function([poses_dict], [episode_path], task_name=task_name)
        
        for sub_dict, cnt in zip(arrays_list, counts_list):
            vis_data = { "obj0_state_in_anchor_arrays": sub_dict["obj0_state_in_anchor"], "obj1_state_in_anchor_arrays": sub_dict["obj1_state_in_anchor"] }
            try:
                visualize_anchor_poses_3d(vis_data, save_dir=extract_path)
                # view along the y axis (elev=0, azim=90)
                visualize_anchor_poses_3d(vis_data, save_dir=extract_path, filename="debug_anchor_poses_3d_view_y.png", view_elev=0, view_azim=90)
                # view along the z axis (elev=90, azim=0)
                visualize_anchor_poses_3d(vis_data, save_dir=extract_path, filename="debug_anchor_poses_3d_view_z.png", view_elev=90, view_azim=0)
            except: pass

            cur_data_dict["total_count"] += cnt
            cur_data_dict["episode_ends_arrays"].append(cur_data_dict["total_count"])
            
            cur_data_dict["obj0_state_arrays"].extend(copy.deepcopy(sub_dict["obj0_to_obj1_state"]))
            cur_data_dict["obj0_state_in_anchor_arrays"].extend(copy.deepcopy(sub_dict["obj0_state_in_anchor"]))
            cur_data_dict["obj0_state_next_arrays"].extend(copy.deepcopy(sub_dict["obj0_to_obj1_state_next"]))
            cur_data_dict["obj0_state_next_in_anchor_arrays"].extend(copy.deepcopy(sub_dict["obj0_state_next_in_anchor"]))

            cur_data_dict["obj1_state_arrays"].extend(copy.deepcopy(sub_dict["obj1_to_obj0_state"]))
            cur_data_dict["obj1_state_in_anchor_arrays"].extend(copy.deepcopy(sub_dict["obj1_state_in_anchor"]))
            cur_data_dict["obj1_state_next_arrays"].extend(copy.deepcopy(sub_dict["obj1_to_obj0_state_next"]))
            cur_data_dict["obj1_state_next_in_anchor_arrays"].extend(copy.deepcopy(sub_dict["obj1_state_next_in_anchor"]))

            cur_data_dict["obj0_anchor_action_arrays"].extend(copy.deepcopy(sub_dict["obj0_anchor_action"]))
            cur_data_dict["obj1_anchor_action_arrays"].extend(copy.deepcopy(sub_dict["obj1_anchor_action"]))
            cur_data_dict["progress_arrays"].extend(copy.deepcopy(sub_dict["progress"]))
            cur_data_dict["progress_binary_arrays"].extend(copy.deepcopy(sub_dict["progress_binary"]))
            cur_data_dict["variation_arrays"].extend(np.full((len(sub_dict["obj0_anchor_action"]), 1), fill_value=variation))

    # Save Zarr
    save_zarr(
        save_dir,
        cur_data_dict["obj0_state_arrays"], cur_data_dict["obj0_state_in_anchor_arrays"],
        cur_data_dict["obj0_state_next_arrays"], cur_data_dict["obj0_state_next_in_anchor_arrays"],
        cur_data_dict["obj1_state_arrays"], cur_data_dict["obj1_state_in_anchor_arrays"],
        cur_data_dict["obj1_state_next_arrays"], cur_data_dict["obj1_state_next_in_anchor_arrays"],
        cur_data_dict["obj0_anchor_action_arrays"], cur_data_dict["obj1_anchor_action_arrays"],
        cur_data_dict["progress_arrays"], cur_data_dict["progress_binary_arrays"],
        cur_data_dict["variation_arrays"], cur_data_dict["episode_ends_arrays"]
    )
    print(f"\nAll Done! Images are safely stored in: {image_save_dir}")