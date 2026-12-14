#!/usr/bin/env python3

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
import json
import logging
import sys
import numpy as np
import pickle
import copy
import traceback
from PIL import Image


# -------------------------------------------------------------------
# 1. RLBench/PyRep Imports
# -------------------------------------------------------------------
from pyrep.const import RenderMode
from rlbench import ObservationConfig
from rlbench.observation_config import CameraConfig
from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
from rlbench.action_modes.arm_action_modes import BimanualJointVelocity, BimanualJointPosition
from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
import rlbench.backend.task as task
from rlbench.backend import utils
from rlbench.backend.const import *
from rlbench.backend.task import BIMANUAL_TASKS_PATH
from rlbench.backend.exceptions import BoundaryError, InvalidActionError, TaskEnvironmentError, WaypointError, DemoError

# -------------------------------------------------------------------
# 2. Utility/Plotting Imports
# -------------------------------------------------------------------
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Rotation

# -------------------------------------------------------------------
# 3. CLI Imports
# -------------------------------------------------------------------
import rich_click as click

# object meshes shipped with the repository
DEFAULT_MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets', 'mesh')
from rich.logging import RichHandler
from click_prompt import choice_option
from click_prompt import filepath_option

# -------------------------------------------------------------------
# 4. Project-Specific Imports (including path setup)
# -------------------------------------------------------------------
# Add the repository root to sys.path
try:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from env_rlbench_peract.utils.rlbench_utils import MyEnvironmentPeract
    from utils.collect_utils_rlbench import collect_narr_function, save_zarr
except ImportError as e:
    logging.error(f"Failed to import project-specific modules: {e}")
    logging.error("Please ensure sys.path points to the correct directories.")
    sys.exit(1)


# -------------------------------------------------------------------
# 5. Helper Functions
# -------------------------------------------------------------------

def check_and_make(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def project_3d_to_2d(point_3d, intrinsics, extrinsics):
    point_homogeneous = np.append(point_3d, 1)
    point_camera_coord = np.linalg.inv(extrinsics) @ point_homogeneous
    uvw = intrinsics @ point_camera_coord[:3]
    if uvw[2] <= 0: return None
    u = int(uvw[0] / uvw[2])
    v = int(uvw[1] / uvw[2])
    return u, v

def crop_object_from_image(rgb_image, target_mask, output_size=(512, 512), padding=10):
    if target_mask.dtype == bool:
        target_mask = target_mask.astype(np.uint8) * 255
    
    if not np.any(target_mask):
        return None
    
    rows, cols = np.where(target_mask > 0)
    if len(rows) == 0: return None

    rmin, rmax = rows.min(), rows.max()
    cmin, cmax = cols.min(), cols.max()

    h, w, _ = rgb_image.shape
    rmin_pad = max(0, rmin - padding)
    rmax_pad = min(h, rmax + 1 + padding)
    cmin_pad = max(0, cmin - padding)
    cmax_pad = min(w, cmax + 1 + padding)
    
    tight_crop_rgb = rgb_image[rmin_pad:rmax_pad, cmin_pad:cmax_pad]
    tight_crop_mask = target_mask[rmin_pad:rmax_pad, cmin_pad:cmax_pad]
    
    tight_rgba = np.dstack((tight_crop_rgb, tight_crop_mask))
    tight_rgba_pil = Image.fromarray(tight_rgba, 'RGBA')

    original_w, original_h = tight_rgba_pil.size
    target_w, target_h = output_size
    ratio = min(target_w / original_w, target_h / original_h)
    new_size = (int(original_w * ratio), int(original_h * ratio))

    resized_pil = tight_rgba_pil.resize(new_size, Image.Resampling.LANCZOS)

    canvas_pil = Image.new('RGB', output_size, (255, 255, 255))
    paste_x = (target_w - new_size[0]) // 2
    paste_y = (target_h - new_size[1]) // 2
    canvas_pil.paste(resized_pil, (paste_x, paste_y), mask=resized_pil)

    return canvas_pil

def rgb_handles_to_mask(rgb_coded_handles):
    int_handles = np.round(rgb_coded_handles * 255).astype(np.int32)
    return (int_handles[:, :, 0] +
            int_handles[:, :, 1] * 256 +
            int_handles[:, :, 2] * 256 * 256)

def crop_from_best_view(obs, obj_handle, padding: int = 10):
    CAMERA_NAMES = ['front'] # other options: 'left_shoulder', 'right_shoulder', 'overhead', 'wrist_left', 'wrist_right'
    
    correct_obj_handle = obj_handle
    if correct_obj_handle is None:
        logging.warning("Could not find 'grasp_obj_handle' in obs.misc.")
        return None

    best_camera_name = None
    best_target_mask = None
    max_pixel_count = 0
    
    for cam_name in CAMERA_NAMES:
        mask_image_float = obs.perception_data.get(f'{cam_name}_mask')
        if mask_image_float is None:
            continue
        
        id_map = rgb_handles_to_mask(mask_image_float)
        binary_mask = (id_map == correct_obj_handle)
        pixel_count = np.sum(binary_mask)
        
        if pixel_count > max_pixel_count:
            max_pixel_count = pixel_count
            best_camera_name = cam_name
            best_target_mask = binary_mask

    if best_camera_name is not None:
        logging.debug(f"Best view found: '{best_camera_name}' with {max_pixel_count} pixels.")
        best_rgb_image = obs.perception_data.get(f'{best_camera_name}_rgb')
        if best_rgb_image is None:
            logging.warning(f"Found best mask in '{best_camera_name}' but no corresponding RGB image.")
            return None
        best_target_mask_uint8 = best_target_mask.astype(np.uint8) * 255
        return crop_object_from_image(best_rgb_image, best_target_mask_uint8)
    else:
        logging.warning(f"Object with handle {correct_obj_handle} not visible in any camera view.")
        return None

# -------------------------------------------------------------------
# 6. save_demo
# -------------------------------------------------------------------
def save_demo(demo, example_path, variation, initial_grasp_obj0_image=None, initial_grasp_obj1_image=None):

    # Define camera paths
    left_shoulder_rgb_path = os.path.join(example_path, LEFT_SHOULDER_RGB_FOLDER)
    left_shoulder_depth_path = os.path.join(example_path, LEFT_SHOULDER_DEPTH_FOLDER)
    left_shoulder_mask_path = os.path.join(example_path, LEFT_SHOULDER_MASK_FOLDER)
    right_shoulder_rgb_path = os.path.join(example_path, RIGHT_SHOULDER_RGB_FOLDER)
    right_shoulder_depth_path = os.path.join(example_path, RIGHT_SHOULDER_DEPTH_FOLDER)
    right_shoulder_mask_path = os.path.join(example_path, RIGHT_SHOULDER_MASK_FOLDER)
    overhead_rgb_path = os.path.join(example_path, OVERHEAD_RGB_FOLDER)
    overhead_depth_path = os.path.join(example_path, OVERHEAD_DEPTH_FOLDER)
    overhead_mask_path = os.path.join(example_path, OVERHEAD_MASK_FOLDER)
    
    wrist_left_rgb_path = os.path.join(example_path, WRIST_LEFT_RGB_FOLDER)
    wrist_left_depth_path = os.path.join(example_path, WRIST_LEFT_DEPTH_FOLDER)
    wrist_left_mask_path = os.path.join(example_path, WRIST_LEFT_MASK_FOLDER)

    wrist_right_rgb_path = os.path.join(example_path, WRIST_RIGHT_RGB_FOLDER)
    wrist_right_depth_path = os.path.join(example_path, WRIST_RIGHT_DEPTH_FOLDER)
    wrist_right_mask_path = os.path.join(example_path, WRIST_RIGHT_MASK_FOLDER)
    
    front_rgb_path = os.path.join(example_path, FRONT_RGB_FOLDER)
    front_depth_path = os.path.join(example_path, FRONT_DEPTH_FOLDER)
    front_mask_path = os.path.join(example_path, FRONT_MASK_FOLDER)

    grasp_obj0_rgb_path = os.path.join(example_path, 'grasp_obj0_rgb')
    grasp_obj1_rgb_path = os.path.join(example_path, 'grasp_obj1_rgb')

    # Create all directories
    check_and_make(example_path)
    check_and_make(left_shoulder_rgb_path)
    check_and_make(left_shoulder_depth_path)
    check_and_make(left_shoulder_mask_path)
    check_and_make(right_shoulder_rgb_path)
    check_and_make(right_shoulder_depth_path)
    check_and_make(right_shoulder_mask_path)
    check_and_make(overhead_rgb_path)
    check_and_make(overhead_depth_path)
    check_and_make(overhead_mask_path)
    check_and_make(wrist_left_rgb_path)
    check_and_make(wrist_left_depth_path)
    check_and_make(wrist_left_mask_path)
    check_and_make(wrist_right_rgb_path)
    check_and_make(wrist_right_depth_path)
    check_and_make(wrist_right_mask_path)
    check_and_make(front_rgb_path)
    check_and_make(front_depth_path)
    check_and_make(front_mask_path)
    check_and_make(grasp_obj0_rgb_path)
    check_and_make(grasp_obj1_rgb_path)

    for i, obs in enumerate(demo):
        # Save main camera images
        left_shoulder_rgb = Image.fromarray(obs.perception_data['left_shoulder_rgb'])
        left_shoulder_depth = utils.float_array_to_rgb_image(obs.perception_data['left_shoulder_depth'], scale_factor=DEPTH_SCALE)
        left_shoulder_mask = Image.fromarray((obs.perception_data['left_shoulder_mask'] * 255).astype(np.uint8))
        
        right_shoulder_rgb = Image.fromarray(obs.perception_data['right_shoulder_rgb'])
        right_shoulder_depth = utils.float_array_to_rgb_image(obs.perception_data['right_shoulder_depth'], scale_factor=DEPTH_SCALE)
        right_shoulder_mask = Image.fromarray((obs.perception_data['right_shoulder_mask'] * 255).astype(np.uint8))
        
        overhead_rgb = Image.fromarray(obs.perception_data['overhead_rgb'])
        overhead_depth = utils.float_array_to_rgb_image(obs.perception_data['overhead_depth'], scale_factor=DEPTH_SCALE)
        overhead_mask = Image.fromarray((obs.perception_data['overhead_mask'] * 255).astype(np.uint8))
        
        wrist_left_rgb = Image.fromarray(obs.perception_data['wrist_left_rgb'])
        wrist_left_depth = utils.float_array_to_rgb_image(obs.perception_data['wrist_left_depth'], scale_factor=DEPTH_SCALE)
        wrist_left_mask = Image.fromarray((obs.perception_data['wrist_left_mask'] * 255).astype(np.uint8))

        wrist_right_rgb = Image.fromarray(obs.perception_data['wrist_right_rgb'])
        wrist_right_depth = utils.float_array_to_rgb_image(obs.perception_data['wrist_right_depth'], scale_factor=DEPTH_SCALE)
        wrist_right_mask = Image.fromarray((obs.perception_data['wrist_right_mask'] * 255).astype(np.uint8))
        
        front_rgb = Image.fromarray(obs.perception_data['front_rgb'])
        front_depth = utils.float_array_to_rgb_image(obs.perception_data['front_depth'], scale_factor=DEPTH_SCALE)
        front_mask = Image.fromarray((obs.perception_data['front_mask'] * 255).astype(np.uint8))

        # Save to disk
        left_shoulder_rgb.save(os.path.join(left_shoulder_rgb_path, IMAGE_FORMAT % i))
        left_shoulder_depth.save(os.path.join(left_shoulder_depth_path, IMAGE_FORMAT % i))
        left_shoulder_mask.save(os.path.join(left_shoulder_mask_path, IMAGE_FORMAT % i))
        
        right_shoulder_rgb.save(os.path.join(right_shoulder_rgb_path, IMAGE_FORMAT % i))
        right_shoulder_depth.save(os.path.join(right_shoulder_depth_path, IMAGE_FORMAT % i))
        right_shoulder_mask.save(os.path.join(right_shoulder_mask_path, IMAGE_FORMAT % i))
        
        overhead_rgb.save(os.path.join(overhead_rgb_path, IMAGE_FORMAT % i))
        overhead_depth.save(os.path.join(overhead_depth_path, IMAGE_FORMAT % i))
        overhead_mask.save(os.path.join(overhead_mask_path, IMAGE_FORMAT % i))
        
        wrist_left_rgb.save(os.path.join(wrist_left_rgb_path, IMAGE_FORMAT % i))
        wrist_left_depth.save(os.path.join(wrist_left_depth_path, IMAGE_FORMAT % i))
        wrist_left_mask.save(os.path.join(wrist_left_mask_path, IMAGE_FORMAT % i))

        wrist_right_rgb.save(os.path.join(wrist_right_rgb_path, IMAGE_FORMAT % i))
        wrist_right_depth.save(os.path.join(wrist_right_depth_path, IMAGE_FORMAT % i))
        wrist_right_mask.save(os.path.join(wrist_right_mask_path, IMAGE_FORMAT % i))
        
        front_rgb.save(os.path.join(front_rgb_path, IMAGE_FORMAT % i))
        front_depth.save(os.path.join(front_depth_path, IMAGE_FORMAT % i))
        front_mask.save(os.path.join(front_mask_path, IMAGE_FORMAT % i))

        # Save cropped object images (only for the first frame)
        if i == 0:
            if initial_grasp_obj0_image is not None:
                initial_grasp_obj0_image.save(os.path.join(grasp_obj0_rgb_path, IMAGE_FORMAT % i))
            if initial_grasp_obj1_image is not None:
                initial_grasp_obj1_image.save(os.path.join(grasp_obj1_rgb_path, IMAGE_FORMAT % i))

        # Clear perception data after saving
        obs.perception_data.clear()

    # Save the low-dimension data (with cleared perception)
    with open(os.path.join(example_path, LOW_DIM_PICKLE), 'wb') as f:
        pickle.dump(demo, f)

    with open(os.path.join(example_path, VARIATION_NUMBER), 'wb') as f:
        pickle.dump(variation, f)


# -------------------------------------------------------------------
# 7. Plotting Functions
# -------------------------------------------------------------------
def plot_pose_trajectories0(demo, save_path):
    """
    Plot the GT and FP trajectories in 3D with matplotlib. (Obj0)
    """
    
    # --- 1. Extract data ---
    gt_poses = []
    fp_poses = []
    
    for obs in demo:
        # GT pose (must always exist)
        if 'grasp_obj0_anchor_world' in obs.misc:
            gt_poses.append(obs.misc['grasp_obj0_anchor_world'])
            
        # FP pose (may be None)
        fp_poses.append(obs.misc.get('fp_grasp_anchor_obj0_pose', None))

    # --- 2. Create the 3D plot ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # --- 3. Plot position trajectories (lines) ---
    
    # GT (red line)
    gt_xyz = np.array([p[:3] for p in gt_poses])
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], 
            label='GT (World)', color='red', marker='o', markersize=2, linestyle='-')
    if len(gt_xyz) > 0:
        ax.scatter(gt_xyz[0, 0], gt_xyz[0, 1], gt_xyz[0, 2], 
                   color='red', s=100, marker='s', label='GT Start') # start point

    # FP (blue line)
    # FP may be None, so keep only the frames that have a pose
    fp_valid_poses = [p for p in fp_poses if p is not None]
    if len(fp_valid_poses) > 0:
        fp_xyz = np.array([p[:3] for p in fp_valid_poses])
        ax.plot(fp_xyz[:, 0], fp_xyz[:, 1], fp_xyz[:, 2], 
                label='FP (Camera Anchor)', color='blue', marker='x', markersize=2, linestyle='--')
        ax.scatter(fp_xyz[0, 0], fp_xyz[0, 1], fp_xyz[0, 2], 
                   color='blue', s=100, marker='s', label='FP Start') # start point

    # --- 4. Plot orientations (coordinate frames) ---
    plot_every_n_frames = max(1, len(demo) // 10) 

    def plot_axes(ax, pose, length=0.05):
        pos = pose[:3]
        rot = R.from_quat(pose[3:]).as_matrix() # [x, y, z, w]
        
        # axis vectors
        x_axis = rot[:, 0] * length
        y_axis = rot[:, 1] * length
        z_axis = rot[:, 2] * length
        
        # X-axis (red)
        ax.quiver(pos[0], pos[1], pos[2], x_axis[0], x_axis[1], x_axis[2], color='red', alpha=0.5)
        # Y-axis (green)
        ax.quiver(pos[0], pos[1], pos[2], y_axis[0], y_axis[1], y_axis[2], color='green', alpha=0.5)
        # Z-axis (blue)
        ax.quiver(pos[0], pos[1], pos[2], z_axis[0], z_axis[1], z_axis[2], color='blue', alpha=0.5)

    for i in range(0, len(demo), plot_every_n_frames):
        # GT axes
        plot_axes(ax, gt_poses[i], length=0.05)
        
        # FP axes
        if fp_poses[i] is not None:
            # Draw the FP axes slightly shorter (0.04) so they stay visible when overlapping
            plot_axes(ax, fp_poses[i], length=0.04) 

    # --- 5. Configure and save the plot ---
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Obj0 Trajectory (GT vs FP) - {os.path.basename(save_path)}')
    ax.legend()
    ax.axis('equal') # equal axis scale
    
    save_file = os.path.join(save_path, 'trajectory_debug0.png')
    plt.savefig(save_file)
    plt.close(fig) # free memory
    logging.info(f"Trajectory debug plot 0 saved to: {save_file}")

def plot_pose_trajectories1(demo, save_path):
    """
    Plot the GT and FP trajectories in 3D with matplotlib. (Obj1)
    """
    
    # --- 1. Extract data ---
    gt_poses = []
    fp_poses = []
    
    for obs in demo:
        # GT pose (must always exist)
        if 'grasp_obj1_anchor_world' in obs.misc:
            gt_poses.append(obs.misc['grasp_obj1_anchor_world'])
            
        # FP pose (may be None)
        fp_poses.append(obs.misc.get('fp_grasp_anchor_obj1_pose', None))

    # --- 2. Create the 3D plot ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # --- 3. Plot position trajectories (lines) ---
    
    # GT (red line)
    gt_xyz = np.array([p[:3] for p in gt_poses])
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], 
            label='GT (World)', color='red', marker='o', markersize=2, linestyle='-')
    if len(gt_xyz) > 0:
        ax.scatter(gt_xyz[0, 0], gt_xyz[0, 1], gt_xyz[0, 2], 
                   color='red', s=100, marker='s', label='GT Start') # start point

    # FP (blue line)
    # FP may be None, so keep only the frames that have a pose
    fp_valid_poses = [p for p in fp_poses if p is not None]
    if len(fp_valid_poses) > 0:
        fp_xyz = np.array([p[:3] for p in fp_valid_poses])
        ax.plot(fp_xyz[:, 0], fp_xyz[:, 1], fp_xyz[:, 2], 
                label='FP (Camera Anchor)', color='blue', marker='x', markersize=2, linestyle='--')
        ax.scatter(fp_xyz[0, 0], fp_xyz[0, 1], fp_xyz[0, 2], 
                   color='blue', s=100, marker='s', label='FP Start') # start point

    # --- 4. Plot orientations (coordinate frames) ---
    plot_every_n_frames = max(1, len(demo) // 10) 

    def plot_axes(ax, pose, length=0.05):
        pos = pose[:3]
        rot = R.from_quat(pose[3:]).as_matrix() # [x, y, z, w]
        
        # axis vectors
        x_axis = rot[:, 0] * length
        y_axis = rot[:, 1] * length
        z_axis = rot[:, 2] * length
        
        # X-axis (red)
        ax.quiver(pos[0], pos[1], pos[2], x_axis[0], x_axis[1], x_axis[2], color='red', alpha=0.5)
        # Y-axis (green)
        ax.quiver(pos[0], pos[1], pos[2], y_axis[0], y_axis[1], y_axis[2], color='green', alpha=0.5)
        # Z-axis (blue)
        ax.quiver(pos[0], pos[1], pos[2], z_axis[0], z_axis[1], z_axis[2], color='blue', alpha=0.5)

    for i in range(0, len(demo), plot_every_n_frames):
        # GT axes
        plot_axes(ax, gt_poses[i], length=0.05)
        
        # FP axes
        if fp_poses[i] is not None:
            # Draw the FP axes slightly shorter (0.04) so they stay visible when overlapping
            plot_axes(ax, fp_poses[i], length=0.04) 

    # --- 5. Configure and save the plot ---
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Obj1 Trajectory (GT vs FP) - {os.path.basename(save_path)}')
    ax.legend()
    ax.axis('equal') # equal axis scale
    
    save_file = os.path.join(save_path, 'trajectory_debug1.png')
    plt.savefig(save_file)
    plt.close(fig) # free memory
    logging.info(f"Trajectory debug plot 1 saved to: {save_file}")

def plot_pose_trajectories_combined(demo, save_path):
    """
    Plot the GT/FP trajectories of obj0 and obj1 together
    in a single 3D plot with matplotlib.
    """
    
    # --- 1. Extract data (both Obj0 and Obj1) ---
    gt_poses_obj0, fp_poses_obj0 = [], []
    gt_poses_obj1, fp_poses_obj1 = [], []
    
    for obs in demo:
        # --- Obj0 data ---
        if 'grasp_obj0_anchor_world' in obs.misc:
            gt_poses_obj0.append(obs.misc['grasp_obj0_anchor_world'])
        fp_poses_obj0.append(obs.misc.get('fp_grasp_anchor_obj0_pose', None))
        
        # --- Obj1 data ---
        if 'grasp_obj1_anchor_world' in obs.misc:
            gt_poses_obj1.append(obs.misc['grasp_obj1_anchor_world'])
        fp_poses_obj1.append(obs.misc.get('fp_grasp_anchor_obj1_pose', None))

    # --- 2. Create the 3D plot ---
    fig = plt.figure(figsize=(12, 10)) # slightly larger canvas since two objects are drawn
    ax = fig.add_subplot(111, projection='3d')

    # --- 3. Plot position trajectories ---
    
    # === Obj0 (red/blue) ===
    # Obj0 GT (red line)
    gt_xyz_0 = np.array([p[:3] for p in gt_poses_obj0])
    ax.plot(gt_xyz_0[:, 0], gt_xyz_0[:, 1], gt_xyz_0[:, 2], 
            label='GT Obj0', color='red', marker='o', markersize=2, linestyle='-')
    if len(gt_xyz_0) > 0:
        ax.scatter(gt_xyz_0[0, 0], gt_xyz_0[0, 1], gt_xyz_0[0, 2], 
                   color='red', s=100, marker='s')

    # Obj0 FP (blue line)
    fp_valid_poses_0 = [p for p in fp_poses_obj0 if p is not None]
    if len(fp_valid_poses_0) > 0:
        fp_xyz_0 = np.array([p[:3] for p in fp_valid_poses_0])
        ax.plot(fp_xyz_0[:, 0], fp_xyz_0[:, 1], fp_xyz_0[:, 2], 
                label='FP Obj0', color='blue', marker='x', markersize=2, linestyle='--')
        ax.scatter(fp_xyz_0[0, 0], fp_xyz_0[0, 1], fp_xyz_0[0, 2], 
                   color='blue', s=100, marker='s')

    # === Obj1 (magenta/cyan) ===
    # Obj1 GT (magenta line)
    gt_xyz_1 = np.array([p[:3] for p in gt_poses_obj1])
    ax.plot(gt_xyz_1[:, 0], gt_xyz_1[:, 1], gt_xyz_1[:, 2], 
            label='GT Obj1', color='magenta', marker='o', markersize=2, linestyle='-')
    if len(gt_xyz_1) > 0:
        ax.scatter(gt_xyz_1[0, 0], gt_xyz_1[0, 1], gt_xyz_1[0, 2], 
                   color='magenta', s=100, marker='s')

    # Obj1 FP (cyan line)
    fp_valid_poses_1 = [p for p in fp_poses_obj1 if p is not None]
    if len(fp_valid_poses_1) > 0:
        fp_xyz_1 = np.array([p[:3] for p in fp_valid_poses_1])
        ax.plot(fp_xyz_1[:, 0], fp_xyz_1[:, 1], fp_xyz_1[:, 2], 
                label='FP Obj1', color='cyan', marker='x', markersize=2, linestyle='--')
        ax.scatter(fp_xyz_1[0, 0], fp_xyz_1[0, 1], fp_xyz_1[0, 2], 
                   color='cyan', s=100, marker='s')

    # --- 4. Plot orientations (coordinate frames) ---
    plot_every_n_frames = max(1, len(demo) // 10) 

    def plot_axes(ax, pose, length=0.05):
        pos = pose[:3]
        rot = R.from_quat(pose[3:]).as_matrix() # [x, y, z, w]
        
        # X-axis (red)
        x_axis = rot[:, 0] * length
        ax.quiver(pos[0], pos[1], pos[2], x_axis[0], x_axis[1], x_axis[2], color='red', alpha=0.5)
        # Y-axis (green)
        y_axis = rot[:, 1] * length
        ax.quiver(pos[0], pos[1], pos[2], y_axis[0], y_axis[1], y_axis[2], color='green', alpha=0.5)
        # Z-axis (blue)
        z_axis = rot[:, 2] * length
        ax.quiver(pos[0], pos[1], pos[2], z_axis[0], z_axis[1], z_axis[2], color='blue', alpha=0.5)

    for i in range(0, len(demo), plot_every_n_frames):
        # --- Obj0 axes ---
        plot_axes(ax, gt_poses_obj0[i], length=0.05)
        if fp_poses_obj0[i] is not None:
            plot_axes(ax, fp_poses_obj0[i], length=0.04) # FP slightly shorter

        # --- Obj1 axes ---
        plot_axes(ax, gt_poses_obj1[i], length=0.05)
        if fp_poses_obj1[i] is not None:
            plot_axes(ax, fp_poses_obj1[i], length=0.04) # FP slightly shorter

    # --- 5. Configure and save the plot ---
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Combined Trajectory (GT vs FP) - {os.path.basename(save_path)}')
    ax.legend()
    ax.axis('equal') # equal axis scale
    
    save_file = os.path.join(save_path, 'trajectory_debug_combined.png')
    plt.savefig(save_file)
    plt.close(fig) # free memory
    logging.info(f"Combined trajectory debug plot saved to: {save_file}")
    
# -------------------------------------------------------------------
# 8. Main Worker Function (Combined Logic)
# -------------------------------------------------------------------

def run_task_and_collect_zarr(task_name, headless, save_path, split, episodes_per_task, image_size, renderer, pose_estimation_wrapper=None, use_fp_in_collect=False):
    """
    Generates demos for a single task, saves images, and collects
    state/action data for Zarr.
    This function is run serially (no multiprocessing).
    """

    # Setup logging for this task
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])
    logging.root.name = task_name
    
    logging.info(f"Collecting data for task: {task_name}")

    # Initialize the Zarr data dictionary for this task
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

    # 1. Configure Observations
    obs_config = ObservationConfig()
    obs_config.set_all(True)
    
    # Set image size for all cameras
    cam_config_params = {"image_size": image_size}
    obs_config.right_shoulder_camera = CameraConfig(**cam_config_params)
    obs_config.left_shoulder_camera = CameraConfig(**cam_config_params)
    obs_config.overhead_camera = CameraConfig(**cam_config_params)
    obs_config.wrist_left_camera = CameraConfig(**cam_config_params)
    obs_config.wrist_right_camera = CameraConfig(**cam_config_params)
    obs_config.front_camera = CameraConfig(**cam_config_params)

    # Store depth as 0 - 1
    obs_config.right_shoulder_camera.depth_in_meters = False
    obs_config.left_shoulder_camera.depth_in_meters = False
    obs_config.overhead_camera.depth_in_meters = False
    obs_config.wrist_left_camera.depth_in_meters = False
    obs_config.wrist_right_camera.depth_in_meters = False
    obs_config.front_camera.depth_in_meters = False

    # Save masks as rgb encodings
    obs_config.left_shoulder_camera.masks_as_one_channel = False
    obs_config.right_shoulder_camera.masks_as_one_channel = False
    obs_config.overhead_camera.masks_as_one_channel = False
    obs_config.wrist_left_camera.masks_as_one_channel = False
    obs_config.wrist_right_camera.masks_as_one_channel = False
    obs_config.front_camera.masks_as_one_channel = False

    if renderer == 'opengl':
        render_mode = RenderMode.OPENGL
        obs_config.right_shoulder_camera.render_mode = render_mode
        obs_config.left_shoulder_camera.render_mode = render_mode
        obs_config.overhead_camera.render_mode = render_mode
        obs_config.wrist_left_camera.render_mode = render_mode
        obs_config.wrist_right_camera.render_mode = render_mode
        obs_config.front_camera.render_mode = render_mode

    # 2. Launch Environment
    rlbench_env = MyEnvironmentPeract(
        action_mode=BimanualMoveArmThenGripper(BimanualJointVelocity(), BimanualDiscrete()),
        obs_config=obs_config,
        pose_estimation_wrapper=pose_estimation_wrapper,
        headless=headless,
    )
    rlbench_env.launch()

    # Get the task
    task_class = task_file_to_task_class(task_name, bimanual=True)
    task_env = rlbench_env.get_task(task_class)
    
    possible_variations = task_env.variation_count()
    logging.info(f"Task has {possible_variations} possible variations")

    # 3. Setup Paths
    variation_path = os.path.join(save_path, split, task_env.get_name(), VARIATIONS_ALL_FOLDER)
    check_and_make(variation_path)
    
    # Save all variation descriptions
    var_desc_dict = {}
    for var in range(possible_variations):
        task_env.set_variation(var)
        descriptions, _ = task_env.reset()
        var_desc_dict[var] = descriptions
        
    with open(os.path.join(variation_path, "all_variation_descriptions.pkl"), 'wb') as f:
        pickle.dump(var_desc_dict, f)

    episodes_path = os.path.join(variation_path, EPISODES_FOLDER)
    check_and_make(episodes_path)

    # 4. Resume Logic
    start_ex_idx = 0
    while True:
        episode_path_to_check = os.path.join(episodes_path, EPISODE_FOLDER % start_ex_idx)
        # Check for the *last* file saved in the loop (descriptions pickle)
        descriptions_file = os.path.join(episode_path_to_check, VARIATION_DESCRIPTIONS)
        
        if not os.path.exists(descriptions_file):
            break
        start_ex_idx += 1
    
    if start_ex_idx > 0:
        logging.info(f"Found {start_ex_idx} existing completed episodes. Resuming from episode {start_ex_idx}.")
    
    if start_ex_idx >= episodes_per_task:
        logging.warning(f"Task {task_name} already has {start_ex_idx} episodes. Skipping.")
        rlbench_env.shutdown()
        return cur_data_dict

    # 5. Generation and Collection Loop
    for ex_idx in range(start_ex_idx, episodes_per_task):
        attempts = 10
        while attempts > 0:
            try:
                # A. GENERATE DEMO
                if rlbench_env._scene.pose_estimation_wrapper is not None:
                    logging.info(f"Force-resetting estimator cache for episode {ex_idx}.")
                    if hasattr(rlbench_env._scene, '_estimator0') and rlbench_env._scene._estimator0 is not None:
                        rlbench_env._scene._estimator0.pose_last = None
                    if hasattr(rlbench_env._scene, '_estimator1') and rlbench_env._scene._estimator1 is not None:
                        rlbench_env._scene._estimator1.pose_last = None

                episode_seed = (os.getpid() + ex_idx + int(np.datetime64('now').astype(int) / 1000)) % (2**32 - 1)
                np.random.seed(episode_seed)

                initial_random_state = np.random.get_state()

                variation = np.random.randint(possible_variations)
                task_env.set_variation(variation)
                descriptions, obs = task_env.reset()
                logging.info(f"// Task: {task_name} Variation {variation} Demo {ex_idx}")

                # B. Get initial cropped images
                initial_grasp_obj0_image = None
                initial_grasp_obj1_image = None
                if 'grasp_obj0_handle' in obs.misc:
                    initial_grasp_obj0_image = crop_from_best_view(obs, obs.misc['visual_obj0_handle'])
                if 'grasp_obj1_handle' in obs.misc:
                    initial_grasp_obj1_image = crop_from_best_view(obs, obs.misc['visual_obj1_handle'])

                # C. Get the live demo (This runs the simulation)
                demo, = task_env.get_demos(amount=1, live_demos=True)
                print()
            except (BoundaryError, WaypointError, InvalidActionError, TaskEnvironmentError, DemoError, Exception) as e:
                logging.warning(f"Exception during demo generation: {e}")
                traceback.print_exc()

                attempts -= 1
                if attempts > 0:
                    continue
                logging.error(f"Failed collecting demo {ex_idx} for {task_name} after 10 attempts. Skipping episode.")
                break # Break from 'while attempts'

            # If demo generation was successful:
            try:
                episode_path = os.path.join(episodes_path, EPISODE_FOLDER % ex_idx)
                demo.random_seed = initial_random_state
                
                # D. Save Images and low_dim.pickle
                save_demo(demo, episode_path, variation, initial_grasp_obj0_image, initial_grasp_obj1_image)

                # E. Plot trajectories
                if use_fp_in_collect:
                    try:
                        plot_pose_trajectories0(demo, episode_path)
                        plot_pose_trajectories1(demo, episode_path)
                        plot_pose_trajectories_combined(demo, episode_path)
                    except Exception as e:
                        logging.warning(f"Failed to plot trajectory: {e}")

                else:
                    logging.info("Skipping trajectory plotting (FP_USE_IN_COLLECT is False)")

                # G. Extract data for Zarr
                poses_dict = {
                    "grasp_anchor_obj0_pose": [],
                    "grasp_anchor_obj1_pose": [],
                    "grasp_obj0_pose_relative_to_grasp_obj1": [],
                    "grasp_obj1_pose_relative_to_grasp_obj0": [],
                    "original_demo_index": [],
                }
                
                count = 0
                for idx, obs in enumerate(demo):
                    is_both_grasping = (obs.left.gripper_open == 0 and obs.right.gripper_open == 0)
                        
                    # Record only the frames in which both grippers are closed
                    if is_both_grasping:
                        poses_dict["grasp_anchor_obj0_pose"].append(obs.misc["grasp_obj0_anchor_world"])
                        poses_dict["grasp_anchor_obj1_pose"].append(obs.misc["grasp_obj1_anchor_world"])
                        poses_dict["grasp_obj0_pose_relative_to_grasp_obj1"].append(obs.misc["obj0_pose_relative_to_obj1"])
                        poses_dict["grasp_obj1_pose_relative_to_grasp_obj0"].append(obs.misc["obj1_pose_relative_to_obj0"])
                        poses_dict["original_demo_index"].append(idx)
                            
                        # count only the frames that were recorded
                        count += 1
                
                if (len(poses_dict["grasp_anchor_obj0_pose"]) + len(poses_dict["grasp_anchor_obj1_pose"])) <= 0:
                    logging.warning(f"Skip episode {ex_idx}. Gripper was always open.")
                    break # Break from 'while attempts'

                # H. Process poses into state-action pairs
                arrays_sub_dict_list, total_count_sub_list = collect_narr_function([poses_dict], [episode_path])
                assert len(arrays_sub_dict_list) == len(total_count_sub_list) == 1
                
                for arrays_sub_dict, total_count_sub in zip(arrays_sub_dict_list, total_count_sub_list):
                    cur_data_dict["total_count"] += total_count_sub
                    cur_data_dict["episode_ends_arrays"].append(copy.deepcopy(cur_data_dict["total_count"]))
                    
                    cur_data_dict["obj0_state_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj0_to_obj1_state"]))
                    cur_data_dict["obj0_state_in_anchor_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj0_state_in_anchor"]))
                    cur_data_dict["obj0_state_next_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj0_to_obj1_state_next"]))
                    cur_data_dict["obj0_state_next_in_anchor_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj0_state_next_in_anchor"]))
                    
                    cur_data_dict["obj1_state_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj1_to_obj0_state"]))
                    cur_data_dict["obj1_state_in_anchor_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj1_state_in_anchor"]))
                    cur_data_dict["obj1_state_next_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj1_to_obj0_state_next"]))
                    cur_data_dict["obj1_state_next_in_anchor_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj1_state_next_in_anchor"]))
                    
                    cur_data_dict["obj0_anchor_action_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj0_anchor_action"]))
                    cur_data_dict["obj1_anchor_action_arrays"].extend(copy.deepcopy(arrays_sub_dict["obj1_anchor_action"]))
                    
                    cur_data_dict["progress_arrays"].extend(copy.deepcopy(arrays_sub_dict["progress"]))
                    cur_data_dict["progress_binary_arrays"].extend(copy.deepcopy(arrays_sub_dict["progress_binary"]))
                    cur_data_dict["variation_arrays"].extend(np.full((len(arrays_sub_dict["obj0_anchor_action"]), 1), fill_value=variation))
                
                logging.info(f"Collected {total_count_sub} state-action pairs for Zarr.")

                # I. Save variation descriptions (final step)
                with open(os.path.join(episode_path, VARIATION_DESCRIPTIONS), 'wb') as f:
                    pickle.dump(descriptions, f)
                
                break # Success, break from 'while attempts'

            except Exception as e:
                logging.error(f"Error processing demo {ex_idx}: {e}")
                traceback.print_exc()
                break # Break from 'while attempts', skip this episode
    
    rlbench_env.shutdown()
    logging.info(f"Finished processing task {task_name}.")
    return cur_data_dict


# -------------------------------------------------------------------
# 9. Get Tasks Function
# -------------------------------------------------------------------
def get_bimanual_tasks():
    tasks = [t.replace('.py', '') for t in
             os.listdir(BIMANUAL_TASKS_PATH) if t != '__init__.py' and t.endswith('.py')]
    return sorted(tasks)

# -------------------------------------------------------------------
# 10. Main Function (Combined) - Modified for Multiple Tasks
# -------------------------------------------------------------------
@click.command()
# Paths
@filepath_option("--save_path", default="/data/DOLBi", help="Where to save the demos.")
@click.option("--split", default='val', type=click.Choice(['train', 'val', 'test']), required=True, help="Split (train/val/test).")
# Task/Episode Config
# multiple=True allows selecting several tasks (e.g. --task open_drawer --task close_jar)
@choice_option('--task', type=click.Choice(get_bimanual_tasks()), multiple=True, required=True, help='The tasks to collect.') 
@click.option("--episodes_per_task", default=25, help="The number of episodes to collect per task.")
# Sim Config
@click.option("--headless/--no-headless", default=True, is_flag=True, help='Hide the simulator window.')
@choice_option('--image-size', type=click.Choice(["256x256", "512x512", "640x480"]), default="512x512", help='Select the image size (width, height)')
@click.option('--renderer', type=click.Choice(['opengl', 'opengl3']), default='opengl3', help='The renderer to use.')
# FoundationPose Config
@click.option('--use_fp_in_collect', is_flag=True, default=False, help='Whether to use FoundationPose during data collection.')
@click.option('--fp_mesh_dir', default=DEFAULT_MESH_DIR, help='Directory for FoundationPose meshes.')
def main(save_path, split, task, episodes_per_task, headless, image_size, renderer, use_fp_in_collect, fp_mesh_dir):
    
    # task is a tuple, e.g. ('task_1', 'task_2')
    tasks = task 

    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])
    np.random.seed(None)

    logging.info(f"Selected tasks to process: {tasks}")
    logging.info(f"Saving to: {save_path}")
    logging.info(f"Split: {split}, Episodes: {episodes_per_task}, Image Size: {image_size}")

    # Parse image size
    image_size_list = list(map(int, image_size.split("x")))

    # Create save path
    os.makedirs(save_path, exist_ok=True)

    # -------------------------------------------------------------------
    # Loop over selected tasks
    # -------------------------------------------------------------------
    for current_task in tasks:
        logging.info("=" * 60)
        logging.info(f"Starting processing for task: {current_task}")
        logging.info("=" * 60)

        # 1. Initialize FoundationPose Wrapper (Per Task)
        # The mesh path differs per task, so the wrapper is initialized inside the loop.
        pose_estimation_wrapper = None
        if use_fp_in_collect:
            try:
                from foundation_pose.wrapper import FoundationPoseWrapper
                fp_debug_dir = "data/debug/fp_collect"
                # per-task mesh directory
                full_mesh_dir = os.path.join(fp_mesh_dir, current_task)
                
                logging.info(f"Initializing FoundationPose for {current_task} from: {full_mesh_dir}")
                pose_estimation_wrapper = FoundationPoseWrapper(mesh_dir=full_mesh_dir, debug_dir=fp_debug_dir)
            except ImportError:
                logging.error("FoundationPose not installed or wrapper not found. Set --use_fp_in_collect=False")
                sys.exit(1)
            except Exception as e:
                logging.error(f"Failed to initialize FoundationPose for {current_task}: {e}")
                # Abort rather than skip the task when FP initialization fails.
                sys.exit(1)

        # 2. Run the collection function for the current task
        try:
            task_zarr_data = run_task_and_collect_zarr(
                task_name=current_task,
                headless=headless,
                save_path=save_path,
                split=split,
                episodes_per_task=episodes_per_task,
                image_size=image_size_list,
                renderer=renderer,
                pose_estimation_wrapper=pose_estimation_wrapper,
                use_fp_in_collect=use_fp_in_collect
            )

            # 3. Save the collected data to Zarr (Per Task)
            if task_zarr_data["total_count"] > 0:
                logging.info(f"Saving Zarr data for task {current_task}...")
                save_dir = os.path.join(save_path, split, current_task, VARIATIONS_ALL_FOLDER, "zarr")
                
                save_zarr(
                    save_dir,
                    task_zarr_data["obj0_state_arrays"],
                    task_zarr_data["obj0_state_in_anchor_arrays"],
                    task_zarr_data["obj0_state_next_arrays"],
                    task_zarr_data["obj0_state_next_in_anchor_arrays"],
                    task_zarr_data["obj1_state_arrays"],
                    task_zarr_data["obj1_state_in_anchor_arrays"],
                    task_zarr_data["obj1_state_next_arrays"],
                    task_zarr_data["obj1_state_next_in_anchor_arrays"],
                    task_zarr_data["obj0_anchor_action_arrays"],
                    task_zarr_data["obj1_anchor_action_arrays"],
                    task_zarr_data["progress_arrays"],
                    task_zarr_data["progress_binary_arrays"],
                    task_zarr_data["variation_arrays"],
                    task_zarr_data["episode_ends_arrays"],
                )
                logging.info(f"Zarr data saved to: {save_dir}")
            else:
                logging.warning(f"No Zarr data collected for task {current_task}. Skipping Zarr save.")
        
        except Exception as e:
            logging.error(f"An unexpected error occurred while processing task {current_task}: {e}")
            traceback.print_exc()
            logging.warning(f"Skipping {current_task} and moving to the next task...")
            continue # move on to the next task

    logging.info("All requested tasks processed!")


if __name__ == '__main__':
    main()