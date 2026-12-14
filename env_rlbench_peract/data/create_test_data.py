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
import logging
import sys
import numpy as np
import pickle
import traceback
import copy
from PIL import Image

# -------------------------------------------------------------------
# 1. RLBench/PyRep Imports
# -------------------------------------------------------------------
from pyrep.const import RenderMode
from rlbench import ObservationConfig
from rlbench.observation_config import CameraConfig
from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
from rlbench.action_modes.arm_action_modes import BimanualJointVelocity
from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.backend.task import BIMANUAL_TASKS_PATH
from rlbench.backend.const import *

# Official RLBench Demo class
from rlbench.demo import Demo 

# -------------------------------------------------------------------
# 2. CLI Imports
# -------------------------------------------------------------------
import rich_click as click
from rich.logging import RichHandler
from click_prompt import choice_option
from click_prompt import filepath_option

IMAGE_FORMAT = '%d.png'

# -------------------------------------------------------------------
# 3. Project Imports
# -------------------------------------------------------------------
try:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from env_rlbench_peract.utils.rlbench_utils import MyEnvironmentPeract
except ImportError as e:
    logging.error(f"Import Error: {e}")
    sys.exit(1)

# -------------------------------------------------------------------
# 4. Debug Helper Functions
# -------------------------------------------------------------------
def check_and_make(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def rgb_handles_to_mask(rgb_coded_handles):
    int_handles = np.round(rgb_coded_handles * 255).astype(np.int32)
    return (int_handles[:, :, 0] +
            int_handles[:, :, 1] * 256 +
            int_handles[:, :, 2] * 256 * 256)

def crop_object_from_image(rgb_image, target_mask, output_size=(512, 512), padding=10):
    if target_mask.dtype == bool:
        target_mask = target_mask.astype(np.uint8) * 255
    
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

def crop_from_front_view_debug(obs, obj_handle, name="obj"):
    TARGET_CAM = 'front' 
    
    if obj_handle is None:
        print(f"!!! [{name}] FAIL: Handle is None.")
        return None
    
    print(f"--- Checking Visibility for [{name}] (Handle ID: {obj_handle}) in FRONT camera ---")
    
    mask_image_float = obs.perception_data.get(f'{TARGET_CAM}_mask')
    if mask_image_float is None:
        print(f"!!! [{name}] FAIL: No front_mask found in observations.")
        return None
    
    id_map = rgb_handles_to_mask(mask_image_float)
    binary_mask = (id_map == obj_handle)
    pixel_count = np.sum(binary_mask)
    
    if pixel_count > 0:
        print(f"    [CAM] {TARGET_CAM:<15}: Found {pixel_count} pixels. (Success)")
        rgb_image = obs.perception_data.get(f'{TARGET_CAM}_rgb')
        if rgb_image is None:
             print(f"!!! [{name}] FAIL: Mask found but RGB image is None.")
             return None
        target_mask_uint8 = binary_mask.astype(np.uint8) * 255
        return crop_object_from_image(rgb_image, target_mask_uint8)
    else:
        print(f"!!! [{name}] FAIL: Object not visible in FRONT camera (0 pixels).")
        return None

def get_flexible_handle(misc, obj_idx):
    keys_to_try = [
        f'visual_obj{obj_idx}_handle',
        f'grasp_obj{obj_idx}_handle',
        f'obj{obj_idx}_handle'
    ]
    for key in keys_to_try:
        if key in misc:
            print(f"    [Handle Search] Found key '{key}' -> ID: {misc[key]}")
            return misc[key]
    print(f"!!! [Handle Search] FAIL: Could not find any handle for obj{obj_idx} in obs.misc")
    return None

# -------------------------------------------------------------------
# 5. Save Function
# -------------------------------------------------------------------
def save_initial_spawn_with_crops(obs, initial_random_seed, example_path, variation, obj0_img, obj1_img):
    check_and_make(example_path)

    if obj0_img is not None:
        path = os.path.join(example_path, 'grasp_obj0_rgb') 
        check_and_make(path)
        save_file = os.path.join(path, IMAGE_FORMAT % 0)
        obj0_img.save(save_file)
        print(f"    -> Saved Obj0 image to: {save_file}")
    else:
        print(f"    -> Skipping Obj0 save (Not visible in Front)")

    if obj1_img is not None:
        path = os.path.join(example_path, 'grasp_obj1_rgb')
        check_and_make(path)
        save_file = os.path.join(path, IMAGE_FORMAT % 0)
        obj1_img.save(save_file)
        print(f"    -> Saved Obj1 image to: {save_file}")

    obs.perception_data.clear()
    
    demo_data = Demo([obs], initial_random_seed)
    
    with open(os.path.join(example_path, LOW_DIM_PICKLE), 'wb') as f:
        pickle.dump(demo_data, f)
    with open(os.path.join(example_path, VARIATION_NUMBER), 'wb') as f:
        pickle.dump(variation, f)

# -------------------------------------------------------------------
# 6. Main Worker (skips existing episodes)
# -------------------------------------------------------------------
def run_spawn_and_crop(task_name, headless, save_path, split, episodes_per_task, renderer, image_size):
    
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])
    logging.root.name = task_name
    
    logging.info(f"Generating DATA (Front Cam Crop -> Grasp Folder) for: {task_name}")

    obs_config = ObservationConfig()
    obs_config.set_all(True)
    
    cam_config_base = {"image_size": image_size, "masks_as_one_channel": False}
    
    obs_config.right_shoulder_camera = CameraConfig(**cam_config_base)
    obs_config.left_shoulder_camera = CameraConfig(**cam_config_base)
    obs_config.overhead_camera = CameraConfig(**cam_config_base)
    obs_config.wrist_left_camera = CameraConfig(**cam_config_base)
    obs_config.wrist_right_camera = CameraConfig(**cam_config_base)
    obs_config.front_camera = CameraConfig(**cam_config_base)

    if renderer == 'opengl':
        render_mode = RenderMode.OPENGL
        for cam in [obs_config.left_shoulder_camera, obs_config.right_shoulder_camera, 
                    obs_config.overhead_camera, obs_config.wrist_left_camera, 
                    obs_config.wrist_right_camera, obs_config.front_camera]:
            cam.render_mode = render_mode

    rlbench_env = MyEnvironmentPeract(
        action_mode=BimanualMoveArmThenGripper(BimanualJointVelocity(), BimanualDiscrete()),
        obs_config=obs_config,
        pose_estimation_wrapper=None,
        headless=headless,
    )
    rlbench_env.launch()

    task_class = task_file_to_task_class(task_name, bimanual=True)
    task_env = rlbench_env.get_task(task_class)
    possible_variations = task_env.variation_count()

    variation_path = os.path.join(save_path, split, task_env.get_name(), VARIATIONS_ALL_FOLDER)
    check_and_make(variation_path)
    episodes_path = os.path.join(variation_path, EPISODES_FOLDER)
    check_and_make(episodes_path)

    var_desc_dict = {}
    for var in range(possible_variations):
        task_env.set_variation(var)
        descriptions, _ = task_env.reset()
        var_desc_dict[var] = descriptions
    with open(os.path.join(variation_path, "all_variation_descriptions.pkl"), 'wb') as f:
        pickle.dump(var_desc_dict, f)

    logging.info(f"!!! Starting Generation: Checking {episodes_per_task} episodes. Skipping existing ones. !!!")
    
    start_ex_idx = 0 
    
    for ex_idx in range(start_ex_idx, episodes_per_task):
        # Compute the episode path first and skip it if it already exists
        episode_path = os.path.join(episodes_path, EPISODE_FOLDER % ex_idx)
        
        if os.path.exists(episode_path):
            logging.info(f"Episode {ex_idx} already exists at {episode_path}. Skipping...")
            continue

        try:
            print(f"\n=== Processing Episode {ex_idx} (New) ===")
            
            episode_seed = (os.getpid() + ex_idx + int(np.datetime64('now').astype(int) / 1000)) % (2**32 - 1)
            np.random.seed(episode_seed)
            initial_random_state = np.random.get_state()

            variation = np.random.randint(possible_variations)
            task_env.set_variation(variation)
            
            descriptions, obs = task_env.reset()
            
            handle0 = get_flexible_handle(obs.misc, 0)
            handle1 = get_flexible_handle(obs.misc, 1)

            img0 = crop_from_front_view_debug(obs, handle0, name="Obj0")
            img1 = crop_from_front_view_debug(obs, handle1, name="Obj1")

            save_initial_spawn_with_crops(obs, initial_random_state, episode_path, variation, img0, img1)
            
            with open(os.path.join(episode_path, VARIATION_DESCRIPTIONS), 'wb') as f:
                pickle.dump(descriptions, f)

        except Exception as e:
            logging.error(f"Error on episode {ex_idx}: {e}")
            traceback.print_exc()
            # A partially written episode folder is not removed here;
            # just move on to the next episode.
            continue
    
    rlbench_env.shutdown()
    logging.info("Done.")

# -------------------------------------------------------------------
# 7. CLI
# -------------------------------------------------------------------
def get_bimanual_tasks():
    tasks = [t.replace('.py', '') for t in
             os.listdir(BIMANUAL_TASKS_PATH) if t != '__init__.py' and t.endswith('.py')]
    return sorted(tasks)

@click.command()
@filepath_option("--save_path", default="/data/DOLBi", help="Where to save.")
@click.option("--split", default='test', type=click.Choice(['train', 'val', 'test']), required=True)
@choice_option('--task', type=click.Choice(get_bimanual_tasks()), multiple=True, required=True)
@click.option("--episodes_per_task", default=25)
@click.option("--headless/--no-headless", default=True, is_flag=True)
@click.option('--renderer', type=click.Choice(['opengl', 'opengl3']), default='opengl3')
@click.option('--image-size', default="256x256", help='Sim image size.')
def main(save_path, split, task, episodes_per_task, headless, renderer, image_size):
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])
    
    if "x" in image_size: image_size_list = list(map(int, image_size.split("x")))
    else: s = int(image_size); image_size_list = [s, s]

    # task is a tuple, so run the selected tasks one by one
    total_tasks = len(task)
    for i, selected_task in enumerate(task):
        logging.info(f"\n{'='*50}")
        logging.info(f"Processing Task [{i+1}/{total_tasks}]: {selected_task}")
        logging.info(f"{'='*50}\n")
        
        try:
            run_spawn_and_crop(
                task_name=selected_task,  # pass a single task name, not the tuple
                headless=headless,
                save_path=save_path,
                split=split,
                episodes_per_task=episodes_per_task,
                renderer=renderer,
                image_size=image_size_list
            )
        except Exception as e:
            logging.error(f"Failed to process task {selected_task}: {e}")
            traceback.print_exc()
            continue # move on to the next task even on error

if __name__ == '__main__':
    main()