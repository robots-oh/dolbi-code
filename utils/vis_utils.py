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

import torch
import numpy as np
from utils.pose_utils import calculate_goal_pose




import trimesh
from foundation_pose.Utils import draw_posed_3d_box, draw_xyz_axis

def get_vis_pose(pose, color, K, mesh):
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

    center_pose = pose @ np.linalg.inv(to_origin)

    vis = draw_posed_3d_box(K, img=color, ob_in_cam=center_pose, bbox=bbox)
    vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=K, thickness=3, transparency=0, is_input_rgb=True)
    return vis