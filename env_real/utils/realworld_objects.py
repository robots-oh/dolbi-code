# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Modified for DOLBi (bimanual manipulation).
real_task_object_dict = {
    "put_bottle_in_mug": {
        "grasp_object0_name": "bottle",
        "grasp_object0_prompt": ["mustard bottle"],
        "grasp_object1_name": "white_mug",
        "grasp_object1_prompt": ["white mug"],
    },
    "put_cube_in_pot": {
        "grasp_object0_name": "cube",
        "grasp_object0_prompt": ["colorful cube"],
        "grasp_object1_name": "pot",
        "grasp_object1_prompt": ["blue pot"],
    },
    "put_on_the_pot_lid":{
        "grasp_object0_name": "pot",
        "grasp_object0_prompt": ["pot"],
        "grasp_object1_name": "lid",
        "grasp_object1_prompt": ["lid"],
    },
    "wipe_dish_with_truck":{
        "grasp_object0_name": "dish",
        "grasp_object0_prompt": ["dish"],
        "grasp_object1_name": "trucktoy",
        "grasp_object1_prompt": ["truck_toy"],
    },
    "put_truck_toy_in_basket":{
        "grasp_object1_name": "trucktoy",
        "grasp_object1_prompt": ["truck toy"],
        "grasp_object0_name": "basket",
        "grasp_object0_prompt": ["wooden basket with ribbon", "wooden basket"],  # "wooden basket": for SAM3
    },
    "wipe_dish_with_sponge": {
        "grasp_object1_name": "dish",
        "grasp_object1_prompt": ["character plate", "plate with cartoon character", "plate"],  # last two: for SAM3
        "grasp_object0_name": "sponge",
        "grasp_object0_prompt": ["sponge"],
    },
    "pour_water_to_cup": {
        "grasp_object1_name": "pitcher",
        "grasp_object1_prompt": ["tall green water pitcher"],
        "grasp_object0_name": "cup",
        "grasp_object0_prompt": ["cute green cup with eyes"],
    },
    "cheers": {
        "grasp_object1_name": "purple_cup",
        "grasp_object1_prompt": ["purple cup"],
        "grasp_object0_name": "green_cup",
        "grasp_object0_prompt": ["green cup"],
    }
}