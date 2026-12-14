from diffusion_policy_3d.dataset.rlbench_base_dataset import RLBenchBaseDataset, RLBenchDualBaseDataset, RealDualBaseDataset
from diffusion_policy_3d.common.pytorch_util import dict_apply
import os
import glob
from PIL import Image
import torch
import torchvision.transforms as T
from typing import Dict


class RLBenchDataset(RLBenchBaseDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


        # Collect the image path for every sample
        self.image_paths = list()
        self.transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        
        ])

        episode_ends = self.replay_buffer.meta['episode_ends']
        episode_dirs = sorted(
            glob.glob(os.path.join(self.root_dir, 'episodes', 'episode*')),
            key=lambda x: int(os.path.basename(x).replace('episode', ''))
        )

        episode_idx = 0
        for sample_idx in range(len(self.replay_buffer['state'])):
            if sample_idx >= episode_ends[episode_idx]:
                episode_idx += 1
            
            if episode_idx < len(episode_dirs):
                img_path = os.path.join(episode_dirs[episode_idx], 'grasp_obj_rgb', '0.png')
                self.image_paths.append(img_path)
            else:
                # If there are fewer episode directories than episodes, reuse the last path.
                if len(self.image_paths) > 0:
                    self.image_paths.append(self.image_paths[-1]) 
                else:  # no directory even for the first episode
                    self.image_paths.append(None)
        
        assert len(self.image_paths) == len(self.replay_buffer['state'])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 1. Map the DataLoader index (inflated by augmentation) back to the original
        #    sequence index: idx modulo the number of original sequences.
        original_sequence_idx = idx % len(self.sampler.indices)
        
        # 2. Look up where that sequence starts in the replay buffer.
        start_idx = self.sampler.indices[original_sequence_idx]

        # 3. Use start_idx to fetch the matching image path.
        img_path = self.image_paths[int(start_idx[0])]
        
        # 4. Pass the original (inflated) idx to the sampler to get the
        #    sequence together with its augmentation info.
        sample, aug_idx = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample, aug_idx)
        torch_data = dict_apply(data, torch.from_numpy)

        # 5. Load the image and add it to the dict.
        try:
            image = Image.open(img_path).convert('RGB')
            image_tensor = self.transform(image)
        except (FileNotFoundError, TypeError):
            print(f"Warning: Image not found or path is invalid ({img_path}), returning zeros.")
            image_tensor = torch.zeros((3, 224, 224))

        torch_data['obs']['grasp_image'] = image_tensor
        
        return torch_data
    

class RLBenchDualDataset(RLBenchDualBaseDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class RealDualDataset(RealDualBaseDataset):
    
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)