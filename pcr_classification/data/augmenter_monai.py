import numpy as np
import torch
from monai.transforms import Rotate
from monai.transforms import Flip

class AugmentationMonaiGPU:
    def __init__(self, images, rts, device):
        # Convert NumPy array to PyTorch tensor and move to the specified device
        self.device = device
        self.images = torch.from_numpy(images).float().to(self.device)
        self.rts = torch.tensor(rts, device=self.device)  # Convert rts to tensor and move to the device
        self.intermode = 'bilinear'#'nearest' 'bilinear'# interpolation mode

    def flipit_monai(self):

        # Perform flip operation on GPU
        flipped_horizontal = torch.flip(self.images, dims=[2]) 
        return flipped_horizontal

    def rotate_pos_monai(self, r):
        # GPU-based rotation for positive angles 
        seeds = torch.tensor([r, r + 1, r + 2], device=self.device)
        degrees = torch.empty(3, device=self.device)
        for i in range(3):
            # Set random seed for reproducibility
            torch.manual_seed(seeds[i].item())
            degrees[i] = torch.randint(0, 16, (1,), device=self.device).float()
        rotation_angles = degrees * (torch.tensor(np.pi / 180, device=self.device))  # Convert to radians
        rotate_transform = Rotate(angle=rotation_angles.cpu().numpy(), keep_size=True, mode=self.intermode)
        rotated_image = rotate_transform(self.images)
        return rotated_image

    def rotate_neg_monai(self, r):
        # GPU-based rotation for negative angles 
        seeds = torch.tensor([r, r + 1, r + 2], device=self.device)
        degrees = torch.empty(3, device=self.device)
        for i in range(3):
            torch.manual_seed(seeds[i].item())
            degrees[i] = torch.randint(0, 16, (1,), device=self.device).float()
        rotation_angles = -degrees * (torch.tensor(np.pi / 180, device=self.device))  # Convert to radians
        rotate_transform = Rotate(angle=rotation_angles.cpu().numpy(), keep_size=True, mode=self.intermode)
        rotated_image = rotate_transform(self.images)
        return rotated_image

    def flip_rotate_pos_monai(self, r):
        # Perform flip and positive rotation on GPU
        flipped_horizontal = torch.flip(self.images, dims=[2])                
        seeds = torch.tensor([r, r + 1, r + 2], device=self.device)
        degrees = torch.empty(3, device=self.device)
        for i in range(3):
            torch.manual_seed(seeds[i].item())
            degrees[i] = torch.randint(0, 16, (1,), device=self.device).float()
        rotation_angles = degrees * (torch.tensor(np.pi / 180, device=self.device))
        rotate_transform = Rotate(angle=rotation_angles.cpu().numpy(), keep_size=True, mode=self.intermode)
        rotated_image = rotate_transform(flipped_horizontal)
        
        return rotated_image

    def flip_rotate_neg_monai(self, r):
        # Perform flip and negative rotation on GPU
        flipped_horizontal = torch.flip(self.images, dims=[2])
        seeds = torch.tensor([r, r + 1, r + 2], device=self.device)
        degrees = torch.empty(3, device=self.device)
        for i in range(3):
            torch.manual_seed(seeds[i].item())
            degrees[i] = torch.randint(0, 16, (1,), device=self.device).float()
        rotation_angles = -degrees * (torch.tensor(np.pi / 180, device=self.device))
        rotate_transform = Rotate(angle=rotation_angles.cpu().numpy(), keep_size=True, mode=self.intermode)
        rotated_image = rotate_transform(flipped_horizontal)
        return rotated_image

    def aug_0(self):
        # Flip
        return self.flipit_monai()

    def aug_1(self):
        # Rotate positive
        return self.rotate_pos_monai(self.rts[0].item())

    def aug_2(self):
        # Rotate negative
        return self.rotate_neg_monai(self.rts[1].item())

    def aug_3(self):
        # Flip and rotate positive
        return self.flip_rotate_pos_monai(self.rts[2].item())

    def aug_4(self):
        # Flip and rotate negative
        return self.flip_rotate_neg_monai(self.rts[3].item())

    def selection(self, i):
        method_name = f'aug_{i}'
        method = getattr(self, method_name, lambda: 'Invalid')
        return method()

    def select_aug(self, select):
        # Perform all selected augmentations
        augmented_images = []
        for j in select:
            aug_image = self.selection(j)
            augmented_images.append(aug_image)
        
        # Move all augmented images back to CPU and convert to NumPy
        augmented_images_cpu = [img.cpu().numpy() for img in augmented_images]
        return augmented_images_cpu


    