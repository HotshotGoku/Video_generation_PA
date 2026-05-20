from utils.config import SIM_FOLDER
from torch.utils.data import Dataset
import os
import numpy as np
import torch
from utils.preprocess import preprocess_simulation_graybackground, preprocess_seed
from natsort import natsorted

# Algo like this
# Passing the folder which contains 32 subfolders, labelled like Tp1....Tp32
# We will take the folders Tp9....Tp24 i.e the middle 16 folders for training/validation
# test the dynamics on the last 8 folders for now. 

# Take images from the first 8 subfolders for inputs and the next 8 folders for outputs
# Each image after processing will be 256x256x1, stack them to 256x256x8 for input and 256x256x8 for output
# These images act as inputs and targets for the model for now. 

# In the U-Net model, if the use_vae flag is True, serve these 8 images one by one to the VAE
# Each image will be converted to 32x32x4, return images from the VAE. 
# Stack these images to 32x32x(4x8) stacking along the channel dimension(to try stacking around the spatial dimension probably later)
# Now this acts as input and outputs for the model to predict the dynamics in the latent space.

source_folder= SIM_FOLDER
target_folder= SIM_FOLDER

class MyDataset(Dataset):
    def __init__(self, source_folder:str=SIM_FOLDER, target_folder:str=SIM_FOLDER, start:int=0, end:int=10000, folder_input_range=(9,16), folder_output_range= (17,24)):

        # Store full paths to avoid repeated path joining
        # choose the first N files for consistency
        # Use the Tp9 to Tp16 folder for input and Tp17 to Tp24 folder for output
        # All the filenames are similar, so use the filenames in Tp9 folder, then double check they exist in other folders 
        self.source_file_list= natsorted(os.listdir(os.path.join(source_folder, f"Tp{folder_input_range[0]}")))[start:end]
        self.target_file_list= natsorted(os.listdir(os.path.join(target_folder, f"Tp{folder_output_range[0]}")))[start:end]

        self.source_folder_list= [os.path.join(source_folder, f"Tp{i}") for i in range(folder_input_range[0], folder_input_range[1]+1)]
        self.target_folder_list= [os.path.join(target_folder, f"Tp{i}") for i in range(folder_output_range[0], folder_output_range[1]+1)]

        # Sanity check
        assert len(self.source_file_list) == len(self.target_file_list), \
            f"Mismatch: {len(self.source_file_list)} sources vs {len(self.target_file_list)} targets"


    def __len__(self):
        return len(self.source_file_list)

    def __getitem__(self, idx):

        
        source_path = [os.path.join(folder, self.source_file_list[idx]) for folder in self.source_folder_list]
        target_path = [os.path.join(folder, self.target_file_list[idx]) for folder in self.target_folder_list]

        source =[]
        target= []
        
        for path in source_path:
            # preprocess each image and append to the source list
            img= preprocess_simulation_graybackground(path)
            source.append(img)
            
        for path in target_path:
            img= preprocess_simulation_graybackground(path)
            target.append(img)


        # stack images along the channel dimension, now source and target are 256x256x8
        source= np.stack(source, axis=-1)
        target= np.stack(target, axis=-1)

        # Normalize source and target images to [0,1] for Logits loss 
        source = source.astype('float32') / 255.0
        target = target.astype('float32') / 255.0

        # no need to add channel dimension, convert to (C,H,W) for pytorch and also convert to torch tensor

        source = np.transpose(source, (2,0,1))  # shape (8, H, W)
        target = np.transpose(target, (2,0,1))  # shape (8, H, W)
               
        source = torch.from_numpy(source).float()
        target = torch.from_numpy(target).float()

        stem = os.path.splitext(self.source_file_list[idx])[0]

        return {'source': source, 'target': target, 'stem': stem}



       