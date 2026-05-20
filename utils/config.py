import matplotlib as mpl
from pathlib import Path
from datetime import datetime


currentMinute = datetime.now().minute
currentHour   = datetime.now().hour
currentDay    = datetime.now().day
currentMonth  = datetime.now().month
currentYear   = datetime.now().year


#########
# Font for plots
FPATH = Path(mpl.get_data_path(), "/hpc/group/youlab/ks723/miniconda3/Lingchong/fonts/ARIAL.TTF")  # ARIAL.TTF
#########

#########################################################################

# Video generation paths

SIM_FOLDER= '/hpc/group/youlab/ks723/storage/MATLAB_SIMS/Sim_051226/Sim_input'
SEED_FOLDER= '/hpc/group/youlab/ks723/storage/MATLAB_SIMS/Sim_051226/Sim_output' 

# Trained model checkpoint 

CKPT_SIM_MULTISTEP= '/hpc/dctrl/ks723/Video_generation/lightning_logs/Res_UNet_sim_temporal_generation/Run1_features[16, 32, 64]_Tp9to16_to_Tp17to24/checkpoints/best-epoch=149-val_loss=0.0365.ckpt'