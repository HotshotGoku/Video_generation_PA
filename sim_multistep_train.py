import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, random_split
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from models import UNet_Resblocks_Tpstacked

from sim_multistep_dataset import MyDataset
import os

from utils.config import SIM_FOLDER

# configs 

batch_size = 32
learning_rate = 1e-4
dropout = 0.3  # Add dropout for regularization
weight_decay = 1e-4  # L2 regularization

# Candidate hyperparameter values for grid search
features= [16,32,64]

name = "Res_UNet_sim_temporal_generation"
version = f"Run1_features{features}_Tp9to16_to_Tp17to24"
model=UNet_Resblocks_Tpstacked(in_channels=8, use_vae=True, features=features, learning_rate=learning_rate, dropout=dropout, weight_decay=weight_decay)

dataset = MyDataset(source_folder=SIM_FOLDER, target_folder=SIM_FOLDER)

# Random split

# 10k images, make random splits as not using data augmentation
n_total = len(dataset)
n_train = int(0.9 * n_total)
n_val = n_total - n_train   

train_ds,val_ds= random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))  # for reproducibility

num_gpus = 4
num_workers = max(1, (os.cpu_count() or 1) // num_gpus)  # CPUs per DDP process
train_loader= DataLoader(train_ds, num_workers=num_workers, batch_size=batch_size, shuffle=True, persistent_workers=True,pin_memory=True)
val_loader= DataLoader(val_ds, num_workers=num_workers, batch_size=batch_size, shuffle=False, persistent_workers=True,pin_memory=True)
loggers = [TensorBoardLogger("lightning_logs", name=name, version=version), CSVLogger("lightning_logs", name=name, version=version)]

callbacks = [
    ModelCheckpoint(dirpath=f"lightning_logs/{name}/{version}/checkpoints", monitor="val_loss", mode="min", save_top_k=1, save_last=True, filename="best-{epoch:03d}-{val_loss:.4f}"),
    EarlyStopping(monitor="val_loss", mode="min", patience=50),
    LearningRateMonitor(logging_interval="epoch"),
]

trainer=   pl.Trainer(accelerator="gpu", devices=4, strategy="ddp", precision=32, max_epochs=500, logger=loggers, callbacks=callbacks)
# Train!
trainer.fit(model, train_loader, val_loader)




