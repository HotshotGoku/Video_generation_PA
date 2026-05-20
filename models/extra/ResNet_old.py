import torch 
import torch.nn as nn
import pytorch_lightning as pl
from models.vae import vae, encode_img
from losses.dice_loss import dice_loss


# Neural Network
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(ResidualBlock, self).__init__()
        # Main transformation path
        self.main_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # Residual path (shortcut)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), 
                nn.BatchNorm2d(out_channels)
            )
            
    def forward(self, x):
        return nn.ReLU(inplace=True)(self.main_path(x)  + self.shortcut(x))


class LatentToIC(pl.LightningModule):
    def __init__(self, in_channels=4, out_channels=1, use_vae=False, learning_rate=5e-4, lambda_= 0.0, weight_decay=1e-4):
        super(LatentToIC, self).__init__()
        self.learning_rate = learning_rate
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.weight_decay = weight_decay
        self.lambda_ = lambda_
        
        
        #####VAE part
        self.use_vae = use_vae
        if self.use_vae:    
            self.vae =vae
            self.vae.eval() # set VAE to eval mode
            for param in self.vae.parameters():
                param.requires_grad = False  # freeze VAE parameters
        #####VAE part end
        self.cnn = nn.Sequential(                          
            ResidualBlock(in_channels, 16, kernel_size=3, padding=1),
            ResidualBlock(16, 32, kernel_size=3, padding=1),
            ResidualBlock(32, 64, kernel_size=3, padding=1),
            ResidualBlock(64, 64, kernel_size=3, padding=1),
            ResidualBlock(64, 128, kernel_size=3, padding=1),
            ResidualBlock(128, 64, kernel_size=3, padding=1),
            ResidualBlock(64, 64, kernel_size=3, padding=1),
            ResidualBlock(64, 32, kernel_size=3, padding=1),
            ResidualBlock(32, 16, kernel_size=3, padding=1),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
            # NO ReLU - BCEWithLogitsLoss expects raw logits
        )
        
    def forward(self, x):
        # Return raw logits, no clamping or activation
        return self.cnn(x)

    def configure_optimizers(self):
        optimizer= torch.optim.Adam(self.parameters(), lr= self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }

    def encode_source(self,x):
        # x: input image tensor
        # Use batches for encoding
        if self.use_vae:
            batch_size = x.size(0)
            sub_batches = 64  # number of sub-batches to split into
            latents = []
            with torch.no_grad():
                for i in range(0, batch_size, sub_batches):
                    sub_batch = x[i:i+sub_batches]
                    latent = encode_img(sub_batch)  # get the mean latent vector
                    latents.append(latent)
            latent = torch.cat(latents, dim=0)
            return latent
        else:
            return x
        
    def training_step(self, train_batch, batch_idx):
        x= train_batch['source']
        y=train_batch['target']

        # Encode x with VAE on GPU
        x_encoded = self.encode_source(x)

        y_hat= self(x_encoded)
        bce = self.bce_loss(y_hat, y)
        dice = dice_loss(y_hat, y)
        loss = bce + self.lambda_ * dice
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_bce', bce, prog_bar=True)
        self.log('train_dice', dice, prog_bar=True)
        return loss

   
    def validation_step(self, val_batch, batch_idx):
        x= val_batch['source']
        y= val_batch['target']

        # Encode x with VAE on GPU
        x_encoded = self.encode_source(x)
        y_hat= self(x_encoded)
        bce= self.bce_loss(y_hat, y)
        dice = dice_loss(y_hat, y)
        loss = bce + self.lambda_ * dice
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_bce', bce, prog_bar=True)
        self.log('val_dice', dice, prog_bar=True)

        ######### For visualization, log images 
        # Log images from different batches to avoid showing only augmentations of same base image
        # With ~100 augmentations per image and batch_size=128, each batch contains mostly same base images
        # So we sample from batches 0, 10, 20, 30 to get diversity
        if batch_idx in [0, 10, 20, 30]:
            pred = torch.sigmoid(y_hat)  # Apply sigmoid to get probabilities
        
            # Log 1 image from each batch to get 4 diverse images total
            if x.shape[0] > 0:
                i = 0  # Just take first image from each of the 4 batches
                img_idx = batch_idx // 10  # 0, 1, 2, 3
                
                self.logger[0].experiment.add_image(
                    f'val/image_{img_idx}_source', 
                    x[i], 
                    self.current_epoch
                )

                if self.use_vae:
                    latent_vis = x_encoded[i].mean(dim=0, keepdim=True)  # Average 4 channels to 1
                    self.logger[0].experiment.add_image(f'val/image_{img_idx}_latent', latent_vis, self.current_epoch)

                self.logger[0].experiment.add_image(
                    f'val/image_{img_idx}_target', 
                    y[i], 
                    self.current_epoch
                )
                self.logger[0].experiment.add_image(
                    f'val/image_{img_idx}_prediction', 
                    pred[i], 
                    self.current_epoch
                )
        ##############
    
        return loss
    
    


