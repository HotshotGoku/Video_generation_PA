import torch.nn as nn
import torch
import pytorch_lightning as pl
from models.vae import vae, encode_img

# Dilated Basic Block similar to PDEArena
class PDEArenaDilatedBlock(nn.Module):
    def __init__(self, in_planes, out_planes, dilation_rates, activation=nn.ReLU, norm=True):
        super(PDEArenaDilatedBlock, self).__init__()

        # Create dilated convolution layers with specified dilation rates
        self.dilated_layers = nn.ModuleList([
            nn.Conv2d(
                in_planes if i == 0 else out_planes, 
                out_planes, 
                kernel_size=3, 
                padding=rate, 
                dilation=rate, 
                bias=False
            )
            for i, rate in enumerate(dilation_rates)
        ])
        
        # Normalization and Activation layers
        self.norm_layers = nn.ModuleList([nn.BatchNorm2d(out_planes) if norm else nn.Identity() for _ in dilation_rates])
        self.activation = activation(inplace=True)

        # Shortcut (1x1 convolution if input and output planes differ)
        self.shortcut = nn.Sequential()
        if in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_planes) if norm else nn.Identity()
            )

    def forward(self, x):
        out = x
        for layer, norm in zip(self.dilated_layers, self.norm_layers):
            out = self.activation(norm(layer(out)))
        return out + self.shortcut(x)  # Residual connection

# Dilated ResNet with Adjustable Layers and Blocks
class PDEArenaDilatedResNet(pl.LightningModule):
    def __init__(self, in_channels=4, out_channels=1, hidden_channels=64, num_blocks=15, dilation_rates=[1, 2, 4, 8], activation=nn.ReLU, norm=True, use_vae=False, learning_rate=5e-4):
        super(PDEArenaDilatedResNet, self).__init__()
        self._learning_rate = learning_rate
        self.loss_fn = nn.BCEWithLogitsLoss()

        #####VAE part
        self.use_vae = use_vae
        if self.use_vae:    
            self.vae =vae
            self.vae.eval() # set VAE to eval mode
            for param in self.vae.parameters():
                param.requires_grad = False  # freeze VAE parameters
        #####VAE part end
        self.in_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)  # Input layer
        
        # Stack of dilated blocks
        self.layers = nn.Sequential(
            *[PDEArenaDilatedBlock(hidden_channels, hidden_channels, dilation_rates, activation=activation, norm=norm) for _ in range(num_blocks)]
        )
        
        self.out_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)  # Output layer

    def forward(self, x):
        x = self.in_conv(x)
        x = self.layers(x)
        return self.out_conv(x)
    
    def configure_optimizers(self):
        optimizer= torch.optim.Adam(self.parameters(), lr= self._learning_rate)
        return optimizer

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
        loss=self.loss_fn(y_hat, y)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x= val_batch['source']
        y= val_batch['target']

        # Encode x with VAE on GPU
        x_encoded = self.encode_source(x)
        y_hat= self(x_encoded)
        loss= self.loss_fn(y_hat, y)
        self.log('val_loss', loss)

        ######### For visualization, log images 
        # Assume multiple loggers and tensorboard logger is first
            # Log images every N batches
        if batch_idx == 0:  # Log first batch of each validation epoch
            pred = torch.sigmoid(y_hat)  # Apply sigmoid to get probabilities
        
            # Log 4 images from the batch
            num_imgs = min(4, x.shape[0])
            
            # Create grid of images: [source, target, prediction]
            for i in range(num_imgs):
                self.logger[0].experiment.add_image(
                    f'val/image_{i}_source', 
                    x[i], 
                    self.current_epoch
                )

                if self.use_vae:
                    #if self.use_vae:
                    latent_vis = x_encoded[i].mean(dim=0, keepdim=True)  # Average 4 channels to 1
                    self.logger[0].experiment.add_image(f'val/image_{i}_latent', latent_vis, self.current_epoch)

                self.logger[0].experiment.add_image(
                    f'val/image_{i}_target', 
                    y[i], 
                    self.current_epoch
                )
                self.logger[0].experiment.add_image(
                    f'val/image_{i}_prediction', 
                    pred[i], 
                    self.current_epoch
                )
        ##############
    
        return loss
    



    



