# implement from the previous U-Net model, change to pytorch lightning 
import torch
import torch.nn as nn
import pytorch_lightning as pl
from models.vae import vae, encode_img

# Note: Even if passing use_vae as true, only pass the original channels as the timestack for input and output


# building on top of the previous U-Net architecture used in the information encoding decoding pipeline
# Major change is now the input images are 256x256x8 (8 channels are 8Tp images)
# VAE will take each channel individually, encode to 32x32x4 latent space, then stack along the channel dimension to get 32x32x(4x8) input to the U-Net

class ResBlock(nn.Module):
    def __init__(self, channels_in, channels_out, dropout=0.0):
        super().__init__()
        self.channels_in= channels_in
        self.channels_out= channels_out
        self.relu= nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else None

        if channels_in != channels_out:
            self.proj= nn.Conv2d(channels_in, channels_out, kernel_size=1)
        else:
            self.proj= None

        self.conv1= nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True)
        )

        self.conv2= nn.Sequential(
            nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels_out)
        )

    def forward(self, x):
        if self.proj is None:
            identity= x
        else:
            identity= self.proj(x)

        out= self.conv1(x)
        if self.dropout is not None:
            out = self.dropout(out)
        out= self.conv2(out)
        
        out+= identity
        out= self.relu(out)
        return out
    

class UNet_Resblocks(pl.LightningModule):
    def __init__(self, use_vae=False, in_channels=1, out_channels=1, features=None, learning_rate=5e-4, dropout=0.0, weight_decay=1e-5): # features does not include bottleneck, assumes each index is double of previous
        if features is None:
            features = [16, 32, 64, 128, 256]
        super().__init__()
        
        # Save hyperparameters for logging
        self.save_hyperparameters(ignore=['vae'])
        
        #####VAE part
        self.use_vae = use_vae
        if self.use_vae:  
            extra_channels = 4 * in_channels  # 4 latent channels per input channel
            in_channels = extra_channels  # Update in_channels for the U-Net input
            out_channels = extra_channels  # Update out_channels for the U-Net output to match the encoded space
            self.vae =vae
            self.vae.eval() # set VAE to eval mode
            for param in self.vae.parameters():
                param.requires_grad = False  # freeze VAE parameters
        #####VAE part end
        self.encoder= nn.ModuleList()
        self.decoder= nn.ModuleList()
        self.pool= nn.MaxPool2d(kernel_size=2, stride=2)
        self.learning_rate= learning_rate
        self.weight_decay = weight_decay
        self.mse_loss= nn.MSELoss()
        self.dropout = dropout

        # Encoder
        for feature in features:
            self.encoder.append(ResBlock(in_channels, feature, dropout=dropout))
            in_channels= feature

        self.bottleneck= ResBlock(features[-1], features[-1]*2, dropout=dropout)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2)
            )
            self.decoder.append(ResBlock(feature*2, feature, dropout=dropout))
        
        self.final_conv= nn.Conv2d(features[0], out_channels, kernel_size=1)
        
    def forward(self, x):

        skip_connections =[]

        for layer in self.encoder:
            x= layer(x)
            skip_connections.append(x)
            x = self.pool(x)

        x= self.bottleneck(x)

        for layer in self.decoder:
            if isinstance(layer, nn.ConvTranspose2d):
                x= layer(x)
                skip_connection= skip_connections.pop()
                if x.shape[2:] != skip_connection.shape[2:]:
                    x= torch.nn.functional.interpolate(x, size= skip_connection.shape[2:])
                    print(f"Error in combining skip connection, interpolated to {skip_connection.shape[2:]}")
                x= torch.cat((skip_connection, x), dim=1)
            else:
                x= layer(x)

        x= self.final_conv(x)
        return x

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
        # Assuming image is of shape (B, C, H, W) where C=8 for 8 Tp images
        # we will encode each channel separately and then concatenate the latent representations
        if self.use_vae:
            batch_size = x.size(0)
            sub_batches = 64  # chunk size to split into
            latents = []
            with torch.no_grad():
                for i in range(0, batch_size, sub_batches):
                    sub_batch = x[i:i+sub_batches]
                    # Encode each channel separately
                    channel_latents = []
                    for c in range(sub_batch.size(1)):
                        channel = sub_batch[:, c:c+1, :, :]
                        latent_c = encode_img(channel)  # get the mean latent vector
                        channel_latents.append(latent_c)
                    latent = torch.cat(channel_latents, dim=1)
                    latents.append(latent)
            latent = torch.cat(latents, dim=0)
            return latent
        else:
            return x
        
    def training_step(self, train_batch, batch_idx):
        x= train_batch['source']
        y=train_batch['target']

        # Encode x and y with VAE on GPU
        x_encoded = self.encode_source(x)
        y_encoded= self.encode_source(y)


        y_hat= self(x_encoded)
        mse = self.mse_loss(y_hat, y_encoded)

        loss = mse
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_mse', mse, prog_bar=True)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x= val_batch['source']
        y= val_batch['target']

        # Encode x and y with VAE on GPU
        x_encoded = self.encode_source(x)
        y_encoded = self.encode_source(y)
        y_hat= self(x_encoded)
        mse = self.mse_loss(y_hat, y_encoded)
        loss = mse
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_mse', mse, prog_bar=True)

        ######### For visualization, log images 
        # Log images from different batches to avoid showing only augmentations of same base image
        # With ~100 augmentations per image and batch_size=128, each batch contains mostly same base images
        # So we sample from batches 0, 10, 20, 30 to get diversity
        if batch_idx in [0, 10, 20, 30]:
            # Log 1 image from each batch to get 4 diverse images total
            if x.shape[0] > 0:
                i = 0  # Just take first image from each of the 4 batches
                img_idx = batch_idx // 10  # 0, 1, 2, 3

                # x has shape (B, T, H, W) — log each timepoint frame separately
                n_frames = x.shape[1]
                for t in range(n_frames):
                    self.logger[0].experiment.add_image(
                        f'val/image_{img_idx}_source_t{t:02d}',
                        x[i, t:t+1, :, :],  # (1, H, W)
                        self.current_epoch
                    )

                if self.use_vae:
                    # x_encoded has shape (B, T*4, 32, 32) — log each timepoint, averaging 4 latent channels to grayscale
                    n_latent_frames = x_encoded.shape[1] // 4
                    for t in range(n_latent_frames):
                        self.logger[0].experiment.add_image(
                            f'val/image_{img_idx}_latent_t{t:02d}',
                            x_encoded[i, t*4:(t+1)*4, :, :].mean(dim=0, keepdim=True),  # (1, 32, 32)
                            self.current_epoch
                        )
                    n_target_frames = y_encoded.shape[1] // 4
                    for t in range(n_target_frames):
                        self.logger[0].experiment.add_image(
                            f'val/image_{img_idx}_target_t{t:02d}',
                            y_encoded[i, t*4:(t+1)*4, :, :].mean(dim=0, keepdim=True),
                            self.current_epoch
                        )
                    n_pred_frames = y_hat.shape[1] // 4
                    for t in range(n_pred_frames):
                        self.logger[0].experiment.add_image(
                            f'val/image_{img_idx}_pred_t{t:02d}',
                            y_hat[i, t*4:(t+1)*4, :, :].mean(dim=0, keepdim=True),
                            self.current_epoch
                        )
                else:
                    # No VAE — x/y/y_hat are raw stacked frames (B, T, H, W)
                    n_frames_out = y.shape[1]
                    for t in range(n_frames_out):
                        self.logger[0].experiment.add_image(
                            f'val/image_{img_idx}_target_t{t:02d}',
                            y[i, t:t+1, :, :],
                            self.current_epoch
                        )
                        self.logger[0].experiment.add_image(
                            f'val/image_{img_idx}_pred_t{t:02d}',
                            y_hat[i, t:t+1, :, :],
                            self.current_epoch
                        )
        ##############
    
        return loss
    



    


