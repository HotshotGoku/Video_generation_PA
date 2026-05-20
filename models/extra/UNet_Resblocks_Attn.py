# implement from the previous U-Net model, change to pytorch lightning 
import torch
import torch.nn as nn
import pytorch_lightning as pl

# modified ResBlock with attention at bottleneck 

class ResBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.channels_in= channels_in
        self.channels_out= channels_out
        self.relu= nn.ReLU(inplace=True)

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
        out= self.conv2(out)
        
        out+= identity
        out= self.relu(out)
        return out
    

class UNet_Resblocks(pl.LightningModule):
    def __init__(self, in_channels=1, out_channels=1, features=[16, 32, 64, 128, 256],learning_rate=5e-4): # features does not include bottleneck, assumes each index is double of previous
        super().__init__()
        self.encoder= nn.ModuleList()
        self.decoder= nn.ModuleList()
        self.pool= nn.MaxPool2d(kernel_size=2, stride=2)
        self.learning_rate= learning_rate
        self.loss_fn= nn.BCEWithLogitsLoss()

        # Encoder
        for feature in features:
            self.encoder.append(ResBlock(in_channels, feature))
            in_channels= feature

        self.bottleneck= ResBlock(features[-1], features[-1]*2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2)
            )
            self.decoder.append(ResBlock(feature*2, feature))
        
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
        optimizer= torch.optim.Adam(self.parameters(), lr= self.learning_rate)
        return optimizer

    def training_step(self, train_batch, batch_idx):
        x= train_batch['source']
        y=train_batch['target']
        y_hat= self(x)
        loss=self.loss_fn(y_hat, y)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x= val_batch['source']
        y= val_batch['target']
        y_hat= self(x)
        loss= self.loss_fn(y_hat, y)
        self.log('val_loss', loss)
    



    


