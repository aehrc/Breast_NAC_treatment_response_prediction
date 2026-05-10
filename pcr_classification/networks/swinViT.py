import torch
import torch.nn as nn
from monai.networks.nets.swin_unetr import SwinTransformer
from networks.swinViT_Monai_adapt import SwinTransformerThreeLayer
from networks.modules import DepthwiseSeparableConv, DepthwiseSeparableConv_dropout

class Standard_SwinViT_multimodal(nn.Module):
    '''
    Monai source code for SwinTransformer: 
    https://github.com/Project-MONAI/MONAI/blob/941e739c933691a2da2d111d3a693f47d6330939/monai/networks/nets/swin_unetr.py#L926
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_SwinViT_multimodal, self).__init__()
        # embed_dim=16
        # Initialize SwinViT branch for DCE
        self.Swin_branch1 = SwinTransformer(
            in_chans=num_channel1,
            embed_dim=96,
            window_size=[7, 7, 7],
            patch_size=[4, 4, 4],
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            drop_rate = 0.1,
            attn_drop_rate = 0.1,
            drop_path_rate = 0.2,
        )
        
        # Initialize SwinViT branch for DWIADC
        self.Swin_branch2 = SwinTransformer(
            in_chans=num_channel2,
            embed_dim=96,
            window_size=[7, 7, 7],
            patch_size=[4, 4, 4],
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            drop_rate = 0.1,
            attn_drop_rate = 0.1,
            drop_path_rate = 0.2,
        )
        
        self.reduce_conv1 = nn.Sequential(
            nn.Conv3d(in_channels=1536, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.Dropout3d(p=0.2))
            
        self.reduce_conv2 = nn.Sequential(
            nn.Conv3d(in_channels=1536, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.Dropout3d(p=0.2))

        
        # Depthwise separable convolution layer, using dropout variant if specified
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin=filters[0]*8*2, kernels_per_layer=2, nout=filters[0]*8*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin=filters[0]*8*2, kernels_per_layer=2, nout=filters[0]*8*2*2)
        # The (last)feature map at this stage is in size [batch, 128*4, 5,5,5] given input image size [160, 160, 160]
        # Global average pooling layer
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        
        # Fully connected layer
        self.output_layer = nn.Linear(filters[0]*8*2*2, num_classes)

    def forward(self, x1, x2):
        # Pass input through SwinViT branches
        out1 = self.Swin_branch1(x1)[-1]  # From SwinViT branch 1 (DCE)        
        out2 = self.Swin_branch2(x2)[-1]  # From SwinViT branch 2 (DWIADC)
                
        # Print the sizes of the feature maps after each branch
        # print("Feature map size after Swin_branch1:", out1.shape)  # Should print [batch_size, 1536, 5, 5, 5] or similar
        # print("Feature map size after Swin_branch2:", out2.shape)  # Should print [batch_size, 1536, 5, 5, 5] or similar
        
        out1 = self.reduce_conv1(out1)
        out2 = self.reduce_conv2(out2)
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output = self.output_layer(out)
        
        return output

class Standard_SwinViT_three_layer_singlemodal(nn.Module):
    '''
    Monai source code for SwinTransformer: 
    https://github.com/Project-MONAI/MONAI/blob/941e739c933691a2da2d111d3a693f47d6330939/monai/networks/nets/swin_unetr.py#L926
    '''
    
    def __init__(self, num_channel=3, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_SwinViT_three_layer_singlemodal, self).__init__()
        # embed_dim=16
        # Initialize SwinViT branch for DCE
        self.Swin_branch = SwinTransformerThreeLayer(
            in_chans=num_channel,
            embed_dim=36,
            window_size=[7, 7, 7],
            patch_size=[4, 4, 4],
            depths=[2, 2, 6],
            num_heads=[3, 6, 12],
            drop_rate = 0.1,
            attn_drop_rate = 0.1,
            drop_path_rate = 0.2,
        )
                
        # Depthwise separable convolution layer, using dropout variant if specified
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin=144, kernels_per_layer=2, nout=144*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin=144, kernels_per_layer=2, nout=144*2)
        # The (last)feature map at this stage is in size [batch, 128*4, 10,10,10] given input image size [160, 160, 160]
        # Global average pooling layer
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((144*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Pass input through SwinViT branches
        out = self.Swin_branch(x)[-1]  # From SwinViT branch        
        
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        return output1, output2
    
class Standard_SwinViT_three_layer_multimodal(nn.Module):
    '''
    Monai source code for SwinTransformer: 
    https://github.com/Project-MONAI/MONAI/blob/941e739c933691a2da2d111d3a693f47d6330939/monai/networks/nets/swin_unetr.py#L926
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_SwinViT_three_layer_multimodal, self).__init__()
        # embed_dim=16
        # Initialize SwinViT branch for DCE
        self.Swin_branch1 = SwinTransformerThreeLayer(
            in_chans=num_channel1,
            embed_dim=36,
            window_size=[7, 7, 7],
            patch_size=[4, 4, 4],
            depths=[2, 2, 6],
            num_heads=[3, 6, 12],
            drop_rate = 0.1,
            attn_drop_rate = 0.1,
            drop_path_rate = 0.2,
        )
        
        # Initialize SwinViT branch for DWIADC
        self.Swin_branch2 = SwinTransformerThreeLayer(
            in_chans=num_channel2,
            embed_dim=36,
            window_size=[7, 7, 7],
            patch_size=[4, 4, 4],
            depths=[2, 2, 6],
            num_heads=[3, 6, 12],
            drop_rate = 0.1,
            attn_drop_rate = 0.1,
            drop_path_rate = 0.2,
        )
        
        
        # Depthwise separable convolution layer, using dropout variant if specified
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin=144*2, kernels_per_layer=2, nout=144*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin=144*2, kernels_per_layer=2, nout=144*2*2)
        # The (last)feature map at this stage is in size [batch, 128*4, 10,10,10] given input image size [160, 160, 160]
        # Global average pooling layer
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((144*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x1, x2):
        # Pass input through SwinViT branches
        out1 = self.Swin_branch1(x1)[-1]  # From SwinViT branch 1 (DCE)        
        out2 = self.Swin_branch2(x2)[-1]  # From SwinViT branch 2 (DWIADC)
                
        # Print the sizes of the feature maps after each branch
        # print("Feature map size after Swin_branch1:", out1.shape)  # Should print [batch_size, 1536, 10, 10, 10] or similar
        # print("Feature map size after Swin_branch2:", out2.shape)  # Should print [batch_size, 1536, 10, 10, 10] or similar
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        return output1, output2
    
