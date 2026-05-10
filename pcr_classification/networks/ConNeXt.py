"""
Slightly modified from:
https://github.com/MIC-DKFZ/MedNeXt/blob/0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba/nnunet_mednext/network_architecture/custom_modules/custom_networks/UXNet3D/uxnet_encoder.py#L35
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
from functools import partial
from networks.modules import DepthwiseSeparableConv, DepthwiseSeparableConv_dropout

'''
Building blocks for ConvNeXt: LayerNorm and ux_block(original)
'''
class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            # print(self.weight.size())
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]

            return x


class ux_block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        # self.pwconv1 = nn.Linear(dim, 4 * dim)
        # self.pwconv1 = nn.Conv3d(dim, 4 * dim, kernel_size=1, groups=dim)
        self.pwconv1 = nn.Conv3d(dim, 4 * dim, kernel_size=1)# modified!
        self.act = nn.GELU()
        # self.pwconv2 = nn.Linear(4 * dim, dim)
        # self.pwconv2 = nn.Conv3d(4 * dim, dim, kernel_size=1, groups=dim)
        self.pwconv2 = nn.Conv3d(4 * dim, dim, kernel_size=1)# modified!
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 4, 1) 
        x = self.norm(x) # norm need to have channel last
        x = x .permute(0, 4, 1, 2, 3) 
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 2, 3, 4, 1)
        if self.gamma is not None:
            x = self.gamma * x

        x = x.permute(0, 4, 1, 2, 3)
        x = input + self.drop_path(x)
        return x

class uxnet_conv(nn.Module):
    """
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[16, 32, 64, 128],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
              LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
              )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ux_block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        # self.apply(self._init_weights)

    def forward_features(self, x):
        outs = []
        for i in range(4):
            # print(i)
            # print(x.size())
            x = self.downsample_layers[i](x)
            # print(x.size())
            x = self.stages[i](x)
            # print(x.size())
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x

class Standard_ConvNeXt_singlemodal(nn.Module):
    def __init__(self, num_channel=3, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_ConvNeXt_singlemodal, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch = uxnet_conv(
            in_chans=num_channel,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x):
       
        out = self.convnext_branch(x)[-1] 
    
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        # output = torch.sigmoid(out)        
        
        return output1, output2
        
class Standard_ConvNeXt_multimodal(nn.Module):
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_ConvNeXt_multimodal, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch1 = uxnet_conv(
            in_chans=num_channel1,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        self.convnext_branch2 = uxnet_conv(
            in_chans=num_channel2,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x1, x2):
       
        out1 = self.convnext_branch1(x1)[-1]  
        out2 = self.convnext_branch2(x2)[-1] 
        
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
        
        # output = torch.sigmoid(out)
           
        return output1, output2

    
class uxnet_conv_hres(nn.Module):
    """
    ! This is a high-resolution version of the uxnet_conv model by not downsampling in the stem downsample layer.
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[16, 32, 64, 128],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=1, padding=3),
              LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
              )# modified! Do not downsample in the stem layer
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ux_block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        # self.apply(self._init_weights)

    def forward_features(self, x):
        outs = []
        for i in range(4):
            # print(i)
            # print(x.size())
            x = self.downsample_layers[i](x)
            # print(x.size())
            x = self.stages[i](x)
            # print(x.size())
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x
    
class ConvNeXt_hres_singlemodal(nn.Module):
    def __init__(self, num_channel=3, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(ConvNeXt_hres_singlemodal, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch = uxnet_conv_hres(
            in_chans=num_channel,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x):
       
        out = self.convnext_branch(x)[-1]  
    
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        # output = torch.sigmoid(out)        
        
        return output1, output2
    
class ConvNeXt_hres_multimodal(nn.Module):
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(ConvNeXt_hres_multimodal, self).__init__()
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch1 = uxnet_conv_hres(
            in_chans=num_channel1,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        self.convnext_branch2 = uxnet_conv_hres(
            in_chans=num_channel2,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x1, x2):
       
        out1 = self.convnext_branch1(x1)[-1] 
        out2 = self.convnext_branch2(x2)[-1] 
        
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
        
        # output = torch.sigmoid(out)
        
        return output1, output2


class uxnet_conv_hres_pooling(nn.Module):
    """
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[16, 32, 64, 128],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=1, padding=3),
              LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
              )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=1),
                nn.MaxPool3d(2)
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ux_block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        # self.apply(self._init_weights)

    def forward_features(self, x):
        outs = []
        for i in range(4):
            # print(i)
            # print(x.size())
            x = self.downsample_layers[i](x)
            # print(x.size())
            x = self.stages[i](x)
            # print(x.size())
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x

class ConvNeXt_hres_singlemodal_pooling(nn.Module):
    def __init__(self, num_channel=3, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(ConvNeXt_hres_singlemodal_pooling, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch = uxnet_conv_hres_pooling(
            in_chans=num_channel,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x):
       
        out = self.convnext_branch(x)[-1]  
    
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        # output = torch.sigmoid(out)        
        
        return output1, output2
    
class ConvNeXt_hres_multimodal_pooling(nn.Module):
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(ConvNeXt_hres_multimodal_pooling, self).__init__()
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch1 = uxnet_conv_hres_pooling(
            in_chans=num_channel1,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        self.convnext_branch2 = uxnet_conv_hres_pooling(
            in_chans=num_channel2,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x1, x2):
        
        out1 = self.convnext_branch1(x1)[-1]  
        out2 = self.convnext_branch2(x2)[-1]  
        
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
        
        # output = torch.sigmoid(out)
        
        return output1, output2
    
     
class uxnet_conv_pooling(nn.Module):
    """
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[16, 32, 64, 128],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=1, padding=3),
              LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
              nn.MaxPool3d(2)
              )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=1),
                nn.MaxPool3d(2)
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ux_block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        # self.apply(self._init_weights)

    def forward_features(self, x):
        outs = []
        for i in range(4):
            # print(i)
            # print(x.size())
            x = self.downsample_layers[i](x)
            # print(x.size())
            x = self.stages[i](x)
            # print(x.size())
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x
    
class Standard_ConvNeXt_singlemodal_Pooling(nn.Module):
    def __init__(self, num_channel=3, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_ConvNeXt_singlemodal_Pooling, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch = uxnet_conv_pooling(
            in_chans=num_channel,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x):
       
        out = self.convnext_branch(x)[-1] 
    
        # Pass concatenated output through depthwise separable convolution layer
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)
        
        # output = torch.sigmoid(out)        
        
        return output1, output2
    
class Standard_ConvNeXt_multimodal_Pooling(nn.Module):
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64, 128], num_classes=3, if_dropout=False):
        super(Standard_ConvNeXt_multimodal_Pooling, self).__init__()
       
        # Initialize ConvNeXt branch (using uxnet_conv)
        self.convnext_branch1 = uxnet_conv_pooling(
            in_chans=num_channel1,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        self.convnext_branch2 = uxnet_conv_pooling(
            in_chans=num_channel2,
            dims=filters,
            depths=[2, 2, 2, 2],
            drop_path_rate=0.2 if if_dropout else 0.0,  # Apply drop path if dropout is enabled
        )
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        # Optional pooling layer to get a pooled feature map
        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

    def forward(self, x1, x2):
       
        out1 = self.convnext_branch1(x1)[-1]  
        out2 = self.convnext_branch2(x2)[-1]  
        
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
        # output = torch.sigmoid(out)
                
        return output1, output2
    
