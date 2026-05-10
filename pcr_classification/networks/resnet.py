import torch
import torch.nn as nn
from networks.modules import (ResidualConv, ResidualConv_dropout, 
                              DepthwiseSeparableConv, DepthwiseSeparableConv_dropout, 
                              StandardResidualConv,StandardResidualConv_dropout,
                              SequenceSelectionModel)


class ResNet_branch(nn.Module):
    def __init__(self, channel=1, filters=[16, 32, 64], if_dropout=False):
        super(ResNet_branch, self).__init__()
        
        self.filters = filters
        self.input_layer = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm3d(filters[0]),
            nn.ReLU(),
            nn.Conv3d(filters[0], filters[0], kernel_size=3, padding=1),
        )
        self.input_skip = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1)
        )
        
        # Dynamically create and name residual layers
        for i in range(1, len(filters)):
            layer_name = f"residual_conv_{i}"  # Dynamically create the layer name
            
            # Choose between dropout and standard residual layer
            if if_dropout:
                layer = ResidualConv_dropout(filters[i-1], filters[i], stride=2, padding=1)
            else:
                layer = ResidualConv(filters[i-1], filters[i], stride=2, padding=1)
                
            # Use setattr to assign each layer to a unique name in the class
            setattr(self, layer_name, layer)
        
    def forward(self, x):
      
        # Apply input layer with skip connection
        x = self.input_layer(x) + self.input_skip(x)
        
        # Apply each residual layer by name
        for i in range(1, len(self.filters)):
            layer = getattr(self, f"residual_conv_{i}")
            x = layer(x)
        
        return x
        
            
class ResNet_multimodal(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(ResNet_multimodal, self).__init__()
                
        self.Res_branch1 = ResNet_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = ResNet_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:            
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
       
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        out = self.output_layer1(out)
        output = self.output_layer2(out)
        
        # output = torch.sigmoid(out)
        
        
        return output
    
    
class ResNet_multimodal_concat_conv(nn.Module):
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(ResNet_multimodal_concat_conv, self).__init__()
                
        self.Res_branch1 = ResNet_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = ResNet_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:
            self.final_conv_layer = nn.Sequential(
                nn.Conv3d(filters[-1]*2, filters[-1]*2*2, kernel_size=3, padding=1),
                nn.BatchNorm3d(filters[-1]*2*2),
                nn.ReLU(),
                nn.Dropout3d(p=0.2)
                )  
        else:
            self.final_conv_layer = nn.Sequential(
                nn.Conv3d(filters[-1]*2, filters[-1]*2*2, kernel_size=3, padding=1),
                nn.BatchNorm3d(filters[-1]*2*2),
                nn.ReLU(),
                )            

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
       
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.final_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        out = self.output_layer1(out)
        output = self.output_layer2(out)
        
        # output = torch.sigmoid(out)
        
        
        return output
    
class Standard_ResNet_branch(nn.Module):
    def __init__(self, channel=1, filters=[16, 32, 64], if_dropout=False):
        super(Standard_ResNet_branch, self).__init__()
        
        self.filters = filters
        # Main path
        self.input_layer = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm3d(filters[0]),
            nn.ReLU(),
            nn.Conv3d(filters[0], filters[0], kernel_size=3, padding=1)
        )
        
        # Skip connection path
        self.input_skip = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm3d(filters[0])  # Optional for stability
        )
        
        # Final activation after residual addition
        self.relu_input = nn.ReLU()
        
        
        # Dynamically create and name residual layers
        for i in range(1, len(filters)):
            layer_name = f"residual_conv_{i}"  # Dynamically create the layer name
            
            # Choose between dropout and standard residual layer
            if if_dropout:
                layer = StandardResidualConv_dropout(filters[i-1], filters[i], stride=2, padding=1)
            else:
                layer = StandardResidualConv(filters[i-1], filters[i], stride=2, padding=1)
                
            # Use setattr to assign each layer to a unique name in the class
            setattr(self, layer_name, layer)
        
      
        
    def forward(self, x):
        
        # Apply input layer with skip connection
        x = self.relu_input(self.input_layer(x) + self.input_skip(x))
        
        # Apply each residual layer by name
        for i in range(1, len(self.filters)):
            layer = getattr(self, f"residual_conv_{i}")
            x = layer(x)
        
        return x
    
class Standard_ResNet_Pooling_branch(nn.Module):
    def __init__(self, channel=1, filters=[16, 32, 64], if_dropout=False):
        super(Standard_ResNet_Pooling_branch, self).__init__()
        
        self.filters = filters
        # Main path
        self.input_layer = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm3d(filters[0]),
            nn.ReLU(),
            nn.Conv3d(filters[0], filters[0], kernel_size=3, padding=1)
        )
        
        # Skip connection path
        self.input_skip = nn.Sequential(
            nn.Conv3d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm3d(filters[0])  # Optional for stability
        )
        
        # Final activation after residual addition
        self.relu_input = nn.ReLU()
        
        
        # Dynamically create and name residual layers
        for i in range(1, len(filters)):
            layer_name = f"residual_conv_{i}"  # Dynamically create the layer name
            
            # Choose between dropout and standard residual layer
            if if_dropout:
                layer = nn.Sequential(StandardResidualConv_dropout(filters[i-1], filters[i], stride=1, padding=1),
                                      nn.MaxPool3d(2))
            else:
                layer = nn.Sequential(StandardResidualConv(filters[i-1], filters[i], stride=1, padding=1),
                                      nn.MaxPool3d(2))
                
            # Use setattr to assign each layer to a unique name in the class
            setattr(self, layer_name, layer)
        
      
        
    def forward(self, x):
        
        # Apply input layer with skip connection
        x = self.relu_input(self.input_layer(x) + self.input_skip(x))
        
        # Apply each residual layer by name
        for i in range(1, len(self.filters)):
            layer = getattr(self, f"residual_conv_{i}")
            x = layer(x)
        
        return x
        
    
    
class Standard_ResNet_branch_wt_reduction(nn.Module):
    def __init__(self, channel=1, filters=[16, 32, 64], if_dropout=False):
        super(Standard_ResNet_branch_wt_reduction, self).__init__()
        
        self.filters = filters
        
        self.input_layer = SequenceSelectionModel(num_sequences = channel, in_channels=1, out_channels=4, 
                                                  reduction=4, final_reduced_channel = filters[0])
      
        self.relu_input = nn.ReLU()
        
        # Dynamically create and name residual layers
        for i in range(1, len(filters)):
            layer_name = f"residual_conv_{i}"  # Dynamically create the layer name
            
            # Choose between dropout and standard residual layer
            if if_dropout:
                layer = StandardResidualConv_dropout(filters[i-1], filters[i], stride=2, padding=1)
            else:
                layer = StandardResidualConv(filters[i-1], filters[i], stride=2, padding=1)
                
            # Use setattr to assign each layer to a unique name in the class
            setattr(self, layer_name, layer)

      
        
    def forward(self, x):
        
        # Apply input layer with skip connection
        x = self.relu_input(self.input_layer(x))
        
        # Apply each residual layer by name
        for i in range(1, len(self.filters)):
            layer = getattr(self, f"residual_conv_{i}")
            x = layer(x)
        
        return x
        
      
    
class Standard_ResNet_multimodal(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_multimodal, self).__init__()
                
        self.Res_branch1 = Standard_ResNet_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = Standard_ResNet_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
       
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        out = self.output_layer1(out)
        output = self.output_layer2(out)
        
        # output = torch.sigmoid(out)
        
        
        return output

class Standard_ResNet_singlemodal_Pooling(nn.Module):
    '''
    This model uses a ResNet to encode DCE OR DWIADC, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel=3, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_singlemodal_Pooling, self).__init__()
                
        self.Res_branch = Standard_ResNet_Pooling_branch(channel=num_channel, filters=filters, if_dropout=if_dropout)
              
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1], kernels_per_layer = 2, nout=filters[-1]*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x):
       
        out = self.Res_branch(x)  # From ResNet branch
        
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
    
class Standard_ResNet_multimodal_Pooling(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_multimodal_Pooling, self).__init__()
                
        self.Res_branch1 = Standard_ResNet_Pooling_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = Standard_ResNet_Pooling_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
      
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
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

class Standard_ResNet_multimodal_Pooling_image_attribution_study(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_multimodal_Pooling_image_attribution_study, self).__init__()
                
        self.Res_branch1 = Standard_ResNet_Pooling_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = Standard_ResNet_Pooling_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
       
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        output1 = self.output_layer1(out)
        output2 = self.output_layer2(output1)        
        # output = torch.sigmoid(out)
                
        return output1, output2, out1, out2   
   
class Standard_ResNet_multimodal_Pooling_fusion(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_multimodal_Pooling_fusion, self).__init__()
                
        self.Res_branch1 = Standard_ResNet_Pooling_branch(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = Standard_ResNet_Pooling_branch(channel=num_channel2, filters=filters, if_dropout=if_dropout)
                
        self.fusion = nn.Sequential(nn.Conv3d(filters[-1]*2, filters[-1]*4, kernel_size=1),
                                    nn.BatchNorm3d(filters[-1]*4),
                                    nn.ReLU(),
                                    )
        self.pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        # self.pool = nn.MaxPool3d(kernel_size=(5, 5, 5))
        
        self.output_layer1 = nn.Linear((filters[-1]*4)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
       
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.fusion(out)
        
        # Apply global average pooling
        out = self.pool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        out = self.output_layer1(out)
        output = self.output_layer2(out)
        
        # output = torch.sigmoid(out)
        
        return output
    
    
class Standard_ResNet_multimodal_wt_reduction(nn.Module):
    '''
    This model uses a ResNet to encode DCE and DWIADC, and then concatenate, then perform depthwise conv, then the fully connected layers.
    '''
    
    def __init__(self, num_channel1=3, num_channel2=5, filters=[16, 32, 64], num_classes=3, if_dropout=False):
        super(Standard_ResNet_multimodal_wt_reduction, self).__init__()
                
        self.Res_branch1 = Standard_ResNet_branch_wt_reduction(channel=num_channel1, filters=filters, if_dropout=if_dropout)
        self.Res_branch2 = Standard_ResNet_branch_wt_reduction(channel=num_channel2, filters=filters, if_dropout=if_dropout)
        
        if if_dropout:  
            self.Depth_conv_layer = DepthwiseSeparableConv_dropout(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)
        else:        
            self.Depth_conv_layer = DepthwiseSeparableConv(nin = filters[-1]*2, kernels_per_layer = 2, nout=filters[-1]*2*2)

        self.avgpool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        self.output_layer1 = nn.Linear((filters[-1]*2*2)*4*4*4, 1024)
        self.output_layer2 = nn.Linear(1024, num_classes)

   
    def forward(self, x1, x2):
      
        out1 = self.Res_branch1(x1)  # From ResNet branch 1
        out2 = self.Res_branch2(x2)  # From ResNet branch 2
        
        # Concatenate outputs along the channel dimension (dim=1 for NCHWD format)
        out = torch.cat((out1, out2), dim=1)
        
        out = self.Depth_conv_layer(out)
        
        # Apply global average pooling
        out = self.avgpool(out)
        
        # Flatten the output to feed into fully connected layers
        out = torch.flatten(out, 1)
        
        # Pass through fully connected layers
        out = self.output_layer1(out)
        output = self.output_layer2(out)
        
        # output = torch.sigmoid(out)
                
        return output
    
