'''
Adapted from https://github.com/rishikksh20/ResUnet
'''

import torch
import torch.nn as nn

'''
The original residual conv block
'''
class ResidualConv(nn.Module):
    def __init__(self, input_dim, output_dim, stride, padding):
        super(ResidualConv, self).__init__()

        self.conv_block = nn.Sequential(
            nn.BatchNorm3d(input_dim),
            nn.ReLU(),
            nn.Conv3d(
                input_dim, output_dim, kernel_size=3, stride=stride, padding=padding
            ),
            nn.BatchNorm3d(output_dim),
            nn.ReLU(),
            nn.Conv3d(output_dim, output_dim, kernel_size=3, padding=1),
        )
        self.conv_skip = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm3d(output_dim),
        )

    def forward(self, x):

        return self.conv_block(x) + self.conv_skip(x)
'''
The original residual conv block with dropout
'''
class ResidualConv_dropout(nn.Module):
    def __init__(self, input_dim, output_dim, stride, padding, dropout_prob=0.2):
        super(ResidualConv_dropout, self).__init__()

        self.conv_block = nn.Sequential(
            nn.BatchNorm3d(input_dim),
            nn.ReLU(),
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm3d(output_dim),
            nn.ReLU(),
            nn.Dropout3d(p=dropout_prob),  # Dropout layer added here
            nn.Conv3d(output_dim, output_dim, kernel_size=3, padding=1),
        )
        self.conv_skip = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm3d(output_dim),
        )

    def forward(self, x):
        return self.conv_block(x) + self.conv_skip(x)

'''
Depthwise conv
'''    
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, nin, kernels_per_layer, nout): 
        
        super(DepthwiseSeparableConv, self).__init__() 
       
        self.depthwise = nn.Conv3d(nin, nin * kernels_per_layer, kernel_size=3, padding=1, groups=nin) 
        self.pointwise = nn.Conv3d(nin * kernels_per_layer, nout, kernel_size=1) 
      
        self.bn = nn.BatchNorm3d(nout)
        self.relu = nn.ReLU()
       
    def forward(self, x): 
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)  # Optional: Add batch normalization
        out = self.relu(out)  # Optional: Add ReLU activation
        return out
    
class DepthwiseSeparableConv_dropout(nn.Module):
    def __init__(self, nin, kernels_per_layer, nout, dropout_prob=0.2): 
        super(DepthwiseSeparableConv_dropout, self).__init__() 
        
        self.depthwise = nn.Conv3d(nin, nin * kernels_per_layer, kernel_size=3, padding=1, groups=nin) 
        self.pointwise = nn.Conv3d(nin * kernels_per_layer, nout, kernel_size=1) 
      
        self.bn = nn.BatchNorm3d(nout)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout3d(p=dropout_prob)  # Dropout layer added here

    def forward(self, x): 
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)  
        out = self.relu(out)
        out = self.dropout(out)  # Apply dropout after ReLU
        return out

    
'''
The standard residual conv block
'''    
class StandardResidualConv(nn.Module):
    def __init__(self, input_dim, output_dim, stride=2, padding=1):
        super(StandardResidualConv, self).__init__()
        
        # Main path (two 3x3 convolutions with BatchNorm and ReLU)
        self.conv_block = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm3d(output_dim),
            nn.ReLU(),
            nn.Conv3d(output_dim, output_dim, kernel_size=3, padding=padding),
            nn.BatchNorm3d(output_dim)
        )
        
       
        self.conv_skip = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),  
            nn.BatchNorm3d(output_dim)
        )
        
        # Final ReLU after adding the residual
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv_block(x)  # Main path
        skip = self.conv_skip(x)  # Skip connection
        return self.relu(out + skip)  # Final ReLU after addition

'''
The standard residual conv block with dropout
''' 
class StandardResidualConv_dropout(nn.Module):
    def __init__(self, input_dim, output_dim, stride=2, padding=1, dropout_prob=0.2):
        super(StandardResidualConv_dropout, self).__init__()
        
        # Main path (two 3x3 convolutions with BatchNorm, ReLU, and Dropout)
        self.conv_block = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm3d(output_dim),
            nn.ReLU(),
            nn.Dropout3d(p=dropout_prob),  # Dropout added here
            nn.Conv3d(output_dim, output_dim, kernel_size=3, padding=padding),
            nn.BatchNorm3d(output_dim),
            nn.ReLU(),
            nn.Dropout3d(p=dropout_prob)  # Dropout added after second ReLU
        )
        
       
        self.conv_skip = nn.Sequential(
            nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm3d(output_dim)
        )
        
        # Final ReLU after adding the residual
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv_block(x)  # Main path
        skip = self.conv_skip(x)  # Skip connection
        return self.relu(out + skip)  # Final ReLU after addition

class SequenceReductionSE(nn.Module):
    def __init__(self, in_channels=1, num_sequences=4, reduction_ratio=4):
        super(SequenceReductionSE, self).__init__()
        self.fc1 = nn.Linear(num_sequences * in_channels, num_sequences * in_channels // reduction_ratio)
        self.fc2 = nn.Linear(num_sequences * in_channels // reduction_ratio, num_sequences * in_channels)
        self.in_channels = in_channels
        self.num_sequences = num_sequences
        
    def forward(self, seq_features):
        combined_features = torch.cat(seq_features, dim=1)  # Shape: (batch, num_sequences * in_channels, D, H, W)
        pooled_features = combined_features.mean(dim=(-1, -2, -3))  # Global average pooling
        excitation = torch.relu(self.fc1(pooled_features))
        attention_weights = torch.sigmoid(self.fc2(excitation)).view(-1, self.num_sequences, self.in_channels, 1, 1, 1)
        
        # Apply attention weights to each sequence feature
        weighted_features = [seq * attention_weights[:, i, :, :, :, :] for i, seq in enumerate(seq_features)]
        reduced_features = sum(weighted_features)
        return reduced_features
    
def reduce_sequences_maxpool(seq_features):
    # Stack along a new dimension and perform max pooling across sequences
    stacked_features = torch.stack(seq_features, dim=1)  # Shape: (batch, num_sequences, channels, D, H, W)
    reduced_features, _ = torch.max(stacked_features, dim=1)  # Shape: (batch, channels, D, H, W)
    return reduced_features

class SequenceReductionAttention(nn.Module):
    def __init__(self, in_channels=16, num_sequences=4):
        super(SequenceReductionAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),  # Pool each sequence to a single value
            nn.Conv3d(num_sequences * in_channels, num_sequences, kernel_size=1),
            nn.Softmax(dim=1)  # Weights for each sequence
        )

    def forward(self, seq_features):
        # Concatenate along channel dimension
        combined_features = torch.cat(seq_features, dim=1)  # Shape: (batch, num_sequences * in_channels, D, H, W)
        attention_weights = self.attention(combined_features)  # Shape: (batch, num_sequences, 1, 1, 1)
        
        # Apply attention weights and sum across sequences
        weighted_features = [seq * attention_weights[:, i:i+1] for i, seq in enumerate(seq_features)]
        reduced_features = sum(weighted_features)
        return reduced_features


class SequenceReduction1x1Conv(nn.Module):
    def __init__(self, in_channels_per_seq=16, num_sequences=4, reduced_channels=16):
        super(SequenceReduction1x1Conv, self).__init__()
        self.conv1x1 = nn.Conv3d(
            in_channels=num_sequences * in_channels_per_seq, 
            out_channels=reduced_channels, 
            kernel_size=1
        )

    def forward(self, seq_features):
        # Concatenate along channel dimension
        combined_features = torch.cat(seq_features, dim=1)  # Shape: (batch, num_sequences * in_channels_per_seq, D, H, W)
        reduced_features = self.conv1x1(combined_features)   # Shape: (batch, reduced_channels, D, H, W)
        return reduced_features
    

class SequenceSelectionModel(nn.Module):
    def __init__(self, num_sequences=4, in_channels=1, out_channels=16, reduction=4, final_reduced_channel = 1):
        super(SequenceSelectionModel, self).__init__()
        
        # Grouped convolution: separate convolution per sequence
        self.grouped_conv = nn.Conv3d(
            in_channels=num_sequences * in_channels,
            out_channels=num_sequences * out_channels,
            kernel_size=3,
            padding=1,
            groups=num_sequences
        )

        # Channel selection with Squeeze-and-Excitation (SE) block
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),  # Global average pooling per sequence
            nn.Conv3d(num_sequences * out_channels, num_sequences * out_channels // reduction, kernel_size=1),
            nn.ReLU(),
            nn.Conv3d(num_sequences * out_channels // reduction, num_sequences * out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
       
        self.reduce_layer = nn.Sequential(nn.Conv3d(num_sequences * out_channels, final_reduced_channel, kernel_size=1),
                                          nn.BatchNorm3d(final_reduced_channel))

        
    def forward(self, x):
        # Grouped convolution for independent feature extraction
        features = self.grouped_conv(x)

        # Apply SE block for channel selection
        weights = self.se_block(features)
        selected_features = features * weights  # Element-wise multiplication to apply selection
        
        output = self.reduce_layer(selected_features)
        # Optionally, sum along sequence dimension or flatten
        # selected_features = torch.sum(selected_features, dim=1)  # Summing or combining features from each sequence
        
        return output


