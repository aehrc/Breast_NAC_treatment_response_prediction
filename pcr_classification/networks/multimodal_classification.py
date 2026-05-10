import torch
import torch.nn as nn
from networks.resnet import (Standard_ResNet_singlemodal_Pooling, Standard_ResNet_multimodal_Pooling,
                            Standard_ResNet_multimodal_Pooling_image_attribution_study)
                                 
from networks.swinViT import Standard_SwinViT_three_layer_singlemodal, Standard_SwinViT_three_layer_multimodal
                            
from networks.ConNeXt import (Standard_ConvNeXt_singlemodal,
                              Standard_ConvNeXt_multimodal)
                    
from networks.ConNeXt_batchnorm import (Standard_ConvNeXt_batchnorm_singlemodal,
                                        Standard_ConvNeXt_batchnorm_multimodal)

from networks.meta_data_encoder import MetadataEncoder

class Multimodal_pcr_classifier_single_image_sequence(nn.Module):
    def __init__(self, img_enc_name, img_enc_channel=1, img_enc_filters=[16, 32, 64], 
                 meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                 num_classes=1, if_dropout=False):
        super(Multimodal_pcr_classifier_single_image_sequence, self).__init__()
       
        self.model_functions = {
            "Standard_ResNet_singlemodal_Pooling": Standard_ResNet_singlemodal_Pooling,    
            "Standard_SwinViT_three_layer_singlemodal": Standard_SwinViT_three_layer_singlemodal,
            "Standard_ConvNeXt_singlemodal": Standard_ConvNeXt_singlemodal,   
            "Standard_ConvNeXt_batchnorm_singlemodal": Standard_ConvNeXt_batchnorm_singlemodal,
        }
                
        self.img_enc_model_function = self.model_functions.get(img_enc_name)
        self.img_enc_model  = self.img_enc_model_function(num_channel=img_enc_channel, 
                                             filters=[16, 32, 64, 128],
                                             num_classes=num_classes, if_dropout=if_dropout)
        
        self.metadata_enc_model = MetadataEncoder(input_dim=meta_data_enc_input_dim, latent_dim=meta_data_enc_latent_dim)
        
        self.fusion_layer = nn.Linear(1024 + meta_data_enc_latent_dim, 512)
        self.output_layer = nn.Linear(512, num_classes)
        
    def forward(self, img_input, meta_data_input):
        
        img_enc_output, _ = self.img_enc_model(img_input)
        
        meta_enc_output = self.metadata_enc_model(meta_data_input)
        
        comb = torch.cat((img_enc_output, meta_enc_output), dim=1)
        
        fusion = self.fusion_layer(comb) 
        
        output = self.output_layer(fusion)
        
        return output
    

class Multimodal_pcr_classifier_multi_image_sequences(nn.Module):
    def __init__(self, img_enc_name, img_enc_channel1=1, img_enc_channel2=1, img_enc_filters=[16, 32, 64], 
                 meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                 num_classes=1, if_dropout=False):
        super(Multimodal_pcr_classifier_multi_image_sequences, self).__init__()
    
        # Mapping of model types to functions
        self.model_functions = {
            "Standard_ResNet_multimodal_Pooling": Standard_ResNet_multimodal_Pooling,     
            "Standard_SwinViT_three_layer_multimodal": Standard_SwinViT_three_layer_multimodal,
            "Standard_ConvNeXt_multimodal": Standard_ConvNeXt_multimodal,
            "Standard_ConvNeXt_batchnorm_multimodal": Standard_ConvNeXt_batchnorm_multimodal,
        }
                
        self.img_enc_model_function = self.model_functions.get(img_enc_name)
        self.img_enc_model  = self.img_enc_model_function(num_channel1=img_enc_channel1, num_channel2=img_enc_channel2, 
                                             filters=[16, 32, 64, 128],
                                             num_classes=num_classes, if_dropout=if_dropout)
        
        self.metadata_enc_model = MetadataEncoder(input_dim=meta_data_enc_input_dim, latent_dim=meta_data_enc_latent_dim)
        
        self.fusion_layer = nn.Linear(1024 + meta_data_enc_latent_dim, 512)
        self.output_layer = nn.Linear(512, num_classes)
        
    def forward(self, img_input1, img_input2, meta_data_input):
        
        img_enc_output, _ = self.img_enc_model(img_input1, img_input2)
        
        meta_enc_output = self.metadata_enc_model(meta_data_input)
        
        comb = torch.cat((img_enc_output, meta_enc_output), dim=1)
        
        fusion = self.fusion_layer(comb) 
        
        output = self.output_layer(fusion)
        
        return output


class Multimodal_pcr_classifier_multi_image_sequences_sequence_attribution(nn.Module):
    def __init__(self, img_enc_name, img_enc_channel1=1, img_enc_channel2=1, img_enc_filters=[16, 32, 64], 
                 meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                 num_classes=1, if_dropout=False):
        super(Multimodal_pcr_classifier_multi_image_sequences_sequence_attribution, self).__init__()
    
        # Mapping of model types to functions
        self.model_functions = {
            "Standard_ResNet_multimodal_Pooling_image_attribution_study": Standard_ResNet_multimodal_Pooling_image_attribution_study,       
            "Standard_SwinViT_three_layer_multimodal": Standard_SwinViT_three_layer_multimodal,
            "Standard_ConvNeXt_multimodal": Standard_ConvNeXt_multimodal,
            "Standard_ConvNeXt_batchnorm_multimodal": Standard_ConvNeXt_batchnorm_multimodal,
        }
                
        self.img_enc_model_function = self.model_functions.get(img_enc_name)
        self.img_enc_model  = self.img_enc_model_function(num_channel1=img_enc_channel1, num_channel2=img_enc_channel2, 
                                             filters=[16, 32, 64, 128],
                                             num_classes=num_classes, if_dropout=if_dropout)
        
        self.metadata_enc_model = MetadataEncoder(input_dim=meta_data_enc_input_dim, latent_dim=meta_data_enc_latent_dim)
        
        self.fusion_layer = nn.Linear(1024 + meta_data_enc_latent_dim, 512)
        self.output_layer = nn.Linear(512, num_classes)
        
    def forward(self, img_input1, img_input2, meta_data_input):
        
        img_enc_output, _, dce_feat, dwi_feat = self.img_enc_model(img_input1, img_input2)
        
        meta_enc_output = self.metadata_enc_model(meta_data_input)
        
        comb = torch.cat((img_enc_output, meta_enc_output), dim=1)
        
        fusion = self.fusion_layer(comb) 
        
        output = self.output_layer(fusion)
        
        return output, dce_feat, dwi_feat, meta_enc_output
    

class DCEAttributionWrapper(nn.Module):
    def __init__(self, model, fixed_dwi, fixed_meta):
        super().__init__()
        self.model = model
        self.fixed_dwi = fixed_dwi
        self.fixed_meta = fixed_meta

    def forward(self, dce_input):
        output = self.model(dce_input, self.fixed_dwi, self.fixed_meta)
        return output

class DWIAttributionWrapper(nn.Module):
    def __init__(self, model, fixed_dce, fixed_meta):
        super().__init__()
        self.model = model
        self.fixed_dce = fixed_dce
        self.fixed_meta = fixed_meta

    def forward(self, dwi_input):
        output = self.model(self.fixed_dce, dwi_input, self.fixed_meta)
        return output

class MetaAttributionWrapper(nn.Module):
    def __init__(self, model, fixed_dce, fixed_dwi):
        super().__init__()
        self.model = model
        self.fixed_dce = fixed_dce
        self.fixed_dwi = fixed_dwi

    def forward(self, meta_input):
        output = self.model(self.fixed_dce, self.fixed_dwi, meta_input)
        return output
