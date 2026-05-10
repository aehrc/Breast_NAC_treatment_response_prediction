import sys
import torch

def test_model (dataLoader, model, sequences, device):
      
    preds = []
    with torch.no_grad():
    
        for n, (image, meta_data, _) in enumerate(dataLoader):        
            '''
            Unpack the data and start testing
            '''            
            image = image.to(device)
            meta_data = meta_data.to(device)
            
            if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
            
                img_input_1 = image[:, :len(sequences['DCE']), :, :, :]
                img_input_2 = image[:, len(sequences['DCE']):, :, :, :]
                
                pred = model(img_input_1, img_input_2, meta_data)       
                
            elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
                
                pred = model(image, meta_data)  
                
            elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
                
                pred = model(image, meta_data)  
                
            pred = torch.sigmoid(pred)
            preds = preds + list(pred.detach().cpu().numpy()[:,0])
            
    return preds

def assign_value_to_key (Dict, keys, content):
    
    for i, k in enumerate(keys):
        Dict[k] = list(content[:, i])
        
    return Dict