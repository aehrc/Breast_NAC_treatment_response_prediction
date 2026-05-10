import torch

def test_model (dataLoader, model, sequences, device):
      
    preds = []
    with torch.no_grad():
    
        for n, (image, _) in enumerate(dataLoader):
        
            '''
            Unpack the data and start testing
            '''
            
            image = image.to(device)
            
            if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
                
                input_1 = image[:, :len(sequences['DCE']), :, :, :]
                input_2 = image[:, len(sequences['DCE']):, :, :, :]
                
                _, pred = model(input_1, input_2)       
                
            elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
                
                _, pred = model(image)   
                
            elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
                
                _, pred = model(image) 
                
            pred = torch.sigmoid(pred)
            preds = preds + list(pred.detach().cpu().numpy()[:,0])
            
    return preds

def assign_value_to_key (Dict, keys, content):
    
    for i, k in enumerate(keys):
        Dict[k] = list(content[:, i])
        
    return Dict