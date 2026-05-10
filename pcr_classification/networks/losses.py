import torch
import torch.nn.functional as F

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
       
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)  # Probability of the correct class
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss

# Usage
# focal_loss = FocalLoss(alpha=0.25, gamma=2)
# logits = model(inputs)  # Ensure model outputs logits
# loss = focal_loss(logits, targets)



class TopKLoss(torch.nn.Module):
    def __init__(self, k=5, reduction='mean'):
        '''
        when batch size < k, it will be the same as BCE loss
        '''
        super(TopKLoss, self).__init__()
        self.k = k
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Compute Binary Cross-Entropy loss per sample
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Flatten the losses if they are not already in 1D
        BCE_loss = BCE_loss.view(-1)
        
        # Dynamically adjust k to be at most the number of samples in the current batch
        current_k = min(self.k, BCE_loss.size(0))
        
        # Get the top-k loss values
        topk_loss, _ = torch.topk(BCE_loss, current_k)
        
        if self.reduction == 'mean':
            return topk_loss.mean()
        elif self.reduction == 'sum':
            return topk_loss.sum()
        else:
            return topk_loss
        

class WeightedTopKLoss(torch.nn.Module):
    def __init__(self, k, pos_weight=3.0):
        super(WeightedTopKLoss, self).__init__()
        self.k = k
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        # Calculate weighted binary cross-entropy loss
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none', pos_weight=torch.tensor([self.pos_weight]).to(inputs.device))
        
        # Flatten the loss to handle top-k selection
        BCE_loss = BCE_loss.view(-1)
        
        # Dynamically adjust k to the number of samples in the current batch
        current_k = min(self.k, BCE_loss.size(0))
        
        # Select top-k losses
        topk_loss, _ = torch.topk(BCE_loss, current_k)
        return topk_loss.mean()


# Usage
# topk_loss = TopKLoss(k=5)  # Choose top 5 losses
# logits = model(inputs)  # Ensure model outputs logits
# loss = topk_loss(logits, targets)

class BinaryCrossEntropyLoss(torch.nn.Module):
    def __init__(self, reduction='mean', pos_weight=None):
        """
        Custom BCE Loss with optional positive class weighting and reduction options.
        
        Args:
            reduction (str): Specifies the reduction to apply to the output: 
                             'none' | 'mean' | 'sum'.
            pos_weight (torch.Tensor, optional): A weight of positive examples. 
                                                 Useful for unbalanced datasets.
        """
        super(BinaryCrossEntropyLoss, self).__init__()
        self.reduction = reduction
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        """
        Forward pass for BCE loss calculation.
        
        Args:
            inputs (torch.Tensor): Logits (raw scores) from the model, without 
                                   a sigmoid activation applied.
            targets (torch.Tensor): Ground truth binary labels (0s and 1s).
        
        Returns:
            torch.Tensor: Computed BCE loss.
        """
        return F.binary_cross_entropy_with_logits(
            inputs, targets, weight=None, pos_weight=self.pos_weight, reduction=self.reduction
        )

class AUROCLoss(torch.nn.Module):
    def __init__(self):
        super(AUROCLoss, self).__init__()

    def forward(self, y_pred, y_true):
        # Apply sigmoid to convert logits to probabilities
        y_pred = torch.sigmoid(y_pred)
        
        pos_pred = y_pred[y_true == 1]
        neg_pred = y_pred[y_true == 0]

        if pos_pred.numel() == 0 or neg_pred.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        diff = pos_pred.view(-1, 1) - neg_pred.view(1, -1)
        loss = 1 - torch.sigmoid(diff).mean()

        return loss
    
class HingeAUC(torch.nn.Module):
    def __init__(self, margin=1.0):
        super(HingeAUC, self).__init__()
        self.margin = margin

    def forward(self, y_pred, y_true):
        # Apply sigmoid to convert logits to probabilities
        y_pred = torch.sigmoid(y_pred)
        
        pos_pred = y_pred[y_true == 1]
        neg_pred = y_pred[y_true == 0]

        if pos_pred.numel() == 0 or neg_pred.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        diff = self.margin - (pos_pred.view(-1, 1) - neg_pred.view(1, -1))
        loss = torch.clamp(diff, min=0).mean()

        return loss
    
class ROCAUCSurrogateLoss(torch.nn.Module):
    def __init__(self):
        super(ROCAUCSurrogateLoss, self).__init__()

    def forward(self, y_pred, y_true):
        # Apply sigmoid to convert logits to probabilities
        y_pred = torch.sigmoid(y_pred)
        
        pos_pred = y_pred[y_true == 1]
        neg_pred = y_pred[y_true == 0]

        if pos_pred.numel() == 0 or neg_pred.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        diff = pos_pred.view(-1, 1) - neg_pred.view(1, -1)
        prob = torch.sigmoid(diff)
        loss = 1 - prob.mean()

        return loss

class SquaredHingeAUC(torch.nn.Module):
    def __init__(self, margin=1.0):
        super(SquaredHingeAUC, self).__init__()
        self.margin = margin

    def forward(self, y_pred, y_true):
        # Apply sigmoid to convert logits to probabilities
        y_pred = torch.sigmoid(y_pred)
        
        pos_pred = y_pred[y_true == 1]
        neg_pred = y_pred[y_true == 0]

        if pos_pred.numel() == 0 or neg_pred.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        diff = self.margin - (pos_pred.view(-1, 1) - neg_pred.view(1, -1))
        loss = torch.clamp(diff, min=0) ** 2

        return loss.mean()
    
class APLoss(torch.nn.Module):
    def __init__(self):
        super(APLoss, self).__init__()

    def forward(self, y_pred, y_true):
        # Apply sigmoid to convert logits to probabilities
        y_pred = torch.sigmoid(y_pred)
        
        pos_pred = y_pred[y_true == 1]
        neg_pred = y_pred[y_true == 0]

        if pos_pred.numel() == 0 or neg_pred.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        diff = pos_pred.view(-1, 1) - neg_pred.view(1, -1)
        prob = torch.sigmoid(diff)
        loss = 1 - prob.mean()

        return loss

class CombinedBCELossAUROCLoss(torch.nn.Module):
    def __init__(self, bce_weight=1.0, auroc_weight=1.0):
        super(CombinedBCELossAUROCLoss, self).__init__()
        self.bce_loss = torch.nn.BCEWithLogitsLoss()  # BCE with logits
        self.auroc_loss = AUROCLoss()  # Assuming AUROCLoss is defined elsewhere
        self.bce_weight = bce_weight
        self.auroc_weight = auroc_weight

    def forward(self, predictions, targets):
        # Calculate each individual loss
        bce = self.bce_loss(predictions, targets)
        auroc = self.auroc_loss(predictions, targets)
        
        # Return the weighted sum of BCE and AUROC losses
        return self.bce_weight * bce + self.auroc_weight * auroc
        
class CombinedFocalLossAUROCLoss(torch.nn.Module):
    def __init__(self, focal_weight=1.0, auroc_weight=1.0):
        super(CombinedFocalLossAUROCLoss, self).__init__()
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2)  # BCE with logits
        self.auroc_loss = AUROCLoss()  # Assuming AUROCLoss is defined elsewhere
        self.focal_weight = focal_weight
        self.auroc_weight = auroc_weight

    def forward(self, predictions, targets):
        # Calculate each individual loss
        focal = self.focal_loss(predictions, targets)
        auroc = self.auroc_loss(predictions, targets)
        
        # Return the weighted sum of BCE and AUROC losses
        return self.focal_weight * focal + self.auroc_weight * auroc
    
class CombinedTopKLossAUROCLoss(torch.nn.Module):
    def __init__(self, topk_weight=1.0, auroc_weight=1.0):
        super(CombinedTopKLossAUROCLoss, self).__init__()
        self.topk_loss = TopKLoss(k=4)
        self.auroc_loss = AUROCLoss()  # Assuming AUROCLoss is defined elsewhere
        self.topk_weight = topk_weight
        self.auroc_weight = auroc_weight

    def forward(self, predictions, targets):
        # Calculate each individual loss
        topk = self.topk_loss(predictions, targets)
        auroc = self.auroc_loss(predictions, targets)
        
        # Return the weighted sum of BCE and AUROC losses
        return self.topk_weight * topk + self.auroc_weight * auroc
