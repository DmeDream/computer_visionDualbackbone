import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedBradleyTerryLoss(nn.Module):
    def __init__(self):
        super(WeightedBradleyTerryLoss, self).__init__()

    def forward(self, sA, sB, vA, vB, weights):
        logit_diff = sA - sB  # ความต่างของคะแนนที่โมเดลทาย
        target_prob = vA / (vA + vB + 1e-8)  # ความน่าจะเป็นเป้าหมายจากข้อมูลดิบ
        
        # ใช้ BCE กับ logit difference บีบให้ตรงกับ target_prob
        loss = F.binary_cross_entropy_with_logits(logit_diff, target_prob, reduction='none')
        return (loss * weights).mean()