import torch
import torch.nn as nn
import open_clip
import torchvision.models as models

class FoodScoringModel(nn.Module):
    def __init__(self, unfreeze_resnet=True, unfreeze_clip_layers=2):
        super(FoodScoringModel, self).__init__()
        
        # ==========================================
        # 1. ตาซ้าย: CLIP (ViT-B-16) - มองความสวยงามเชิงศิลป์
        # ==========================================
        clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
        self.clip_model = clip_model
        
        # แช่แข็งพารามิเตอร์ทั้งหมดก่อน
        for param in self.clip_model.parameters():
            param.requires_grad = False
            
        # ปลดล็อกเฉพาะ Layer ท้ายๆ ตามที่กำหนด (Default = 2 layers)
        if unfreeze_clip_layers > 0:
            for param in self.clip_model.visual.transformer.resblocks[-unfreeze_clip_layers:].parameters():
                param.requires_grad = True

        # ==========================================
        # 2. ตาขวา: ResNet50 - มองพื้นผิวและ Texture อาหาร
        # ==========================================
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # ตัดส่วน Classifier (fc) ทิ้งเพื่อให้ได้ Raw Features (2048 dims)
        self.resnet.fc = nn.Identity() 
        
        if unfreeze_resnet:
            for param in self.resnet.parameters():
                param.requires_grad = True

        # ==========================================
        # 3. ตัวปรับสมดุลสัญญาณ (Signal Normalization)
        # ==========================================
        # ใช้ LayerNorm เพื่อปรับสเกลข้อมูลให้เหมาะสมต่อการเรียนรู้ (Mean=0, Var=1)
        self.ln_clip = nn.LayerNorm(512)
        self.ln_resnet = nn.LayerNorm(2048)

        # ==========================================
        # 4. สมองส่วนตัดสินใจ (Decision Head)
        # ==========================================
        self.head = nn.Sequential(
            nn.Linear(2560, 512), # 512 (CLIP) + 2048 (ResNet) = 2560
            nn.GELU(),            # ใช้ GELU แทน ReLU เพื่อการไหลของ Gradient ที่ดีกว่า
            nn.Dropout(0.3),
            nn.Linear(512, 1)     # พ่นคะแนนความสวยออกมาเป็นค่าเดียว
        )

    def forward(self, x):
        # ดึงฟีเจอร์จาก CLIP (ต้องแปลงเป็น float เผื่อกรณีใช้ Half Precision)
        feat_clip = self.clip_model.encode_image(x).float()
        feat_clip = self.ln_clip(feat_clip)
        
        # ดึงฟีเจอร์จาก ResNet
        feat_resnet = self.resnet(x)
        feat_resnet = self.ln_resnet(feat_resnet)
        
        # รวมร่างฟีเจอร์ (Feature Fusion)
        combined = torch.cat((feat_clip, feat_resnet), dim=1)
        
        # ส่งให้สมองส่วนตัดสินใจ
        return self.head(combined).squeeze(1)