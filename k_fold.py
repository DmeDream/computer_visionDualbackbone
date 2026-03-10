import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import torchvision.transforms as transforms
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from model import FoodScoringModel
from dataset import PairDataset
from loss import WeightedBradleyTerryLoss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    df = pd.read_csv("combined_dataset.csv")
    
    # --- Smart Column Mapping ---
    all_cols = df.columns.tolist()
    img_cols = sorted([c for c in all_cols if 'image' in str(c).lower()])
    vote_cols = sorted([c for c in all_cols if 'vote' in str(c).lower()])
    menu_cols = [c for c in all_cols if 'menu' in str(c).lower()]
    
    df = df.rename(columns={
        img_cols[0]: 'image_1', img_cols[1]: 'image_2',
        vote_cols[0]: 'vote_1', vote_cols[1]: 'vote_2',
        menu_cols[0]: 'menu'
    })

    # --- Clean Data Pipeline (ไร้ Augmentation กวนใจ) ---
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    ])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    BATCH_SIZE = 6 
    accumulation_steps = 8 # สะสมให้ได้ Batch 24
    img_root = "D:/Machine_Vision/image_id"

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"\n================ Fold {fold+1} | Clean Pipeline & Metric Split ================")
        
        train_loader = DataLoader(
            PairDataset(df.iloc[train_idx], img_root, train_transform), 
            batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            PairDataset(df.iloc[val_idx], img_root, val_transform), 
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        model = FoodScoringModel().to(device)
        criterion = WeightedBradleyTerryLoss()
        
        optimizer = torch.optim.Adam([
            {'params': model.head.parameters(), 'lr': 5e-4},    
            {'params': model.resnet.parameters(), 'lr': 1e-5},  
            {'params': model.clip_model.parameters(), 'lr': 1e-6} 
        ], weight_decay=1e-3)
        
        # ยืด T_max เพื่อไม่ให้ LR เด้งกลับ
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30) 

        best_acc = 0
        patience = 20
        counter = 0

        for epoch in range(30):
            model.train()
            total_loss = 0
            
            optimizer.zero_grad() 
            
            for i, (img_A, img_B, v1, v2, w) in enumerate(train_loader):
                img_A, img_B = img_A.to(device), img_B.to(device)
                v1, v2, w = v1.to(device), v2.to(device), w.to(device)
                
                sA, sB = model(img_A), model(img_B)
                
                loss = criterion(sA, sB, v1, v2, w) / accumulation_steps
                loss.backward()
                
                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()
                
                total_loss += loss.item() * accumulation_steps
            
            scheduler.step()
            
            # --- เริ่มกระบวนการแยก Evaluate ---
            model.eval()
            survey_correct, survey_total = 0, 0
            ig_correct, ig_total = 0, 0
            
            with torch.no_grad():
                for img_A, img_B, v1, v2, _ in val_loader:
                    img_A, img_B = img_A.to(device), img_B.to(device)
                    v1, v2 = v1.to(device), v2.to(device)
                    
                    sA, sB = model(img_A), model(img_B)
                    preds = (sA > sB).float()
                    targets = (v1 > v2).float()
                    
                    correct_batch = (preds == targets)
                    
                    # แยกกลุ่มด้วยผลรวมโหวต
                    total_votes = v1 + v2
                    
                    # 1. กลุ่ม Survey (โหวตไม่เท่ากับ 10.0)
                    survey_mask = (total_votes != 10.0)
                    survey_correct += correct_batch[survey_mask].sum().item()
                    survey_total += survey_mask.sum().item()
                    
                    # 2. กลุ่ม IG (โหวตรวมเท่ากับ 10.0)
                    ig_mask = (total_votes == 10.0)
                    ig_correct += correct_batch[ig_mask].sum().item()
                    ig_total += ig_mask.sum().item()

            survey_acc = survey_correct / survey_total if survey_total > 0 else 0
            ig_acc = ig_correct / ig_total if ig_total > 0 else 0
            val_acc = (survey_correct + ig_correct) / (survey_total + ig_total) if (survey_total + ig_total) > 0 else 0
            
            custom_score = (survey_acc * 0.8) + (ig_acc * 0.2)

            print(f"Epoch {epoch+1:02d} | Loss: {total_loss/len(train_loader):.4f} | T-Acc: {val_acc:.4f} | Surv-Acc: {survey_acc:.4f} | IG-Acc: {ig_acc:.4f}")

            # ⚠️ บันทึกโมเดลโดยใช้คะแนนจากมนุษย์ (Survey) เป็นตัวตัดสินใจหลัก
            # บันทึกโมเดลโดยใช้คะแนนแบบผสม
            if custom_score > best_acc:
                best_acc = custom_score
                counter = 0
                torch.save(model.state_dict(), f"best_model_fold_{fold+1}.pth")
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early Stopping triggered at Epoch {epoch+1}")
                    break

if __name__ == '__main__':
    main()