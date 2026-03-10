import torch
import pandas as pd
import os
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from model import FoodScoringModel 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. ตั้งค่า Path
# ==========================================
BASE_DIR = "Internet_Test_Data"          
CSV_PATH = os.path.join(BASE_DIR, "internet_test_pairs.csv")
MODEL_PATHS = [f"best_model_fold_{i+1}.pth" for i in range(3)]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def predict():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Not found CSV at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    models = []
    
    print(f"Loading models on {DEVICE}...")
    for path in MODEL_PATHS:
        if os.path.exists(path):
            m = FoodScoringModel(unfreeze_resnet=True).to(DEVICE)
            m.load_state_dict(torch.load(path, map_location=DEVICE))
            m.eval()
            models.append(m)
    
    results = []
    confidences = [] # เก็บค่าความมั่นใจ
    correct_count = 0
    total_valid = 0

    print("\nStarting Inference with Confidence Score...")
    
    with torch.no_grad():
        for i, row in df.iterrows():
            try:
                img1_path = os.path.join(BASE_DIR, row['Image 1'])
                img2_path = os.path.join(BASE_DIR, row['Image 2'])
                
                img_A = transform(Image.open(img1_path).convert("RGB")).unsqueeze(0).to(DEVICE)
                img_B = transform(Image.open(img2_path).convert("RGB")).unsqueeze(0).to(DEVICE)
                
                # TTA: Flip
                img_A_flip = torch.flip(img_A, [3])
                img_B_flip = torch.flip(img_B, [3])

                raw_score_A, raw_score_B = 0, 0
                for m in models:
                    raw_score_A += m(img_A).item() + m(img_A_flip).item()
                    raw_score_B += m(img_B).item() + m(img_B_flip).item()
                
                # เฉลี่ยคะแนน (5 models * 2 TTA = 10)
                avg_score_A = raw_score_A / (len(models) * 2)
                avg_score_B = raw_score_B / (len(models) * 2)

                # คำนวณความมั่นใจ (ใช้ Sigmoid ของส่วนต่างคะแนน)
                # ยิ่งต่างกันมาก Confidence จะวิ่งเข้าใกล้ 100%
                diff = abs(avg_score_A - avg_score_B)
                conf = sigmoid(diff) * 100 
                
                pred = 1 if avg_score_A > avg_score_B else 2
                results.append(pred)
                confidences.append(conf)

                if pred == row['Answer']:
                    correct_count += 1
                total_valid += 1
                
                # Print รายคู่พร้อมความมั่นใจ
                status = "PASS" if pred == row['Answer'] else "FAIL"
                print(f"Pair {i+1:02d}: Pred={pred} | Conf={conf:.2f}% | Result={status}")

            except Exception as e:
                print(f" Skipping pair {i}: {e}")
                results.append(None)
                confidences.append(None)

    # --- สรุปผล ---
    print("\n" + "="*45)
    if total_valid > 0:
        accuracy = (correct_count / total_valid) * 100
        avg_conf = np.nanmean([c for c in confidences if c is not None])
        print(f" Final Accuracy: {accuracy:.2f}%")
        print(f" Average Confidence: {avg_conf:.2f}%")
    print("="*45)
    
    df['Predicted_Winner'] = results
    df['Confidence'] = confidences
    df.to_csv("submission_internet_test_with_conf.csv", index=False)

if __name__ == "__main__":
    predict()