import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class PairDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir  
        self.transform = transform

    def _get_valid_path(self, raw_name, menu_type):
        img_name = os.path.basename(raw_name)

        path_survey = os.path.join(self.img_dir, "Questionair Images", img_name)
        if os.path.exists(path_survey):
            return path_survey
            
        path_ig = os.path.join(self.img_dir, "Instagram Photos", menu_type.capitalize(), img_name)
        return path_ig

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        menu = str(row['menu']).strip()
        v1 = float(row['vote_1'])
        v2 = float(row['vote_2'])

        path_A = self._get_valid_path(row['image_1'], menu)
        path_B = self._get_valid_path(row['image_2'], menu)

        try:
            img_A = Image.open(path_A).convert('RGB')
            img_B = Image.open(path_B).convert('RGB')
        except Exception as e:
            print(f"❌ ระบบหาไฟล์ไม่พบ: {path_A} หรือ {path_B}")
            raise e

        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)

        # ⚖️ อัปเดตใหม่: ให้ IG มีน้ำหนักแค่ 0.2 ตามคำสั่ง
        total_v = v1 + v2
        weight = 1.0 if total_v != 10.0 else 0.2
            
        return img_A, img_B, torch.tensor(v1), torch.tensor(v2), torch.tensor(weight, dtype=torch.float32)

    def __len__(self):
        return len(self.df)