import os
import time
import random
import numpy as np
import pandas as pd
import cv2

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from PIL import Image
import torchvision
import albumentations as A
from albumentations.pytorch import ToTensorV2

from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

device = torch.device("cpu")
print(f"Using device: {device}")
if os.path.exists('archive.zip'):
    import zipfile
    print("正在解压数据集...")
    with zipfile.ZipFile('archive.zip', 'r') as zip_ref:
# 解压到当前文件夹下的 test_data 目录
      zip_ref.extractall('./test_data')
    print("解压完成！")
else:
    print("未找到 archive.zip,请确保文件已上传。")

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


set_seed(42)

BATCH_SIZE = 4
NUM_EPOCHS = 15
LEARNING_RATE = 1e-5
ACCUMULATION_STEPS = 2
RESIZE_SIZE = (64, 64)
IMAGE_SIZE = (128, 128)
base_dir = "./test_data/test"
train_csv_path = "train.csv"
test_csv_path = "test.csv"


def create_test_csv():
   train_files = []
   labels = []
   ai_dir = os.path.join(base_dir, "FAKE")
   if os.path.exists(ai_dir):
       ai_imgs = [f for f in os.listdir(ai_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
       for f in ai_imgs:
            train_files.append(os.path.join("FAKE", f))
            labels.append(1.0)
   real_dir = os.path.join(base_dir, "REAL")
   if os.path.exists(real_dir):
        real_imgs = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        for f in real_imgs:
            train_files.append(os.path.join("REAL", f))
            labels.append(0.0)
   train_df = pd.DataFrame({"file_name": train_files, "label": labels})
   train_df.to_csv(train_csv_path, index=False)
   test_df = pd.DataFrame({"id": train_files})
   test_df.to_csv(test_csv_path, index=False)
   print("标签分配成功")
create_test_csv()
print("\nLoading datasets...")
print("正在扫描所有图片并进行自动分配...")

df_train = pd.read_csv(train_csv_path)
df_train['file_name'] = df_train['file_name'].apply(lambda x: os.path.join(base_dir, x))

# 2. 现在可以打乱了（变量名对齐了）
df_shuffled = df_train.sample(frac=1.0, random_state=42).reset_index(drop=True)
# 3. 按照 8:2 分配
train_split = int(len(df_shuffled) * 0.8)
train_data = df_shuffled[:train_split].copy()
val_data = df_shuffled[train_split:].copy()
n_samples_train = len(train_data)
n_samples_val = len(val_data)
# 4. 打印确认
print(f"真正参与训练的样本数: {len(train_data)}")
print(f"真正参与验证的样本数: {len(val_data)}")

df_test = pd.read_csv(test_csv_path)
df_test['id'] = df_test['id'].apply(lambda x: os.path.join(base_dir, x))

print(f"Train Data: {len(train_data)}")
print(f"Validation Data: {len(val_data)}")


class AIImageDataset(Dataset):
    def __init__(self, df, is_train=True, resize_size=RESIZE_SIZE, augment_type="none"):
        self.df = df
        self.is_train = is_train
        self.resize_size = resize_size
        self.augment_type = augment_type

        self.weak_aug = A.Compose([
            A.ImageCompression(quality_lower=30, quality_upper=100, p=0.5),
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0, 1), p=0.5),
            A.Resize(*resize_size)
        ])

        self.strong_aug = A.Compose([
            A.SmallestMaxSize(max_size=IMAGE_SIZE[0]),
            A.HorizontalFlip(p=0.5),
            A.Resize(*resize_size),
            ToTensorV2()
        ])

        self.base_transform = A.Compose([
            A.Resize(*resize_size),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            if self.is_train:
                img_path = self.df.iloc[idx]['file_name']
                label = self.df.iloc[idx]['label']
            else:
                img_path = self.df.iloc[idx]['id']
                label = -1

            img = cv2.imread(img_path)
            if img is None:                 raise Exception("Image is None")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.augment_type == "weak" and self.is_train:
                augmented = self.weak_aug(image=img)
                img = augmented['image']
                img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
            elif self.augment_type == "strong" and self.is_train:
                augmented = self.strong_aug(image=img)
                img = augmented['image'].float() / 255.0
            else:
                augmented = self.base_transform(image=img)
                img = augmented['image'].float() / 255.0

            return img, torch.tensor(label, dtype=torch.float32) if self.is_train else img

        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, *self.resize_size), torch.tensor(0.0) if self.is_train else torch.zeros(3,
                                                                                                          *self.resize_size)


# 创建DataLoader
train_dataset = AIImageDataset(train_data, is_train=True, augment_type="strong")
val_dataset = AIImageDataset(val_data, is_train=True, augment_type="none")
test_dataset = AIImageDataset(df_test, is_train=False, augment_type="none")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


class FrequencyFilter(nn.Module):
    def __init__(self, radiuslow=10, radiushigh=30):
        super(FrequencyFilter, self).__init__()
        self.radiuslow = radiuslow
        self.radiushigh = radiushigh

    def forward(self, image):
        b, c, h, w = image.shape
        freq_image = torch.fft.fftn(image, dim=(-2, -1))
        freq_image = torch.fft.fftshift(freq_image, dim=(-2, -1))

        y_grid, x_grid = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        y_grid = y_grid.to(image.device).unsqueeze(0).expand(b, -1, -1)
        x_grid = x_grid.to(image.device).unsqueeze(0).expand(b, -1, -1)

        center_y, center_x = h // 2, w // 2
        dist_from_center = torch.sqrt((y_grid - center_y) ** 2 + (x_grid - center_x) ** 2)

        mid_mask = torch.zeros_like(dist_from_center)
        mid_mask[(dist_from_center >= self.radiuslow) & (dist_from_center < self.radiushigh)] = 1
        mid_mask = mid_mask.unsqueeze(1).expand(-1, c, -1, -1)

        mid_freq = freq_image * mid_mask
        mid_freq = torch.fft.ifftshift(mid_freq, dim=(-2, -1))
        mid_freq_spatial = torch.abs(torch.fft.ifftn(mid_freq, dim=(-2, -1)))

        mid_freq_spatial = (mid_freq_spatial - mid_freq_spatial.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[
            0] + 1e-8) / \
                           (mid_freq_spatial.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0] -
                            mid_freq_spatial.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0] + 1e-8)

        return mid_freq_spatial


class SimplifiedFIRE(nn.Module):#卷积和池化（一般来说把特征矩阵成为张量）
    def __init__(self, pretrained=True):
        super(SimplifiedFIRE, self).__init__()
        self.backbone = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        original_weight = self.backbone.conv1.weight.clone()
        self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                self.backbone.conv1.weight[:, :3] = original_weight
                self.backbone.conv1.weight[:, 3:] = original_weight
        self.backbone.fc = nn.Linear(512, 1)
        self.freq_filter = FrequencyFilter(radiuslow=5, radiushigh=20)

    def forward(self, x):
        mid_freq_image = self.freq_filter(x)
        combined_features = torch.cat([x, mid_freq_image], dim=1)
        out = self.backbone(combined_features)
        return out


def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    y_pred = (np.array(y_pred_proba) > threshold).astype(int)
    try:
        accuracy = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred_proba) if len(set(y_true)) > 1 else 0.0
        f1 = f1_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
    except:
        accuracy = auc = f1 = precision = recall = 0.0
    return {'accuracy': accuracy, 'auc': auc, 'f1': f1, 'precision': precision, 'recall': recall}


def train_one_epoch(model, loader, criterion, optimizer, scaler, accumulation_steps):#执行前向传播、计算损失、反向传播、梯度更新
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    pbar = tqdm(loader, desc="Training")
    optimizer.zero_grad()
    for batch_idx, (images, labels) in enumerate(pbar):
        if images.sum() == 0:
            continue
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs.view(-1), labels.float().view(-1))
        loss = loss / accumulation_steps
        loss.backward()
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item() * accumulation_steps * len(images)
        probs = torch.sigmoid(outputs.view(-1)).detach().cpu().numpy()
        all_preds.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix({'loss': f"{loss.item() * accumulation_steps:.4f}"})
    avg_loss = total_loss / len(all_preds) if all_preds else 0
    metrics = calculate_metrics(all_labels, all_preds)
    return avg_loss, metrics

def validate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating")
        for images, labels in pbar:
            if images.sum() == 0:
                continue
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs.view(-1), labels.float().view(-1))
            total_loss += loss.item() * len(images)
            probs = torch.sigmoid(outputs.view(-1)).detach().cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix({'val_loss': f"{loss.item():.4f}"})
    avg_loss = total_loss / len(all_preds) if all_preds else 0
    metrics = calculate_metrics(all_labels, all_preds)
    return avg_loss, metrics


def predict(model, loader):
    model.eval()
    all_preds = []
    all_paths = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Predicting")
        for batch_idx, images in enumerate(pbar):
            if isinstance(images, (list, tuple)):
                images = images[0]
            if images.sum() == 0:
                continue
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs.view(-1)).detach().cpu().numpy()
            all_preds.extend(probs)
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, len(df_test))
            batch_paths = df_test.iloc[start_idx:end_idx]['id'].values
            all_paths.extend(batch_paths)
    return all_preds, all_paths


def main():
    model = SimplifiedFIRE(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.5)
    scaler = GradScaler()
    history = {
        'train_loss': [], 'train_acc': [], 'train_auc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_auc': [], 'val_f1': []
    }
    best_val_f1 = 0.0
    print("\nStarting training...")
    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()
        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                                    ACCUMULATION_STEPS)
        val_loss, val_metrics = validate(model, val_loader, criterion)
        scheduler.step(val_loss)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_auc'].append(train_metrics['auc'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_auc'].append(val_metrics['auc'])
        history['val_f1'].append(val_metrics['f1'])
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save(model.state_dict(), 'simplified_fire_best.pth')
            print(f"Best model saved (F1: {best_val_f1:.4f})")
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} | Time: {epoch_time:.1f}s")
        print(f"Train - Loss: {train_loss:.4f} | F1: {train_metrics['f1']:.4f} | Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val   - Loss: {val_loss:.4f} | F1: {val_metrics['f1']:.4f} | Acc: {val_metrics['accuracy']:.4f}")
    torch.save(model.state_dict(), 'simplified_fire_final.pth')
    print("\nGenerating test predictions...")
    predictions, processed_paths = predict(model, test_loader)
    results = pd.DataFrame({
        'id': [os.path.basename(path) for path in processed_paths],
        'label': predictions
    })
    results.to_csv('submission.csv', index=False)
    print("Predictions saved to submission.csv")
    print("\nFinal Metrics:")
    print(f"Train Loss: {history['train_loss'][-1]:.4f} | Train F1: {history['train_f1'][-1]:.4f}")
    print(f"Val Loss: {history['val_loss'][-1]:.4f} | Val F1: {history['val_f1'][-1]:.4f}")
    return model, history


if __name__ == "__main__":
    model, history = main()