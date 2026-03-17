from flask import Flask, request, render_template, jsonify
from features import FeatureExtractor
import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
import json
import torchvision
from torchvision import models, transforms
from PIL import Image
import io

class AIDetector(nn.Module):
    def __init__(self, n_classes, model_name='distilbert-base-multilingual-cased', extra_features_dim=5):
        super(AIDetector, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Dropout
        self.drop = nn.Dropout(p=0.3)
        
        # Input to classifier head: BERT output (768) + Extra Features (5)
        classifier_input_dim = self.bert.config.hidden_size + extra_features_dim
        
        # Two-layer classifier head: (768+5) -> 256 -> n_classes
        self.fc1 = nn.Linear(classifier_input_dim, 256)
        self.relu = nn.ReLU()
        self.out = nn.Linear(256, n_classes)

    def forward(self, input_ids, attention_mask, extra_features=None):
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Extract the [CLS] token representation
        pooled_output = output.last_hidden_state[:, 0, :]
        pooled_output = self.drop(pooled_output)
        
        # Concatenate extra features if provided
        if extra_features is not None:
            # Ensure extra_features has same batch size and device
            if extra_features.dim() == 1:
                extra_features = extra_features.unsqueeze(0)
                
            combined_features = torch.cat((pooled_output, extra_features), dim=1)
        else:
            # If no extra features provided (fallback), use zeros or raise error
            # For simplicity, we assume extra_features are always provided in this version
            raise ValueError("Extra features must be provided")

        # Pass through the first hidden layer
        x = self.fc1(combined_features)
        x = self.relu(x)
        x = self.drop(x)
        
        # Final output layer
        return self.out(x)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-multilingual-cased")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AIDetector(n_classes=2)
model.load_state_dict(torch.load("model/best_model_state.bin", map_location=device))
model.eval()
model.to(device)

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
image_model = models.resnet18(weights=None)
num_ftrs =image_model.fc.in_features
image_model.fc = nn.Linear(num_ftrs, 1)  # 对应你训练时的二分类输出
image_model = image_model.to(device)
weights_path = "model/simplified_fire_best.pth"
image_model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
image_model.eval()
transform = transforms.Compose([
   transforms.Resize((224, 224)),
 transforms.ToTensor(),
 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


app = Flask(__name__)

@app.route('/')
def index():
    return render_template('ai_detector.html')  # 首页：AI检测功能页

@app.route('/interface')
def interface():
    return render_template('interface.html')  # 接口页
@app.route('/predict',methods=['POST'])
def predict():
    try:
        if 'picture' in request.files:
            # 处理图片上传
            image_file = request.files['picture']
            image=Image.open(io.BytesIO(image_file.read())).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                output =image_model(input_tensor)
                probs= torch.sigmoid(output).item()
            return jsonify({
            "ai_probability": probs,  # 假设第1类是AI
            })
        elif request.is_json:
            data=request.get_json()
            if not data:
                return jsonify({"error":"请求体为空"}),400
            text=data.get('text')
            inputs = tokenizer(
            text,                     # 要处理的文本
            max_length=128,          # 最大长度（根据你的模型配置调整）
            padding='max_length',    # 填充到最大长度
            truncation=True,         # 超出长度则截断
            return_tensors='pt',     # 返回 PyTorch 张量
            token_type_ids=False
    )
            if 'token_type_ids' in inputs:
                del inputs['token_type_ids']
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feature_extractor = FeatureExtractor(device=str(device))
            extra_features = feature_extractor.extract_all(text)  # 返回5个特征
            extra_features_tensor = torch.tensor(extra_features, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(inputs['input_ids'], attention_mask=inputs['attention_mask'], extra_features=extra_features_tensor)
                probs=torch.softmax(logits,dim=-1)
            ai_prob = float(probs[0][1])
            print(f"[DEBUG] AI概率计算结果: {ai_prob}")  # ✅ 关键！

            return jsonify({
            "ai_probability": float(probs[0][1]),  # 假设第1类是AI
})        
    except Exception as e:
        print(f"启动失败: {e}")
        return jsonify({"error": str(e)}), 500
if __name__ == '__main__':
    app.run(debug=True)