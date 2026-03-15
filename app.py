from flask import Flask, request, render_template, jsonify
from features import FeatureExtractor
import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
import json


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
        data=request.get_json()
        if not data:
            return jsonify({"error":"请求体为空"}),400
        text=data.get('text')
        if not text:
            return jsonify({"error":"字段为空"}),400
        inputs = tokenizer(
        text,                     # 要处理的文本
        max_length=128,          # 最大长度（根据你的模型配置调整）
        padding='max_length',    # 填充到最大长度
        truncation=True,         # 超出长度则截断
        return_tensors='pt',
        token_type_ids=False      # 返回 PyTorch 张量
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