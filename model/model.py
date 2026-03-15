import os
# Use HF Mirror for China connectivity (Aliyun)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
from transformers import AutoModel

class AIContentDetector(nn.Module):
    def __init__(self, n_classes, model_name='distilbert-base-uncased', extra_features_dim=5):
        super(AIContentDetector, self).__init__()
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
