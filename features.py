import os
# Use HF Mirror for China connectivity (Aliyun)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import numpy as np
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
import math

class FeatureExtractor:
    def __init__(self, model_name='distilgpt2', device='cpu'):
        self.device = device
        # Using a small GPT2 for perplexity calculation
        print(f"Loading perplexity model {model_name}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()
        
        # Simple Chinese stop words list (can be expanded)
        self.stop_words = set(["的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这"])
        # English stop words
        self.en_stop_words = set(["the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "at", "from", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once"])

    def get_perplexity(self, text):
        if not text.strip():
            return 0.0
        encodings = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
        input_ids = encodings.input_ids.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, labels=input_ids)
            loss = outputs.loss
            
        return math.exp(loss.item()) if not torch.isnan(loss) else 0.0

    def get_lexical_richness(self, text):
        # Basic word count (simple for both CN/EN for this purpose)
        words = re.findall(r'\w+', text.lower())
        if not words:
            return 0.0
        return len(set(words)) / len(words)

    def get_sentence_stats(self, text):
        # Split by common sentence terminators
        sentences = re.split(r'[。！？.!?]', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.0, 0.0 # Jumpiness, Variance
        
        lengths = [len(s) for s in sentences]
        
        # Sentence length variance
        variance = np.var(lengths) if len(lengths) > 1 else 0.0
        
        # Jumpiness: average absolute difference between consecutive sentence lengths
        if len(lengths) > 1:
            jumpiness = np.mean(np.abs(np.diff(lengths)))
        else:
            jumpiness = 0.0
            
        return float(jumpiness), float(variance)

    def get_stop_words_ratio(self, text):
        words = re.findall(r'\w+', text.lower())
        if not words:
            return 0.0
        
        stop_count = sum(1 for w in words if w in self.stop_words or w in self.en_stop_words)
        return stop_count / len(words)

    def extract_all(self, text):
        jumpiness, variance = self.get_sentence_stats(text)
        features = [
            self.get_perplexity(text) / 100.0, # Scale perplexity
            self.get_lexical_richness(text),
            jumpiness / 10.0, # Scale jumpiness
            variance / 100.0, # Scale variance
            self.get_stop_words_ratio(text)
        ]
        return np.array(features, dtype=np.float32)
