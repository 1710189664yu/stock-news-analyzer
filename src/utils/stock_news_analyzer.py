#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import re

class StockNewsAnalyzer:
    def __init__(self, model_path="Qwen/Qwen1.5-1.8B-Chat", adapter_path="output/stock_news_sft"):
        print("初始化股票新闻分析器...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.model = PeftModel.from_pretrained(self.base_model, adapter_path)
        self.model.eval()
        print("模型加载完成!")
    
    def analyze_news(self, news_text):
        """分析新闻文本"""
        prompt = f"""<|im_start|>system
你是一个专业的股票新闻分析助手。请根据给定的概念文档分析新闻文本，完成以下任务：
1. 提取文本中在概念文档中出现的关键词
2. 计算权重和来归类新闻至权重和最高的概念
3. 分析新闻情感并给出评分
4. 提供详细的分析推理

请严格按照JSON格式输出结果。<|im_end|>
<|im_start|>user
新闻文本: {news_text}

请分析这条新闻，输出JSON格式的分析结果。<|im_end|>
<|im_start|>assistant
"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取JSON部分
        json_match = re.search(r'\{.*\}', response)
        if json_match:
            try:
                result = json.loads(json_match.group())
                return result
            except json.JSONDecodeError:
                return {"error": "JSON解析失败", "raw_response": response}
        else:
            return {"error": "未找到JSON格式响应", "raw_response": response}

def main():
    analyzer = StockNewsAnalyzer()
    
    # 测试新闻
    test_news = [
        "国际油价大幅上涨，布伦特原油突破85美元关口",
        "锂电池需求持续增长，碳酸锂价格企稳回升",
        "5G基站建设加速，通信设备采购量大幅增加",
        "光伏发电装机容量创新高，太阳能板块表现强势"
    ]
    
    for i, news in enumerate(test_news, 1):
        print(f"\n{'='*50}")
        print(f"测试新闻 {i}: {news}")
        print(f"{'='*50}")
        
        result = analyzer.analyze_news(news)
        print("分析结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
