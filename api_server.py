from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import uvicorn
import json
import re
from typing import List

app = FastAPI(title="股票新闻分析API")

class NewsRequest(BaseModel):
    text: str
    max_length: int = 300

class StockNewsAnalyzer:
    def __init__(self):
        self.model = None
        self.tokenizer = None
    
    def load_model(self):
        print("加载模型中...")
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-1.8B-Chat", trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen1.5-1.8B-Chat",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.model = PeftModel.from_pretrained(self.base_model, "output/stock_news_sft")
        self.model.eval()
        print("模型加载完成!")

analyzer = StockNewsAnalyzer()

@app.on_event("startup")
async def startup_event():
    analyzer.load_model()

@app.post("/analyze")
async def analyze_news(request: NewsRequest):
    prompt = f"""<|im_start|>system
你是一个专业的股票新闻分析助手。请分析新闻文本并输出JSON格式结果。<|im_end|>
<|im_start|>user
新闻文本: {request.text}
请分析这条新闻，输出JSON格式的分析结果。<|im_end|>
<|im_start|>assistant
"""
    
    inputs = analyzer.tokenizer(prompt, return_tensors="pt").to(analyzer.model.device)
    
    with torch.no_grad():
        outputs = analyzer.model.generate(
            **inputs,
            max_new_tokens=request.max_length,
            do_sample=True,
            temperature=0.7
        )
    
    response = analyzer.tokenizer.decode(outputs[0], skip_special_tokens=True)
    json_match = re.search(r'\{.*\}', response)
    
    if json_match:
        try:
            return json.loads(json_match.group())
        except:
            return {"error": "解析失败", "response": response}
    return {"error": "未找到JSON"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
