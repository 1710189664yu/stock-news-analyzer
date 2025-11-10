import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json

# 加载基础模型和tokenizer
model_name = "Qwen/Qwen1.5-1.8B-Chat"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# 加载LoRA适配器
model = PeftModel.from_pretrained(base_model, "output/stock_news_sft")

# 测试新闻
test_news = "根据Vortexa Ltd.的数据，目前约有14亿桶原油正在油轮上装运，这是自2016年有记录以来的最高水平。"

# 构建提示
system_prompt = """你是一个专业的股票新闻分析助手。请根据给定的概念文档分析新闻文本，完成以下任务：
1. 提取文本中在概念文档中出现的关键词
2. 计算权重和来归类新闻至权重和最高的概念
3. 分析新闻情感并给出评分
4. 提供详细的分析推理

请严格按照JSON格式输出结果。"""

prompt = f"{system_prompt}\n\n新闻文本: {test_news}\n\n请分析这条新闻，输出JSON格式的分析结果。"

# 推理
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("模型回复:")
print(response)
