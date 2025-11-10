import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 加载基础模型
model_name = "Qwen/Qwen1.5-1.8B-Chat"
print("加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("加载基础模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

print("加载LoRA适配器...")
model = PeftModel.from_pretrained(base_model, "output/stock_news_sft")
model.eval()

# 测试新闻
test_news = "原油价格今日大幅上涨，布伦特原油突破85美元关口"

# 构建提示
prompt = f"""<|im_start|>system
你是一个专业的股票新闻分析助手。请根据给定的概念文档分析新闻文本，完成以下任务：
1. 提取文本中在概念文档中出现的关键词
2. 计算权重和来归类新闻至权重和最高的概念
3. 分析新闻情感并给出评分
4. 提供详细的分析推理

请严格按照JSON格式输出结果。<|im_end|>
<|im_start|>user
新闻文本: {test_news}

请分析这条新闻，输出JSON格式的分析结果。<|im_end|>
<|im_start|>assistant
"""

print("生成回复...")
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("完整回复:")
print(response)
print("\n提取的助理回复:")
assistant_start = response.find("<|im_start|>assistant")
if assistant_start != -1:
    assistant_response = response[assistant_start:].replace("<|im_start|>assistant", "").replace("<|im_end|>", "").strip()
    print(assistant_response)
