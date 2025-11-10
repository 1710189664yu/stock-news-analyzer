import sys
sys.path.append('LLaMA-Factory/src')

from llamafactory import ChatModel
import json

# 初始化聊天模型
args = {
    "model_name_or_path": "Qwen/Qwen1.5-1.8B-Chat",
    "adapter_name_or_path": "output/stock_news_sft",
    "template": "qwen"
}

model = ChatModel(args)

# 测试新闻
test_news = "根据Vortexa Ltd.的数据，目前约有14亿桶原油正在油轮上装运，这是自2016年有记录以来的最高水平。"

# 构建系统提示
system_prompt = """你是一个专业的股票新闻分析助手。请根据给定的概念文档分析新闻文本，完成以下任务：
1. 提取文本中在概念文档中出现的关键词
2. 计算权重和来归类新闻至权重和最高的概念
3. 分析新闻情感并给出评分
4. 提供详细的分析推理

请严格按照JSON格式输出结果。"""

# 构建消息
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"新闻文本: {test_news}\n\n请分析这条新闻，输出JSON格式的分析结果。"}
]

# 生成回复
response = model.chat(messages)
print("模型分析结果:")
print(response)
