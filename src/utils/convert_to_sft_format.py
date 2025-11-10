import json
import os

def convert_to_sft_format(input_file, output_file):
    """
    将您的训练数据格式转换为LLaMA-Factory SFT需要的格式
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        if input_file.endswith('.json'):
            data = json.load(f)
        else:
            # 如果是jsonl格式，逐行读取
            data = []
            for line in f:
                data.append(json.loads(line))
    
    converted_data = []
    
    for item in data:
        # 构建系统提示
        system_prompt = """你是一个专业的股票新闻分析助手。请根据给定的概念文档分析新闻文本，完成以下任务：
1. 提取文本中在概念文档中出现的关键词
2. 计算权重和来归类新闻至权重和最高的概念
3. 分析新闻情感并给出评分
4. 提供详细的分析推理

请严格按照JSON格式输出结果。"""
        
        # 构建用户输入
        user_input = f"新闻文本: {item['text']}\n\n请分析这条新闻，输出JSON格式的分析结果。"
        
        # 构建助手回复
        assistant_reply = {
            "concept": item["concept"],
            "weight_sum": item["weight_sum"],
            "found_keywords": item["found_keywords"],
            "sentiment_score": item["sentiment_score"],
            "sentiment_level": item["sentiment_level"],
            "reasoning": item["reasoning"]
        }
        
        converted_item = {
            "system": system_prompt,
            "input": user_input,
            "output": json.dumps(assistant_reply, ensure_ascii=False)
        }
        
        converted_data.append(converted_item)
    
    # 保存转换后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in converted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"转换完成！共处理 {len(converted_data)} 条数据")
    print(f"输出文件: {output_file}")

# 使用示例
if __name__ == "__main__":
    # 根据您的实际文件路径修改
    train_input = "data/train/train.json"  # 您的训练数据
    
    train_output = "data/train/train_sft.jsonl"
    
    if os.path.exists(train_input):
        convert_to_sft_format(train_input, train_output)
    else:
        print(f"训练数据文件不存在: {train_input}")
        print("当前目录内容:")
        os.system("find data -type f 2>/dev/null || echo 'data目录不存在'")
