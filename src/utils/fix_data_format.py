import json

def fix_data_format():
    with open('data/train/train_sft.jsonl', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    fixed_data = []
    
    for line in lines:
        item = json.loads(line)
        
        # 转换为LLaMA-Factory需要的格式
        fixed_item = {
            "instruction": item["system"],
            "input": item["input"],
            "output": item["output"]
        }
        
        fixed_data.append(fixed_item)
    
    # 保存修复后的数据
    with open('data/train/train_sft_fixed.jsonl', 'w', encoding='utf-8') as f:
        for item in fixed_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"修复完成！共处理 {len(fixed_data)} 条数据")

if __name__ == "__main__":
    fix_data_format()
