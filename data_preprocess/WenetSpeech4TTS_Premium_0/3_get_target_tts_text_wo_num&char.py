import os
import re
import random
from tqdm import tqdm

def filter_transcripts(existing_file, src_dir, output_file, min_len=20, max_len=30, sample_size=1000):
    # 编译正则表达式模式（匹配英文和数字）
    pattern = re.compile(r'[a-zA-Z0-9]')
    
    # 读取已存在的文件名集合
    existing_ids = set()
    with open(existing_file, 'r', encoding='utf-8') as f:
        for line in f:
            file_id = line.strip().split(' ', maxsplit=1)[0]
            existing_ids.add(file_id)
    
    candidates = []
    
    # 遍历转录文件夹
    for file_name in tqdm(os.listdir(src_dir), desc="扫描转录文件"):
        if not file_name.endswith(".txt"):
            continue
        
        file_path = os.path.join(src_dir, file_name)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                # 提取转录文本（严格按制表符分割）
                parts = first_line.split('\t', maxsplit=1)
                if len(parts) < 2:
                    continue
                
                file_id, transcript = parts
                transcript = transcript.strip()
                
                # 过滤条件
                if (
                    file_id not in existing_ids and
                    not pattern.search(transcript) and  # 无英文/数字
                    min_len <= len(transcript) <= max_len
                ):
                    candidates.append(transcript)
        
        except Exception as e:
            print(f"处理文件 {file_name} 时出错：{str(e)}")
            continue
    
    # 随机采样
    if len(candidates) < sample_size:
        print(f"警告：候选数量不足，仅找到 {len(candidates)} 条有效文本")
        selected = candidates
    else:
        selected = random.sample(candidates, sample_size)
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(selected))
    
    print(f"成功写入 {len(selected)} 条文本到 {output_file}")

# 使用示例
existing_list = "prompt_trans.txt"       # 已存在的1000条文件路径
transcript_folder = "txts"         # 转录文件夹路径
output_txt = "target_text_wo_num&char.txt"        # 输出文件路径

filter_transcripts(
    existing_file=existing_list,
    src_dir=transcript_folder,
    output_file=output_txt
)