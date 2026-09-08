def calculate_average_length(input_file):
    total_length = 0
    line_count = 0

    # 在函数内部添加
    lengths = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # 跳过空行
            
            # 分割文件名和转录文本
            parts = line.split(' ', maxsplit=1)
            if len(parts) < 2:
                print(f"格式错误行: {line}")
                continue
            
            transcript = parts[1]
            total_length += len(transcript)
            line_count += 1
            lengths.append(len(transcript))

    if line_count == 0:
        print("文件为空或没有有效行")
        return 0

    average_length = total_length / line_count
    print(f"总行数: {line_count}")
    print(f"平均长度: {average_length:.2f} 字符/行")

    # 添加统计信息
    max_length = max(lengths)
    min_length = min(lengths)
    print(f"最长文本: {max_length} 字符")
    print(f"最短文本: {min_length} 字符")
    
    return average_length

# 使用示例
input_path = "prompt_trans.txt"  # 替换为你的文件路径
calculate_average_length(input_path)