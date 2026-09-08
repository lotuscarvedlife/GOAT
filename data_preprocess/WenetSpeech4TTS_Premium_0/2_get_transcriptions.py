import os

def process_transcripts(audio_dir, txt_dir, output_file):
    # 获取所有音频文件名（不含扩展名）
    audio_files = {
        os.path.splitext(f)[0] 
        for f in os.listdir(audio_dir) 
        if f.endswith(".wav")
    }
    
    processed_lines = []
    
    # 遍历文本文件夹
    for txt_file in os.listdir(txt_dir):
        if not txt_file.endswith(".txt"):
            continue
        
        txt_name = os.path.splitext(txt_file)[0]
        
        # 检查是否在音频文件集合中
        if txt_name in audio_files:
            txt_path = os.path.join(txt_dir, txt_file)
            
            # 读取第一行内容
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    first_line = f.readline().strip()
                    
                # 替换制表符为空格
                processed_line = first_line.replace('\t', ' ')
                processed_lines.append(processed_line)
                
            except Exception as e:
                print(f"处理文件 {txt_file} 时出错：{str(e)}")
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(processed_lines))
    
    print(f"成功处理 {len(processed_lines)} 个文件，结果已保存到 {output_file}")

# 使用示例
audio_directory = "prompt_audio_files"    # 替换为你的音频文件夹路径
transcript_directory = "txts"  # 替换为你的转录文本文件夹路径
output_path = "prompt_trans.txt"            # 替换为你的输出文件路径

process_transcripts(
    audio_dir=audio_directory,
    txt_dir=transcript_directory,
    output_file=output_path
)