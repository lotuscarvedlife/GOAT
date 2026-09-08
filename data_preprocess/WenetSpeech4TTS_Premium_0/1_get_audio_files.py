import os
import random
import shutil
from pathlib import Path
from pydub.utils import mediainfo

def select_and_copy_audio_files(src_dir, dst_dir, min_duration=1.09, max_duration=3.87, num_samples=1000):
    # 创建目标文件夹
    Path(dst_dir).mkdir(parents=True, exist_ok=True)
    
    # 获取所有wav文件路径
    src_path = Path(src_dir)
    wav_files = list(src_path.glob("*.wav"))
    
    # 筛选符合时长条件的文件
    valid_files = []
    for file_path in wav_files:
        try:
            # 使用pydub获取音频时长（秒）
            info = mediainfo(str(file_path))
            duration = float(info['duration'])
            
            if min_duration <= duration <= max_duration:
                valid_files.append(file_path)
        except Exception as e:
            print(f"跳过文件 {file_path}，错误：{str(e)}")
    
    # 检查有效文件数量
    valid_count = len(valid_files)
    if valid_count == 0:
        raise ValueError("没有找到符合时长要求的音频文件")
    
    # 随机选择指定数量的文件
    sample_size = min(num_samples, valid_count)
    selected_files = random.sample(valid_files, sample_size)
    
    # 复制文件到目标文件夹
    for src_file in selected_files:
        dst_file = Path(dst_dir) / src_file.name
        shutil.copyfile(src_file, dst_file)
    
    print(f"成功复制 {sample_size}/{valid_count} 个文件到 {dst_dir}")

# 使用示例
source_directory = "wavs"  # 替换为你的源文件夹路径
target_directory = "prompt_audio_files"  # 替换为你的目标文件夹路径

select_and_copy_audio_files(
    src_dir=source_directory,
    dst_dir=target_directory,
    min_duration=1.09,
    max_duration=3.87,
    num_samples=1000
)