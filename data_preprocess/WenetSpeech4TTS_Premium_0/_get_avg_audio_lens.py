import os
from pydub.utils import mediainfo
from tqdm import tqdm

def analyze_audio_durations(folder_path):
    durations = []
    
    # 遍历文件夹中的所有wav文件
    file_list = [f for f in os.listdir(folder_path) if f.lower().endswith(".wav")]
    total_files = len(file_list)
    
    if total_files == 0:
        print("文件夹中没有WAV文件")
        return
    
    # 使用tqdm显示进度条
    for file_name in tqdm(file_list, desc="分析进度", unit="文件"):
        file_path = os.path.join(folder_path, file_name)
        
        try:
            # 通过pydub获取音频时长（秒）
            info = mediainfo(file_path)
            duration = float(info['duration'])
            durations.append(duration)
            
        except Exception as e:
            print(f"\n警告：文件 {file_name} 处理失败：{str(e)}")
            continue
    
    if not durations:
        print("没有可处理的有效音频文件")
        return
    
    # 计算统计指标
    max_duration = max(durations)
    min_duration = min(durations)
    avg_duration = sum(durations) / len(durations)
    
    print("\n--- 统计结果 ---")
    print(f"总文件数: {len(durations)}")
    print(f"最大时长: {max_duration:.2f} 秒")
    print(f"最小时长: {min_duration:.2f} 秒")
    print(f"平均时长: {avg_duration:.2f} 秒")

# 使用示例
audio_folder = "prompt_audio_files"  # 替换为你的音频文件夹路径
analyze_audio_durations(audio_folder)