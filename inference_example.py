import sys
sys.path.append('third_party/Matcha-TTS')
from cosyvoice.cli.cosyvoice import CosyVoice2
from cosyvoice.utils.file_utils import load_wav
import torchaudio

# Use trained LoRA
lora_settings = {
    "lora_dir": 'PATH/TO/YOUR_LORA_DIR',
    "merge_lora": True,     # set False if you want to record reward
}
# Use baseline
# lora_settings = None

# LLM job configuration
llm_job_settings = {
    "use_lora_sampling": False,    # True = stochastic sampling, False = RAS sampling
    "recording_reward": False,     # record per-token reward during inference; requires merge_lora=False
    "use_lora_model": lora_settings is not None,  # use LoRA model for reward computation (only when recording_reward=True)
}

# Sanity check: recording reward requires unmerged LoRA weights
assert not (llm_job_settings["recording_reward"] and lora_settings["merge_lora"]), \
    "recording_reward=True requires merge_lora=False, otherwise LoRA weights are merged and cannot be toggled"

cosyvoice = CosyVoice2('pretrained_models/CosyVoice2-0.5B', load_jit=False, load_trt=False, fp16=False, **lora_settings)
prompt_speech_16k = load_wav('inference_example/common_voice_en_10119832.wav', 16000)

tts_list = []
with open("inference_target_tts_text.txt", "r", encoding='utf-8') as file:
    lines = file.readlines()
    for line in lines:
        tts_list.append(line.strip())

# Batch zero-shot TTS inference
for i, j in enumerate(cosyvoice.inference_zero_shot(tts_list[:9],
                                                     'We asked over twenty different people, and they all said it was his.',
                                                       prompt_speech_16k, stream=False,
                                                       **llm_job_settings)):
    torchaudio.save('inference_results/test_en/zero_shot_{}.wav'.format(i), j['tts_speech'], cosyvoice.sample_rate)