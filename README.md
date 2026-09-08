# GOAT: GFlowNet-guided distribution alignment for LM-based TTS

This repository contains the official implementation of **GOAT** (**G**Fl**O**wNet-guided distribution **A**lignmen**T**), a method for mitigating hallucinations in LM-based TTS models via distribution alignment using GFlowNets.

The approach was first introduced in our EMNLP 2025 paper [*Mitigating Hallucinations in LM-Based TTS Models via Distribution Alignment Using GFlowNets*](https://aclanthology.org/2025.emnlp-main.976/). We further extend it with **GOAT-stable**, a flow-consistent variant that yields more stable training.

A more comprehensive version with additional analysis, ablations, and comparisons against stronger baselines is forthcoming in our TASLP regular paper — stay tuned!

## Setup

### Clone the repo

```shell
git clone --recursive https://github.com/lotuscarvedlife/GOAT.git
cd GOAT
git submodule update --init --recursive
```

### Download Pretrained Models

First, download the CosyVoice2 pretrained model:

```shell
mkdir -p pretrained_models
git clone https://www.modelscope.cn/iic/CosyVoice2-0.5B.git pretrained_models/CosyVoice2-0.5B
```

### Create Environment

```shell
conda env create -f environment.yml
pip install --no-build-isolation openai-whisper==20231117
pip install openpyxl wget funasr zhon jiwer WeTextProcessing==1.0.3
```

## Training

### 1. Prepare Training Data

Sample prompt-target pairs from the LibriTTS *train-clean-100* subset (English) and WenetSpeech4TTS *premium_0* subset (Chinese) using the example scripts in the `data_preprocess` folder.

> **Note:** The length of training data has a significant impact on VRAM consumption.

Then pre-compute and save LM input tensors using:

```shell
python data_preprocessor.py
```

### 2. Configure Training

Review and adjust training hyperparameters in `configs/task/gfnft_cosyvoice.yaml`. Key parameters include:

- `goat_method`: `"GOAT"` or `"GOAT-stable"`
- `n_samples`: number of candidate samples per prompt

### 3. Run Training

```shell
python train.py
```

Training uses PyTorch Lightning with WandB logging. LoRA checkpoints are saved periodically via `PeriodicLoRACheckpoint`.

## Inference

### 1. Add LoRA Config

Append the LoRA configuration to `pretrained_models/CosyVoice2-0.5B/cosyvoice.yaml`. It should match the `lora_config` in `configs/task/gfnft_cosyvoice.yaml`:

```yaml
lora_config:
    _target_: peft.LoraConfig
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    r: 64
    lora_alpha: 16
    lora_dropout: 0.1
    bias: "none"
    fan_in_fan_out: True
```

### 2. Configure Inference

Edit `inference_example.py` to set:

- `lora_settings["lora_dir"]`: path to your trained LoRA checkpoint directory
- `lora_settings["merge_lora"]`: `True` for standard inference, `False` if you need reward recording
- `llm_job_settings["use_lora_sampling"]`: `True` for stochastic GFN sampling, `False` for RAS sampling

### 3. Run Inference

```shell
python inference_example.py
```

Output audio files will be saved to `inference_results/test_en/`.

## Project Structure

```
GOAT/
├── train.py                 # Main training entry point
├── data_preprocessor.py     # Data preprocessing (LM input tensor generation)
├── inference_example.py     # Inference example
├── lightning_module.py      # PyTorch Lightning module (GFN training logic)
├── lightning_data.py        # Data module for prompt loading
├── utils.py                 # Core utilities: generation, scoring, SubTB loss, replay buffer
├── lora_utils.py            # LoRA save / load / conversion utilities
├── other_callbacks.py       # Custom Lightning callbacks (LoRA checkpointing, etc.)
├── configs/                 # Hydra configuration files
│   └── task/gfnft_cosyvoice.yaml
├── cosyvoice/               # Modified CosyVoice2 code with GFN sampling support
├── data_preprocess/         # Data preparation scripts
└── third_party/             # Third-party dependencies (Matcha-TTS)
```

## Acknowledgements

We gratefully acknowledge the following open-source projects that this work builds upon:

- [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice)
- [GFNOrg/gfn-lm-tuning](https://github.com/GFNOrg/gfn-lm-tuning)

We thank all authors for their contributions to the community.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{liu-etal-2025-mitigating-hallucinations,
  title     = {Mitigating Hallucinations in {LM}-Based {TTS} Models via Distribution Alignment Using {GF}low{N}ets},
  author    = {Liu, Chenlin and Fang, Minghui and Zhang, Patrick and Zhou, Wei and Gao, Jie and Han, Jiqing},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year      = {2025},
  url       = {https://aclanthology.org/2025.emnlp-main.976/}
}
```

## Contact

For questions or collaborations, feel free to reach out via email: chenlin.liu@stu.hit.edu.cn.