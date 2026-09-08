from types import MethodType
import hydra
import torch
import pytorch_lightning as pl
import os
import sys
import logging
import tqdm
from omegaconf import DictConfig, OmegaConf
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import get_peft_model, prepare_model_for_kbit_training
from cosyvoice.utils.file_utils import load_wav
from utils import (
    FrozenModelSentenceGivenPrompt,
    ReplayBuffer,
)
from lightning_module import NextSentenceGFNTask
from lightning_data import PromptDataModule
from hyperpyyaml import load_hyperpyyaml
from deepspeed.runtime.zero.stage_1_and_2 import estimate_zero2_model_states_mem_needs_all_live
sys.path.append('third_party/Matcha-TTS')
from cosyvoice.cli.frontend import CosyVoiceFrontEnd


@hydra.main(version_base=None, config_path="./configs/", config_name="train")
def train(config: DictConfig):
    pl.seed_everything(config.seed, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(config)
    model.to(device)

    end_of_sentence_token_id = model.speech_token_size

    # TODO: build illegal_token_mask from config when enabling token constraints
    illegal_token_mask = None

    # Set up reward function and replay buffer
    reward = get_reward(config, end_of_sentence_token_id, illegal_token_mask)
    reward_buffer = ReplayBuffer(
        buffer_size=config.task.reward.buffer_size,
        termination_token_id=end_of_sentence_token_id,
    )

    # Load dataset and split into train / validation
    data = PromptDataModule(
        data_path=config.task.data.path,
        train_size=config.task.data.train_size,
        limit_prompts=config.task.data.limit_prompts,
    )
    data.setup("fit")

    # Probes are not adapted for CosyVoice
    train_probes = None
    val_probes = None

    # Create the GFN training task
    task = NextSentenceGFNTask(
        model=model,
        reward=reward,
        reward_buffer=reward_buffer,
        n_samples=config.task.training.n_samples,
        lr=config.task.training.lr,
        subtb_lambda=config.task.training.subtb_lambda,
        pf_temp_high=config.task.training.pf_temp_high,
        pf_temp_low=config.task.training.pf_temp_low,
        pf_temp_prob=config.task.training.pf_temp_prob,
        use_buffer_prob=config.task.training.use_buffer_prob,
        min_sentence_len=config.task.constraints.min_sentence_len,
        max_sentence_len=config.task.constraints.max_sentence_len,
        reward_temp_start=config.task.reward.temp_start,
        reward_temp_end=config.task.reward.temp_end,
        reward_temp_horizon=config.task.reward.temp_horizon,
        illegal_token_mask=illegal_token_mask,
        train_probes=train_probes,
        val_probes=val_probes,
        diversity_metric=None,
        use_4bit=config.task.training.use_4bit,
        devices_count=config.device.count,
        goat_method=config.task.training.goat_method,
    )

    # Create PyTorch Lightning Trainer
    trainer = pl.Trainer(
        accelerator=config.device.accelerator,
        max_epochs=config.task.training.epochs,
        accumulate_grad_batches=config.task.training.accumulate_grad_batches,
        num_sanity_val_steps=1,
        logger=config.logger
        if isinstance(config.logger, bool)
        else hydra.utils.instantiate(config.logger),
        callbacks=[hydra.utils.instantiate(c) for c in config.task.callbacks],
    )

    # Fix a bug that arises when using 4-bit quantized models.
    # It's caused by different operations being on different devices,
    # so we'll just deactivate lightning's automatic device placement
    # and let huggingface handle the dynamic device placement
    if config.task.training.use_4bit:
        task.to = MethodType(lambda s, _: s, task)
        task.cuda = MethodType(lambda s: s, task)

    trainer.fit(model=task, datamodule=data)


def get_model(config: DictConfig):
    """Load pretrained model and apply 4-bit quantization and LoRA."""
    # 4-bit quantization reduces memory usage; disabled by default
    if config.task.training.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    # override_dict = {k: None for k in ['llm', 'flow', 'hift'] if k != "llm"}
    model_dir = config.task.model.model_dir
    with open('{}/cosyvoice.yaml'.format(model_dir), 'r') as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(model_dir, 'CosyVoice-BlankEN')})
    
    state_dict = torch.load('{}/llm.pt'.format(model_dir), map_location='cuda')
    model = configs["llm"]
    model.load_state_dict(state_dict, strict=False)

    # Wrap with LoRA
    model = get_peft_model(
        model, hydra.utils.instantiate(config.task.model.lora_config)
    )

    # Disable dropout
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0

    # Prepare model for k-bit training
    if config.task.training.use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,  # Doesn't save memory when generating autoregressively compared to caching
        )


    return model

def get_reward(config: DictConfig, sentence_token_id, illegal_token_mask):
    """Initialize the reward function based on config."""
    if config.task.reward.sentence_validator is None:
        sentence_validator, valid_sentence_alpha = None, None
    else:
        raise ValueError(
            f"Invalid sentence validator: {config.task.reward.sentence_validator}"
        )

    reward = FrozenModelSentenceGivenPrompt(
        sentence_token_id=sentence_token_id,
        min_len=config.task.constraints.min_sentence_len,
        vocab_alpha=config.task.reward.vocab_alpha,
        vocab_naughty_mask=illegal_token_mask,
        sentence_validator=sentence_validator,
        valid_sentence_alpha=valid_sentence_alpha,
        goat_method=config.task.training.goat_method,
    )

    return reward


if __name__ == "__main__":
    train()
