import os
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from peft import PeftModel


class EpochRangeCheckpoint(ModelCheckpoint):
    """Save checkpoints only for the first max_epoch epochs."""

    def __init__(self, max_epoch: int = 10, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_epoch = max_epoch

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch < self.max_epoch:
            self._save_checkpoint(trainer)


class LoRACheckpoint(ModelCheckpoint):
    """Checkpoint callback that saves only LoRA adapter weights.

    Output size is ~100 MB compared to ~2 GB for a full checkpoint.

    To load:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, path_to_lora_checkpoint)
    """

    def __init__(self, save_interval: int = 5, *args, **kwargs):
        kwargs['save_weights_only'] = True
        kwargs['every_n_epochs'] = 0  # disable auto-save, we handle it manually
        super().__init__(*args, **kwargs)
        self.save_interval = save_interval
        self.lora_suffix = "_lora_only"

    def _save_checkpoint(self, trainer, filepath):
        """Override save logic: save only LoRA weights, not the full model."""
        pl_module = trainer.lightning_module

        # Extract PeftModel from the lightning module
        if hasattr(pl_module, 'model'):
            model = pl_module.model
        else:
            model = pl_module

        if isinstance(model, PeftModel):
            lora_save_path = filepath.replace('.ckpt', self.lora_suffix)
            os.makedirs(lora_save_path, exist_ok=True)

            # Work around Hydra ListConfig / OmegaConf JSON serialization issues
            # by converting all OmegaConf objects in peft_config to plain Python types
            from omegaconf import OmegaConf, DictConfig, ListConfig
            import copy

            for config_name, peft_config in model.peft_config.items():
                config_dict = peft_config.to_dict()

                def convert_omegaconf(obj):
                    if isinstance(obj, (ListConfig, DictConfig)):
                        return OmegaConf.to_container(obj, resolve=True)
                    elif isinstance(obj, list):
                        return [convert_omegaconf(item) for item in obj]
                    elif isinstance(obj, dict):
                        return {k: convert_omegaconf(v) for k, v in obj.items()}
                    return obj

                config_dict = convert_omegaconf(config_dict)
                for key, value in config_dict.items():
                    if hasattr(peft_config, key):
                        setattr(peft_config, key, value)

            # Save LoRA weights (adapter_config.json + adapter_model.safetensors)
            model.save_pretrained(lora_save_path)

            # Note: LoRA checkpoints are for inference only.
            # For resuming training, use the full checkpoint (last.ckpt).

            if trainer.is_global_zero:
                total_size = sum(os.path.getsize(os.path.join(lora_save_path, f)) for f in os.listdir(lora_save_path)) / 1024 / 1024
                print(f"LoRA checkpoint saved to: {lora_save_path}")
                print(f"  Size: ~{total_size:.2f} MB")
                print(f"  Files: {os.listdir(lora_save_path)}")
        else:
            if trainer.is_global_zero:
                print("Warning: model is not a PeftModel, falling back to full checkpoint save")
            super()._save_checkpoint(trainer, filepath)

    def on_train_epoch_end(self, trainer, pl_module):
        """Save LoRA checkpoint every N epochs."""
        if trainer.current_epoch % self.save_interval == 0 and trainer.current_epoch > 0:
            epoch_str = f"epoch={trainer.current_epoch:03d}"
            filepath = os.path.join(self.dirpath, f"{epoch_str}{self.lora_suffix}")
            self._save_checkpoint(trainer, filepath)


class PeriodicLoRACheckpoint(LoRACheckpoint):
    """Simplified periodic LoRA checkpoint callback.

    Drop-in replacement for the standard periodic ModelCheckpoint callback.
    Use save_interval instead of every_n_epochs to avoid conflicts with
    ModelCheckpoint internals.
    """

    def __init__(self, save_interval: int = 5, *args, **kwargs):
        kwargs.pop('every_n_epochs', None)
        kwargs['save_top_k'] = -1
        kwargs['every_n_epochs'] = 0
        super().__init__(*args, **kwargs)
        self.save_interval = save_interval
        self.lora_suffix = "_periodic_lora"

    def on_train_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.save_interval == 0:
            epoch_str = f"epoch_{trainer.current_epoch:03d}{self.lora_suffix}"
            filepath = os.path.join(self.dirpath, epoch_str)
            self._save_checkpoint(trainer, filepath)
