import random
from functools import partial
import pandas as pd
import numpy as np
import torch
import math
from pytorch_lightning import LightningModule
from utils import (
    generate_and_return_termination_logprob,
    modified_subtb_loss,
    modified_subtb_loss_without_eos_reward,
    get_termination_vals,
)
from utils import lora_to_base, base_to_lora

class NextSentenceGFNTask(LightningModule):
    """LightningModule for GFN-based next-sentence training (GOAT / GOAT-stable)."""
    def __init__(
        self,
        model,
        # tokenizer,
        reward,
        reward_buffer,
        n_samples,
        lr,
        subtb_lambda,
        pf_temp_high,
        pf_temp_low,
        pf_temp_prob,
        use_buffer_prob,
        min_sentence_len,
        max_sentence_len,
        reward_temp_start,
        reward_temp_end,
        reward_temp_horizon,
        illegal_token_mask,
        devices_count=1,
        train_probes=None,
        val_probes=None,
        diversity_metric=None,
        use_4bit=False,
        goat_method="GOAT-stable",
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.reward = reward
        self.reward_buffer = reward_buffer

        # Diversity metric (not used in this release)
        self.diversity_metric_name = None
        self.diversity_metric = None

        # Cosine annealing LR schedule
        self.lr_max = lr
        self.warmup_steps = 20
        self.total_steps = 1500
        self.lr_min = lr / 100

        # Reward temperature schedule: linearly anneals from start to end over horizon steps
        self.get_reward_temp_at_step = lambda step: reward_temp_start + (
            reward_temp_end - reward_temp_start
        ) * min(1, step / reward_temp_horizon)

        self.end_of_sentence_token_id = model.speech_token_size


    def get_lr_at_step(self, step):
        """Compute learning rate with linear warmup + cosine annealing."""
        if step < self.warmup_steps:
            # Linear warmup
            return self.lr_max * (step / self.warmup_steps)
        elif step >= self.total_steps:
            # Hold at minimum LR after total_steps
            return self.lr_min
        else:
            # Cosine annealing
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            cos_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return self.lr_min + (self.lr_max - self.lr_min) * cos_factor
    
    
    def forward(self, prompt, n_samples=None, pf_temperature=1.0, action_seq=None):
        """Forward pass: generate samples and compute log-probabilities and rewards.

        Args:
            prompt: dict with 'lm_input' tensor of shape (prompt_len, embed_dim)
            n_samples: number of candidate sentences per prompt
            pf_temperature: sampling temperature for the forward policy
            action_seq: if provided, generate tokens deterministically from this sequence
        """
        assert prompt["lm_input"].ndim == 2
        assert isinstance(prompt, dict)

        n_samples = self.hparams.n_samples if n_samples is None else n_samples
        prompt["lm_input"] = prompt["lm_input"].unsqueeze(0).expand(n_samples, -1, -1)

        reward_fn = partial(
            self.reward.score,
            prompt_length=prompt["lm_input"].shape[1],
            model=self.model,
        )

        (
            generated_text,
            lm_input_embedding,
            log_pf,
            log_pterm,
            log_r,
            log_r_unpenalized,
            avg_entropy,
        ) = generate_and_return_termination_logprob(
            self.model,
            prompt,
            reward_fn=reward_fn,
            termination_token_id=self.end_of_sentence_token_id,
            vocab_naughty_mask=self.hparams.illegal_token_mask,
            min_len=self.hparams.min_sentence_len,
            max_len=self.hparams.max_sentence_len,
            temperature=pf_temperature,
            skip_rewards=False,
            action_seq=action_seq,
        )
        return generated_text, lm_input_embedding, log_pf, log_pterm, log_r, log_r_unpenalized, avg_entropy

    def training_step(self, prompt, batch_idx):
        """Single training step: sample from policy or buffer, compute SubTB loss."""
        # Should always be (1, prompt_len)
        assert isinstance(prompt, dict)
        prompt["lm_input"] = prompt["lm_input"][0]  # [T, embed_dim]

        # Sample a sentence and get the reward
        if (
            random.random() < self.hparams.use_buffer_prob
            and self.reward_buffer.sample(self.hparams.n_samples, prompt["lm_input"])[0] is not None
        ):
            # Replay buffer sample
            action_seq, log_r = self.reward_buffer.sample(
                self.hparams.n_samples, prompt["lm_input"]
            )
            generated_text, lm_input_embedding, log_pf, log_pterm, _, log_r_unpenalized, avg_entropy = self.forward(
                prompt, action_seq=action_seq
            )
            # Undo buffer padding and re-apply current reward temperature
            log_r = log_r[:, : generated_text.shape[1]]
            log_r *= 1 / self.reward.temperature
        else:
            # On-policy sampling with optional forward-policy tempering
            if random.random() < self.hparams.pf_temp_prob:
                pf_temp = (
                    random.random()
                    * (self.hparams.pf_temp_high - self.hparams.pf_temp_low)
                    + self.hparams.pf_temp_low
                )
            else:
                pf_temp = 1.0
            generated_text, lm_input_embedding, log_pf, log_pterm, log_r, log_r_unpenalized, avg_entropy = self.forward(
                prompt, pf_temperature=pf_temp
            )
            # Add samples to replay buffer (with temperature removed for storage)
            self.reward_buffer.add_batch(
                prompt=prompt["lm_input"],
                sentences=generated_text,
                logrewards=log_r * self.reward.temperature,
            )

        # Compute SubTB (sub-trajectory balance) loss
        if self.hparams.goat_method == "GOAT":
            loss = modified_subtb_loss_without_eos_reward(
                log_pf=log_pf,
                log_r=log_r,
                log_pterm=log_pterm,
                generated_text=generated_text,
                termination_token_id=self.end_of_sentence_token_id,
                prompt_len=len(prompt["lm_input"]),
                subtb_lambda=self.hparams.subtb_lambda,
            )
        elif self.hparams.goat_method == "GOAT-stable":
            loss = modified_subtb_loss(
                log_pf=log_pf,
                log_r=log_r,
                log_pterm=log_pterm,
                generated_text=generated_text,
                termination_token_id=self.end_of_sentence_token_id,
                prompt_len=len(prompt["lm_input"]),
                subtb_lambda=self.hparams.subtb_lambda,
            )
        else:
            raise ValueError(f"Invalid goat_method: {self.hparams.goat_method}")

        # Log metrics
        _, last_log_r, last_log_r_unpenalized, sentence_len = get_termination_vals(
            generated_text=generated_text,
            log_pf=log_pf,
            log_pterm=log_pterm,
            log_r=log_r,
            log_r_unpenalized=log_r_unpenalized,
            termination_token_id=self.end_of_sentence_token_id,
            prompt_len=len(prompt["lm_input"]),
        )
        log_ps = last_log_r * self.reward.temperature
        log_ps_unpenalized = last_log_r_unpenalized * self.reward.temperature
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        self.log(
            "train/logR",
            last_log_r.mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/logP(s) (avg)",
            log_ps.mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/logP(s) (max)",
            log_ps.max(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/logP(s) unpenalized (avg)",
            log_ps_unpenalized.mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/logP(s) unpenalized (max)",
            log_ps_unpenalized.max(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/sentence_len",
            sentence_len.float().mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/logR_per_sentence_len",
            last_log_r.mean()/sentence_len.float().mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/avg_entropy",
            avg_entropy,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, prompt, batch_idx):
        """Single validation step: sample from policy and compute SubTB loss."""
        # Should always be (1, prompt_len)
        prompt["lm_input"] = prompt["lm_input"][0]

        # Sample a sentence and get the reward
        generated_text, lm_input_embedding, log_pf, log_pterm, log_r, log_r_unpenalized, avg_entropy = self.forward(
            prompt
        )

        # Compute SubTB loss
        if self.hparams.goat_method == "GOAT":
            loss = modified_subtb_loss_without_eos_reward(
                log_pf=log_pf,
                log_r=log_r,
                log_pterm=log_pterm,
                generated_text=generated_text,
                termination_token_id=self.end_of_sentence_token_id,
                prompt_len=len(prompt["lm_input"]),
                subtb_lambda=self.hparams.subtb_lambda,
            )
        elif self.hparams.goat_method == "GOAT-stable":
            loss = modified_subtb_loss(
                log_pf=log_pf,
                log_r=log_r,
                log_pterm=log_pterm,
                generated_text=generated_text,
                termination_token_id=self.end_of_sentence_token_id,
                prompt_len=len(prompt["lm_input"]),
                subtb_lambda=self.hparams.subtb_lambda,
            )
        else:
            raise ValueError(f"Invalid goat_method: {self.hparams.goat_method}")

        # Log metrics
        _, last_log_r, last_log_r_unpenalized, sentence_len = get_termination_vals(
            generated_text=generated_text,
            log_pf=log_pf,
            log_pterm=log_pterm,
            log_r=log_r,
            log_r_unpenalized=log_r_unpenalized,
            termination_token_id=self.end_of_sentence_token_id,
            prompt_len=len(prompt["lm_input"]),
        )
        log_ps = last_log_r * self.reward.temperature
        log_ps_unpenalized = last_log_r_unpenalized * self.reward.temperature
        self.log(
            "val/loss",
            loss,
            sync_dist=True,
            prog_bar=True,
        )
        self.log(
            "val/logR",
            last_log_r.mean(),
            sync_dist=True,
        )
        self.log(
            "val/logP(s) (avg)",
            log_ps.mean(),
            sync_dist=True,
        )
        self.log(
            "val/logP(s) (max)",
            log_ps.max(),
            sync_dist=True,
        )
        self.log(
            "val/logP(s) unpenalized (avg)",
            log_ps_unpenalized.mean(),
            sync_dist=True,
        )
        self.log(
            "val/logP(s) unpenalized (max)",
            log_ps_unpenalized.max(),
            sync_dist=True,
        )
        self.log(
            "val/sentence_len",
            sentence_len.float().mean(),
            sync_dist=True,
        )
        self.log(
            "val/logR_per_sentence_len",
            last_log_r.mean()/sentence_len.float().mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/avg_entropy",
            avg_entropy,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )


    def on_train_batch_start(self, prompt, batch_idx):
        """Update reward temperature and learning rate at the start of each batch."""
        reward_temp = self.get_reward_temp_at_step(self.global_step)
        lr = self.get_lr_at_step(self.global_step)
        self.reward.temperature = reward_temp
        for pg in self.optimizers().param_groups:
            pg["lr"] = lr

    def on_train_epoch_start(self):
        """Log scheduled quantities at the start of each training epoch."""
        self.log("scheduled/R_temperature", self.reward.temperature, sync_dist=True)
        self.log("scheduled/lr", self.get_lr_at_step(self.global_step), sync_dist=True)

    def on_validation_epoch_start(self):
        """Log Var(logR - logP(s)) using high-temperature exploration (should be ~0 for a well-trained GFN)."""
        log_rs, log_pfss = [], []
        val_data = self.trainer.datamodule.val_dataloader().dataset
        for prompt in val_data:
            prompt["lm_input"] = prompt["lm_input"][0].to(self.device)
            generated_text, lm_input_embedding, log_pf, log_pterm, log_r, log_r_unpenalized, _ = self.forward(
                prompt, pf_temperature=2.0
            )
            log_pfs, log_r, _, _ = get_termination_vals(
                generated_text=generated_text,
                log_pf=log_pf,
                log_pterm=log_pterm,
                log_r=log_r,
                log_r_unpenalized=log_r_unpenalized,
                termination_token_id=self.end_of_sentence_token_id,
                prompt_len=len(prompt["lm_input"]),
            )
            log_rs.append(log_r)
            log_pfss.append(log_pfs)
        log_rs, log_pfss = torch.cat(log_rs), torch.cat(log_pfss)
        self.log("val/Var(logR - logPf(s))", (log_rs - log_pfss).var(), sync_dist=True)

    def on_train_start(self):
        """Hook called at the start of training."""
        val_data = None

    def configure_optimizers(self):
        """Configure optimizer (AdamW or 8-bit AdamW for 4-bit models)."""
        if self.hparams.use_4bit:
            import bitsandbytes as bnb  # fmt: skip
            return bnb.optim.PagedAdamW8bit(self.model.parameters(), lr=self.hparams.lr)
        else:
            return torch.optim.AdamW(self.model.parameters(), lr=self.hparams.lr)
