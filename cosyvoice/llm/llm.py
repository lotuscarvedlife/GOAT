# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Dict, Optional, Callable, List, Generator
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Qwen2ForCausalLM
from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from cosyvoice.utils.common import IGNORE_ID
from cosyvoice.transformer.label_smoothing_loss import LabelSmoothingLoss
from cosyvoice.utils.common import th_accuracy
import csv
from openpyxl import Workbook
# import os
import datetime
from openpyxl import load_workbook

class TransformerLM(torch.nn.Module):
    def __init__(
            self,
            text_encoder_input_size: int,
            llm_input_size: int,
            llm_output_size: int,
            text_token_size: int,
            speech_token_size: int,
            text_encoder: torch.nn.Module,
            llm: torch.nn.Module,
            sampling: Callable,
            length_normalized_loss: bool = True,
            lsm_weight: float = 0.0,
            spk_embed_dim: int = 192,
    ):
        super().__init__()
        self.llm_input_size = llm_input_size
        self.speech_token_size = speech_token_size
        # 1. build text token inputs related modules
        self.text_embedding = torch.nn.Embedding(text_token_size, text_encoder_input_size)
        self.text_encoder = text_encoder
        self.text_encoder_affine_layer = nn.Linear(
            self.text_encoder.output_size(),
            llm_input_size
        )

        # 2. build speech token language model related modules
        self.sos_eos = 0
        self.task_id = 1
        self.llm_embedding = torch.nn.Embedding(2, llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 1)
        self.criterion_ce = LabelSmoothingLoss(
            size=speech_token_size + 1,
            padding_idx=IGNORE_ID,
            smoothing=lsm_weight,
            normalize_length=length_normalized_loss,
        )

        # 3. [Optional] build speech token related modules
        self.speech_embedding = torch.nn.Embedding(speech_token_size, llm_input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, llm_input_size)

        # 4. sampling method
        self.sampling = sampling

    def encode(
            self,
            text: torch.Tensor,
            text_lengths: torch.Tensor,
    ):
        encoder_out, encoder_mask = self.text_encoder(text, text_lengths, decoding_chunk_size=1, num_decoding_left_chunks=-1)
        encoder_out_lens = encoder_mask.squeeze(1).sum(1)
        encoder_out = self.text_encoder_affine_layer(encoder_out)
        return encoder_out, encoder_out_lens

    def pad_unpad_sequence(self, sos_eos_emb, embedding, text_token, text_token_len, task_id_emb, speech_token, speech_token_len):
        text_token = unpad_sequence(text_token, text_token_len.cpu(), batch_first=True)
        speech_token = unpad_sequence(speech_token, speech_token_len.cpu(), batch_first=True)
        lm_input = [torch.concat([sos_eos_emb.squeeze(dim=0), embedding[i], text_token[i], task_id_emb.squeeze(dim=0), speech_token[i]], dim=0)
                    for i in range(len(text_token))]
        lm_input_len = torch.tensor([i.size(0) for i in lm_input], dtype=torch.int32)
        lm_input = pad_sequence(lm_input, batch_first=True, padding_value=IGNORE_ID)
        return lm_input, lm_input_len

    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Args:
            text: (B, L, D)
            text_lengths: (B,)
            audio: (B, T, N) or (B, T)
            audio_lengths: (B,)
        """
        text_token = batch['text_token'].to(device)
        text_token_len = batch['text_token_len'].to(device)
        speech_token = batch['speech_token'].to(device)
        speech_token_len = batch['speech_token_len'].to(device)
        embedding = batch['embedding'].to(device)

        # 1. prepare llm_target
        lm_target = [torch.tensor([IGNORE_ID] * (2 + text_token_len[i]) + speech_token[i, :speech_token_len[i]].tolist() +
                                  [self.speech_token_size]) for i in range(text_token.size(0))]
        lm_target = pad_sequence(lm_target, batch_first=True, padding_value=IGNORE_ID).to(device)

        # 1. encode text_token
        text_token = self.text_embedding(text_token)
        text_token, text_token_len = self.encode(text_token, text_token_len)

        # 2. embedding projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)
        embedding = embedding.unsqueeze(1)

        # 3. eos and task_id
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)

        # 4. encode speech_token
        speech_token = self.speech_embedding(speech_token)

        # 5. unpad and pad
        lm_input, lm_input_len = self.pad_unpad_sequence(sos_eos_emb, embedding, text_token, text_token_len,
                                                         task_id_emb, speech_token, speech_token_len)

        # 6. run lm forward
        lm_output, lm_output_mask = self.llm(lm_input, lm_input_len.to(device))
        logits = self.llm_decoder(lm_output)
        loss = self.criterion_ce(logits, lm_target)
        acc = th_accuracy(logits.view(-1, self.speech_token_size + 1), lm_target, ignore_label=IGNORE_ID)
        return {'loss': loss, 'acc': acc}

    def sampling_ids(
            self,
            weighted_scores: torch.Tensor,
            decoded_tokens: List,
            sampling: int,
            ignore_eos: bool = True,
    ):
        while True:
            top_ids = self.sampling(weighted_scores, decoded_tokens, sampling)
            if (not ignore_eos) or (self.speech_token_size not in top_ids):
                break
        return top_ids

    @torch.inference_mode()
    def inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
    ) -> Generator[torch.Tensor, None, None]:
        if self.fp16 is True:
            embedding = embedding.half()

        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.text_embedding(text)

        # 1. encode text
        text, text_len = self.encode(text, text_len)

        # 2. encode embedding
        if embedding.shape[0] != 0:
            embedding = F.normalize(embedding, dim=1)
            embedding = self.spk_embed_affine_layer(embedding)
            embedding = embedding.unsqueeze(dim=1)
        else:
            embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device).to(text.dtype)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)

        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        # 5. step by step decode
        out_tokens = []
        offset = 0
        att_cache, cnn_cache = torch.zeros((0, 0, 0, 0), device=lm_input.device), torch.zeros((0, 0, 0, 0), device=lm_input.device)
        for i in range(max_len):
            y_pred, att_cache, cnn_cache = self.llm.forward_chunk(lm_input, offset=offset, required_cache_size=-1,
                                                                  att_cache=att_cache, cnn_cache=cnn_cache,
                                                                  att_mask=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]),
                                                                                                 device=lm_input.device)).to(torch.bool))
            logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
            # force continue decode first token
            if i == 0:
                logp[:, self.speech_token_size] = -float('inf')
            top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=True if i < min_len else False).item()
            if top_ids == self.speech_token_size:
                break
            # in stream mode, yield token one by one
            yield top_ids
            out_tokens.append(top_ids)
            offset += lm_input.size(1)
            lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)

class Qwen2Encoder(torch.nn.Module):
    def __init__(self, pretrain_path):
        super().__init__()
        self.model = Qwen2ForCausalLM.from_pretrained(pretrain_path)

    def forward_one_step(self, xs, masks, cache=None):
        input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        xs = outs.hidden_states[-1]
        new_cache = outs.past_key_values
        return xs, new_cache
    
    def forward_all(self, xs):
        outs = self.model(
            inputs_embeds=xs,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
            # past_key_values=cache,
        )
        # print("we have entered into forward all function")
        xs = outs.hidden_states[-1]
        # new_cache = outs.past_key_values
        return xs


class Qwen2LM(torch.nn.Module):
    def __init__(
            self,
            llm_input_size: int,
            llm_output_size: int,
            speech_token_size: int,
            llm: torch.nn.Module,
            sampling: Callable,
            length_normalized_loss: bool = True,
            lsm_weight: float = 0.0,
    ):
        super().__init__()
        self.llm_input_size = llm_input_size
        self.llm_output_size = llm_output_size
        self.speech_token_size = speech_token_size

        # 2. build speech token language model related modules
        self.sos_eos = 0
        self.task_id = 1
        self.fill_token = 2

        self.llm_embedding = torch.nn.Embedding(2, llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 3)
        self.criterion_ce = LabelSmoothingLoss(
            size=speech_token_size + 3,
            padding_idx=IGNORE_ID,
            smoothing=lsm_weight,
            normalize_length=length_normalized_loss,
        )

        # 3. [Optional] build speech token related modules
        self.speech_embedding = torch.nn.Embedding(speech_token_size + 3, llm_input_size)

        # 4. sampling method
        self.sampling = sampling

    def sampling_ids(
            self,
            weighted_scores: torch.Tensor,
            decoded_tokens: List,
            sampling: int,
            ignore_eos: bool = True,
    ):
        num_trials, max_trials = 0, 100
        while True:
            top_ids = self.sampling(weighted_scores, decoded_tokens, sampling)
            if (not ignore_eos) or (self.speech_token_size not in top_ids):
                break
            num_trials += 1
            if num_trials > max_trials:
                raise RuntimeError('sampling reaches max_trials {} and still get eos when ignore_eos is True, check your input!'.format(max_trials))
        return top_ids

    @torch.inference_mode()
    def inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
            vocab_alpha = -50,
            use_lora_sampling = False,
            recording_reward = False,
            use_lora_model = False,
            vocab_naughty = None,
            record_file_name = "",
    ) -> Generator[torch.Tensor, None, None]:
        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.llm.model.model.embed_tokens(text)

        # 2. encode embedding
        embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device).to(text.dtype)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)
        prompt_len = lm_input.shape[1]

        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        # 4.5 add vocab_naughty_mask = [1950, 4137, 2031]
        vocab_naughty_mask = None
        if vocab_naughty is not None:
            vocab_naughty_mask = torch.zeros(self.speech_token_size+3, dtype=torch.bool)
            vocab_naughty_mask[vocab_naughty] = True

        # 5. step by step decode
        out_tokens = []
        state = lm_input.clone()
        cache = None
        # record_rank = []
        # record_lines_top_var = []
        for i in range(max_len):
            y_pred, cache = self.llm.forward_one_step(lm_input,
                                                      masks=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=lm_input.device)).to(torch.bool),
                                                      cache=cache)
            if use_lora_sampling == False:
                logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
                top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=True if i < min_len else False).item()
            else:
                # ---------------- GFN Sampling ----------------- #
                temperature = 1  # no temperature for validation sampling in GFNFT
                logp = self.llm_decoder(y_pred[:, -1])
                prob = logp.softmax(dim=-1)
                modified_logits = logp.clone().detach()
                assert modified_logits.shape[0]==1 and modified_logits.dim()==2
                # Enforce minimum length: suppress termination token
                if i < min_len:
                    modified_logits[:, self.speech_token_size] = -torch.inf
                # Enforce maximum length: force termination
                elif i >= max_len-1:
                    mask = [True] * modified_logits.shape[1]
                    mask[self.speech_token_size] = False
                    modified_logits[:, mask] = -torch.inf
                # Suppress special tokens beyond the speech vocab
                modified_logits[:, self.speech_token_size+1:] = -torch.inf
                if vocab_naughty_mask is not None:
                    modified_logits[:, vocab_naughty_mask] += vocab_alpha
                # Apply temperature and sample
                prob = (modified_logits / temperature).softmax(dim=-1)
                top_ids = torch.multinomial(prob.squeeze(dim=0), num_samples=1).item()
                # ---------------- GFN Sampling ----------------- #
            if top_ids == self.speech_token_size:
                break
            if top_ids > self.speech_token_size:
                continue
            # in stream mode, yield token one by one
            yield top_ids
            out_tokens.append(top_ids)
            lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)
            state = torch.cat([state, lm_input], dim=1)


        if recording_reward and use_lora_model==False:
            # --- Score computation (base model reward recording) ---
            out_tokens = torch.tensor(out_tokens[:], device=device).unsqueeze(0)
            state = state[:, :].to(device)
            assert state.shape[0] == 1, state.shape
            y_pred, _= self.llm.forward_one_step(state,
                                                masks=torch.tril(torch.ones((1, state.shape[1], state.shape[1]),
                                                                            device=device)).to(torch.bool)
                                                )
            logits = self.llm_decoder(y_pred)
            # get rid of the first few tokens (prompt portion)
            logits = logits[:, prompt_len - 1 :]
            logprob = logits.log_softmax(-1)
            # Gather log-prob of the generated tokens
            token_ids = out_tokens.unsqueeze(-1)
            logPF = logprob[:, :-1].gather(-1, token_ids).squeeze(-1)
            logP = logPF.cumsum(dim=-1)  # logP(generated[:i+1] | prompt)
            # Reward = logP(terminate at step i | prompt + generated[:i+1])
            reward = logprob[
                :, :, self.speech_token_size
            ]  # logP(generated[i+1]=term | prompt + generated[:i+1])
            # Full sentence probability = prefix prob + termination prob
            reward[:, 1:] += logP  # logP(generated[:i] + term | prompt)
            # Mask positions after the first termination token
            non_term_mask = (out_tokens != self.speech_token_size)
            non_term_mask = torch.cat(
                (
                    non_term_mask.new_ones(non_term_mask.shape[0], 1),
                    non_term_mask,
                ),
                dim=-1,
            )  # Start (i.e., empty) state has never terminated
            reward[~non_term_mask] = 0.0
            # Penalize sequences shorter than min_len
            min_len = 1
            reward = torch.where(non_term_mask.cumsum(dim=-1) - 1 < min_len, -99, reward)

            # --- Record per-token log-prob rewards ---
            with open("record_reward_of_logp_self_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
                writer = csv.writer(rec_csvfile)
                row = [str(a) for a in logPF[0].tolist()]
                writer.writerow(row)
            with open("record_entropies_self_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
                epsilon = 1e-10
                writer = csv.writer(rec_csvfile)
                entropies = []
                for logp in logprob[0, :-1]:  # all timesteps except the last
                    prob = torch.exp(logp)
                    prob = prob / prob.sum()
                    entropy = -torch.sum(prob * torch.log(prob + epsilon)).item()
                    entropies.append(str(entropy))

                writer.writerow(entropies)
            with open("record_sampled_tokens_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
                writer = csv.writer(rec_csvfile)
                row = out_tokens[0].tolist()
                writer.writerow(row)

            with open("record_rank_self_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
                writer = csv.writer(rec_csvfile)
                ranks = []
                for logp, token_id in zip(logprob[0, :-1], out_tokens.squeeze(0)):  # all timesteps except the last
                    sorted_indices = torch.argsort(logp, descending=True)
                    rank = torch.where(sorted_indices == token_id)[0].item()
                    ranks.append(str(rank))
                
                writer.writerow(ranks)

            # --- End of reward recording ---
                

    @torch.inference_mode()
    def cal_lora_model_reward(self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            out_tokens: torch.Tensor,
            vocab_alpha = -50,
            vocab_naughty = None,
            record_file_name = "",
    ) -> Generator[torch.Tensor, None, None]:
        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.llm.model.model.embed_tokens(text)

        # 2. encode embedding
        embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device).to(text.dtype)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)
        prompt_len = lm_input.shape[1]

        # 4.5 add vocab_naughty_mask = [1950, 4137, 2031]
        vocab_naughty_mask = None
        if vocab_naughty is not None:
            vocab_naughty_mask = torch.zeros(self.speech_token_size+3, dtype=torch.bool)
            vocab_naughty_mask[vocab_naughty] = True

        # 5. step by step decode
        # out_tokens = []
        state = lm_input.clone()
        cache = None
        lm_input = self.speech_embedding(out_tokens.unsqueeze(0))
        state = torch.cat([state, lm_input], dim=1)

        out_tokens = out_tokens.unsqueeze(0)
        assert state.shape[0] == 1, state.shape
        y_pred, _= self.llm.forward_one_step(state, 
                                            masks=torch.tril(torch.ones((1, state.shape[1], state.shape[1]), 
                                                                        device=device)).to(torch.bool)
                                            )
        logits = self.llm_decoder(y_pred)
        # get rid of the first few tokens (prompt portion)
        logits = logits[:, prompt_len - 1 :]
        # vocab_naughty_mask = [1950, 4137, 2031]
        if vocab_naughty_mask is not None:
            logits[:, :, vocab_naughty_mask] += vocab_alpha
        logprob = logits.log_softmax(-1)
        # Gather log-prob of the generated tokens
        token_ids = out_tokens.unsqueeze(-1)
        logPF = logprob[:, :-1].gather(-1, token_ids).squeeze(-1)
        logP = logPF.cumsum(dim=-1)  # logP(generated[:i+1] | prompt)
        # Reward = logP(terminate at step i | prompt + generated[:i+1])
        reward = logprob[
            :, :, self.speech_token_size
        ]  # logP(generated[i+1]=term | prompt + generated[:i+1])
        # Full sentence probability = prefix prob + termination prob
        reward[:, 1:] += logP  # logP(generated[:i] + term | prompt)
        # Mask positions after the first termination token
        non_term_mask = (out_tokens != self.speech_token_size)
        non_term_mask = torch.cat(
            (
                non_term_mask.new_ones(non_term_mask.shape[0], 1),
                non_term_mask,
            ),
            dim=-1,
        )  # Start (i.e., empty) state has never terminated
        reward[~non_term_mask] = 0.0

        # --- Reward recording (disabled) ---
        # with open("record_reward_of_logp_lora_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
        #     writer = csv.writer(rec_csvfile)
        #     row = [str(a) for a in logPF[0].tolist()]
        #     writer.writerow(row)
        # with open("record_entropies_lora_"+record_file_name+".csv", "a", newline='', encoding='utf-8') as rec_csvfile:
        #         epsilon = 1e-10
        #         writer = csv.writer(rec_csvfile)
        #         entropies = []
        #         for logp in logprob[0, :-1]:  # all timesteps except the last
        #             prob = torch.exp(logp)
        #             prob = prob / prob.sum()
        #             entropy = -torch.sum(prob * torch.log(prob + epsilon)).item()
        #             entropies.append(str(entropy))

        #         writer.writerow(entropies)
        # --- End of reward recording ---