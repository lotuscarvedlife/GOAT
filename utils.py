import torch
import heapq
import pickle
import gzip
import editdistance
import spacy
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


def lora_to_base(model):
    """Disable LoRA adapters and switch to base (reference) model mode."""
    model.base_model.disable_adapter_layers()
    model.eval()


def base_to_lora(model):
    """Enable LoRA adapters and switch back to trainable mode."""
    model.base_model.enable_adapter_layers()
    model.train()


@torch.no_grad()
def score_fast_plus_entropies_without_term_reward(
    model,
    encoded_input,
    generated_tokens,
    termination_token_id,
    min_len,
    skip_first,
    vocab_nice_mask=None,
    vocab_naughty_mask=None,
    vocab_alpha=-99,
    prompt_cache=None,
):
    """Score a batch of sequences using the frozen base model (GOAT variant).

    Computes log-probabilities and reward for each step without including
    the termination token probability in the reward. Temperature scaling is
    applied externally by the caller.

    Args:
        model: base model (LoRA disabled)
        encoded_input: full input sequence embeddings [B, seq_len, embed_dim]
        generated_tokens: generated token ids [B, T]
        termination_token_id: id of the end-of-sentence token
        min_len: minimum sentence length constraint
        skip_first: number of prefix (prompt) tokens to skip in scoring
        vocab_nice_mask: boolean mask for tokens to boost
        vocab_naughty_mask: boolean mask for tokens to suppress
        vocab_alpha: logit bias applied to masked vocab entries
        prompt_cache: not used

    Returns:
        reward: log reward at each position [B, T+1]
        reward_unpenalized: same as reward (no additional penalty)
        avg_entropy: average per-step entropy over all active positions
    """
    if prompt_cache is None:
        y_pred = model.llm.forward_all(encoded_input)
        logits = model.llm_decoder(y_pred)          # [B, sentence_len, codebook_size]
    else:
        raise NotImplementedError("DO NOT USE CACHE for scoring")

    # Strip prompt portion: keep logits from prompt_last onward
    logits = logits[:, skip_first - 1 :]

    # Apply vocabulary preferences
    if vocab_nice_mask is not None:
        logits[:, :, ~vocab_nice_mask] += vocab_alpha
    elif vocab_naughty_mask is not None:
        logits[:, :, vocab_naughty_mask] += vocab_alpha
    logits[:, :, termination_token_id + 1:] = -torch.inf

    logprob = logits.log_softmax(-1)

    # Gather log-prob of the actually generated tokens
    token_ids = generated_tokens.unsqueeze(-1)
    logPF = logprob[:, :-1].gather(-1, token_ids).squeeze(-1)
    logP = logPF.cumsum(dim=-1)  # logP(generated[:i+1] | prompt)

    # Initialise reward (termination probability at each step)
    reward = torch.zeros_like(logprob[
        :, :, termination_token_id
    ])
    # Reward at step i = cumulative logPF up to step i-1 + logP(term at step i)
    reward[:, 1:] += logP  # logP(generated[:i] + term | prompt)

    # Mask out positions after termination
    non_term_mask = (generated_tokens != termination_token_id)
    non_term_mask = torch.cat(
        (
            non_term_mask.new_ones(non_term_mask.shape[0], 1),
            non_term_mask,
        ),
        dim=-1,
    )  # Start (i.e., empty) state has never terminated
    reward[~non_term_mask] = 0.0
    reward_unpenalized = reward.clone()

    # Average entropy over active steps
    epsilon = 1e-10
    entropies = []
    for s in range(logprob.shape[0]):
        entropies_in_a_sentence = []
        for logp in logprob[s, non_term_mask[s]]:
            prob = torch.exp(logp)
            prob = prob / prob.sum()
            entropy = -torch.sum(prob * torch.log(prob + epsilon)).item()
            entropies_in_a_sentence.append(entropy)
        entropies.append(sum(entropies_in_a_sentence) / len(entropies_in_a_sentence))

    return reward, reward_unpenalized, sum(entropies) / len(entropies)


@torch.no_grad()
def score_fast_plus_entropies_with_temp_softmax_rewardscaling(
    model,
    encoded_input,
    generated_tokens,
    termination_token_id,
    min_len,
    skip_first,
    vocab_nice_mask=None,
    vocab_naughty_mask=None,
    vocab_alpha=-99,
    prompt_cache=None,
    reward_temp=1.0,
    reward_scaling=1.0,
):
    """Score a batch of sequences using the frozen base model (GOAT-stable variant).

    Applies temperature scaling and reward scaling inside the log-softmax
    for more stable GFN training. Entropy is computed from the un-scaled
    distribution.

    Args:
        model: base model (LoRA disabled)
        encoded_input: full input sequence embeddings [B, seq_len, embed_dim]
        generated_tokens: generated token ids [B, T]
        termination_token_id: id of the end-of-sentence token
        min_len: minimum sentence length constraint
        skip_first: number of prefix (prompt) tokens to skip in scoring
        vocab_nice_mask: boolean mask for tokens to boost
        vocab_naughty_mask: boolean mask for tokens to suppress
        vocab_alpha: logit bias applied to masked vocab entries
        prompt_cache: not used
        reward_temp: temperature for reward softmax
        reward_scaling: multiplicative reward scaling factor

    Returns:
        reward: tempered log reward at each position [B, T+1]
        reward_unpenalized: same as reward
        avg_entropy: average per-step entropy (from raw distribution)
    """
    if prompt_cache is None:
        y_pred = model.llm.forward_all(encoded_input)
        logits = model.llm_decoder(y_pred)          # [B, sentence_len, codebook_size]
    else:
        raise NotImplementedError("DO NOT USE CACHE for scoring")

    # Strip prompt portion
    logits = logits[:, skip_first - 1 :]

    # Apply vocabulary preferences
    if vocab_nice_mask is not None:
        logits[:, :, ~vocab_nice_mask] += vocab_alpha
    elif vocab_naughty_mask is not None:
        logits[:, :, vocab_naughty_mask] += vocab_alpha
    logits[:, :, termination_token_id + 1:] = -torch.inf

    # Save raw logits for entropy computation (before temperature)
    logits_raw_for_entropy = logits.clone().detach()

    # Temperature scaling + reward scaling
    logits = logits / reward_temp
    logprob = logits.log_softmax(-1) + torch.log(
        torch.tensor(reward_scaling, dtype=logits.dtype, device=logits.device)
    )

    # Gather log-prob of the actually generated tokens
    token_ids = generated_tokens.unsqueeze(-1)
    logPF = logprob[:, :-1].gather(-1, token_ids).squeeze(-1)
    logP = logPF.cumsum(dim=-1)  # logP(generated[:i+1] | prompt)

    # Reward = logP(terminate at step i | prompt + generated[:i+1])
    reward = logprob[
        :, :, termination_token_id
    ]
    # Full sentence probability = prefix prob + termination prob
    reward[:, 1:] += logP  # logP(generated[:i] + term | prompt)

    # Mask out positions after termination
    non_term_mask = (generated_tokens != termination_token_id)
    non_term_mask = torch.cat(
        (
            non_term_mask.new_ones(non_term_mask.shape[0], 1),
            non_term_mask,
        ),
        dim=-1,
    )  # Start (i.e., empty) state has never terminated
    reward[~non_term_mask] = 0.0
    reward_unpenalized = reward.clone()

    # Average entropy from raw (un-tempered) distribution
    logprob_raw = logits_raw_for_entropy.log_softmax(-1)
    epsilon = 1e-10
    entropies = []
    for s in range(logprob.shape[0]):
        entropies_in_a_sentence = []
        for logp in logprob_raw[s, non_term_mask[s]]:
            prob = torch.exp(logp)
            prob = prob / prob.sum()
            entropy = -torch.sum(prob * torch.log(prob + epsilon)).item()
            entropies_in_a_sentence.append(entropy)
        entropies.append(sum(entropies_in_a_sentence) / len(entropies_in_a_sentence))

    return reward, reward_unpenalized, sum(entropies) / len(entropies)


class FrozenModelSentenceGivenPrompt:
    """Reward function based on a frozen reference language model.

    Scores generated sentences under a frozen base model to provide a
    log-probability reward signal for GFN training.

    Two variants are supported:
      - "GOAT": termination reward excluded, temperature applied externally
      - "GOAT-stable": temperature + reward scaling applied internally for stability
    """

    def __init__(
        self,
        sentence_token_id,
        temperature=1.0,
        min_len=1,
        vocab_alpha=-50.0,
        vocab_nice_mask=None,
        vocab_naughty_mask=None,
        sentence_validator=None,
        valid_sentence_alpha=None,
        goat_method="GOAT-stable",
        reward_scaling=0.95,
    ):
        assert (
            sentence_validator is None
            and valid_sentence_alpha is None
            or sentence_validator is not None
            and valid_sentence_alpha is not None
        )
        assert goat_method in ("GOAT", "GOAT-stable"), \
            f"Invalid goat_method: {goat_method}, must be 'GOAT' or 'GOAT-stable'"

        self.temperature = temperature
        self.sentence_token_id = sentence_token_id
        self.vocab_nice_mask = vocab_nice_mask
        self.vocab_naughty_mask = vocab_naughty_mask
        self.vocab_alpha = vocab_alpha
        self.min_len = min_len
        self.sentence_validator = sentence_validator
        self.valid_sentence_alpha = valid_sentence_alpha
        self.goat_method = goat_method
        self.reward_scaling = reward_scaling

    def score(self, input_batch, generated_tokens, prompt_length, model):
        """Compute reward for a batch of generated sequences.

        Temporarily disables LoRA adapters so scoring uses the frozen base model.
        """
        # Switch to base model for scoring
        lora_to_base(model)
        training = model.training
        model.eval()

        if self.goat_method == "GOAT":
            reward, reward_unpenalized, avg_entropy = score_fast_plus_entropies_without_term_reward(
                model=model,
                encoded_input=input_batch,
                generated_tokens=generated_tokens,
                termination_token_id=self.sentence_token_id,
                skip_first=prompt_length,
                vocab_nice_mask=self.vocab_nice_mask,
                vocab_naughty_mask=self.vocab_naughty_mask,
                vocab_alpha=self.vocab_alpha,
                min_len=self.min_len,
            )
            reward /= self.temperature
            reward_unpenalized /= self.temperature
        elif self.goat_method == "GOAT-stable":
            reward, reward_unpenalized, avg_entropy = score_fast_plus_entropies_with_temp_softmax_rewardscaling(
                model=model,
                encoded_input=input_batch,
                generated_tokens=generated_tokens,
                termination_token_id=self.sentence_token_id,
                skip_first=prompt_length,
                vocab_nice_mask=self.vocab_nice_mask,
                vocab_naughty_mask=self.vocab_naughty_mask,
                vocab_alpha=self.vocab_alpha,
                min_len=self.min_len,
                reward_temp=self.temperature,
                reward_scaling=self.reward_scaling,
            )
        else:
            raise ValueError(f"Invalid goat_method: {self.goat_method}")

        base_to_lora(model)
        if training:
            model.train()

        if self.sentence_validator is not None:
            raise NotImplementedError("sentence_validator is not implemented")

        return reward, reward_unpenalized, avg_entropy


def generate_and_return_termination_logprob(
    model,
    encoded_prompt,
    termination_token_id,
    reward_fn,
    vocab_nice_mask=None,
    vocab_naughty_mask=None,
    vocab_alpha=-99,
    max_len=10,
    min_len=0,
    temperature=1.0,
    top_k=999999,
    top_p=1.0,
    action_seq=None,
    skip_rewards=False,
):
    """Autoregressively generate sequences and return per-step log-probs and rewards.

    Args:
        model: the generation model (with LoRA enabled)
        encoded_prompt: dict with 'lm_input' and 'target_text_token_len'
        termination_token_id: end-of-sentence token id
        reward_fn: callable that scores generated sequences
        vocab_nice_mask: tokens to boost in sampling
        vocab_naughty_mask: tokens to suppress in sampling
        vocab_alpha: logit bias for masked tokens
        max_len: maximum generation length
        min_len: minimum generation length (overridden by target_text_token_len * 2)
        temperature: sampling temperature
        top_k: top-k sampling cutoff
        top_p: nucleus sampling cutoff
        action_seq: if provided, generate tokens deterministically from this sequence
        skip_rewards: if True, skip reward computation

    Returns:
        generated_tokens: [B, T] generated token ids
        state: full sequence embeddings
        log_pf: [B, T] forward policy log-probs
        log_pterm: [B, T] termination log-probs
        log_r: [B, T] log rewards
        log_r_unpenalized: [B, T] unpenalized log rewards
        avg_entropy: average per-step entropy
    """
    # Minimum length is based on target token length
    min_len = encoded_prompt["target_text_token_len"] * 2
    encoded_prompt = encoded_prompt["lm_input"]

    active_seqs = torch.ones(encoded_prompt.size(0)).bool().to(encoded_prompt.device)
    state = encoded_prompt.clone()

    log_pf = []
    log_pterm = []

    lm_input = state  # current input to the LLM
    cache = None      # KV cache
    generated_tokens = []

    for i in range(max_len + 1):
        # Forward one step
        y_pred, cache = model.llm.forward_one_step(
            lm_input,
            masks=torch.tril(
                torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=lm_input.device)
            ).to(torch.bool),
            cache=cache,
        )

        logits = model.llm_decoder(y_pred[:, -1])

        if action_seq is None:
            with torch.no_grad():
                prob = logits.softmax(dim=-1)
                modified_logits = logits.clone().detach()

                # Top-k filtering
                if top_k < 999999:
                    modified_logits[prob >= prob.topk(top_k)] = -torch.inf

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_probs, _ = torch.sort(prob, dim=-1, descending=True)
                    cumsum_prob = torch.cumsum(sorted_probs, dim=-1)
                    nucleus = cumsum_prob < top_p
                    nucleus = torch.cat(
                        [
                            nucleus.new_ones(nucleus.shape[:-1] + (1,)),
                            nucleus[..., :-1],
                        ],
                        dim=-1,
                    )
                    modified_logits[~nucleus] = -torch.inf

                # Min / max length constraints
                if i < min_len:
                    modified_logits[:, termination_token_id] = -torch.inf
                elif i >= max_len:
                    mask = [True] * modified_logits.shape[1]
                    mask[termination_token_id] = False
                    modified_logits[:, mask] = -torch.inf

                # Vocabulary preferences
                if vocab_nice_mask is not None:
                    modified_logits[:, ~vocab_nice_mask] += vocab_alpha
                if vocab_naughty_mask is not None:
                    modified_logits[:, vocab_naughty_mask] += vocab_alpha

                # Suppress special tokens beyond speech vocab
                modified_logits[:, termination_token_id + 1:] = -torch.inf

                # Temperature and sample
                prob = (modified_logits / temperature).softmax(dim=-1)
                token_ids = torch.multinomial(prob, num_samples=1)  # [B, 1]
        else:
            # Deterministic generation from action_seq (e.g., replay buffer)
            if i >= action_seq.size(-1):
                token_ids = (
                    torch.ones_like(action_seq[:, 0]) * termination_token_id
                ).unsqueeze(-1)
            else:
                token_ids = action_seq[:, i].unsqueeze(-1)

        # Replace token with termination for already-finished sequences
        token_ids = torch.where(
            active_seqs.unsqueeze(-1),
            token_ids,
            termination_token_id,
        )

        # Compute log-probs from raw logits (with vocab biases applied)
        if vocab_nice_mask is not None:
            logits[:, ~vocab_nice_mask] += vocab_alpha
        if vocab_naughty_mask is not None:
            logits[:, vocab_naughty_mask] += vocab_alpha
        logprob = logits.log_softmax(dim=-1)

        # Record termination probability for active sequences
        log_pterm.append(
            torch.where(
                active_seqs,
                logprob[:, termination_token_id],
                0,
            )
        )

        # Update active mask
        active_seqs = active_seqs * (token_ids != termination_token_id).squeeze(-1)

        # Record forward policy log-prob
        log_pf.append(
            torch.where(
                active_seqs,
                logprob.gather(-1, token_ids).squeeze(-1),
                0,
            )
        )

        generated_tokens.append(token_ids)

        # Embed the next token and append to state
        lm_input = model.speech_embedding(token_ids)
        assert lm_input.shape[0] == state.shape[0] and lm_input.shape[2] == state.shape[2], \
            f"lm_input.shape: {lm_input.shape}, state.shape: {state.shape}"
        state = torch.cat([state, lm_input], dim=1)

        # Early exit if all sequences have terminated
        if torch.all(~active_seqs):
            break

    log_pf = torch.stack(log_pf, dim=1)
    log_pterm = torch.stack(log_pterm, dim=1)
    generated_tokens = torch.cat(generated_tokens, dim=-1)  # [B, T]

    # Compute rewards
    if skip_rewards:
        log_r, log_r_unpenalized = None, None
    else:
        # Score all intermediate states (exclude last token which is guaranteed termination)
        log_r, log_r_unpenalized, avg_entropy = reward_fn(
            input_batch=state[:, :-1], generated_tokens=generated_tokens[:, :-1]
        )

    return generated_tokens, state, log_pf, log_pterm, log_r, log_r_unpenalized, avg_entropy


def modified_subtb_loss(
    log_pf,
    log_r,
    log_pterm,
    generated_text,
    termination_token_id,
    prompt_len,
    subtb_lambda=1.0,
):
    """Modified Sub-Trajectory Balance loss (GOAT-stable).

    Uses per-step rewards that include termination probability at each state,
    giving a flow-consistent GFN objective.

    Args:
        log_pf: [B, T] forward policy log-probs
        log_r: [B, T] log rewards
        log_pterm: [B, T] termination log-probs
        generated_text: [B, T] generated token ids
        termination_token_id: end-of-sentence token id
        prompt_len: length of the prompt (unused, kept for API consistency)
        subtb_lambda: lambda weighting for sub-trajectory lengths

    Returns:
        scalar SubTB loss
    """
    assert (
        log_pf.shape[1]
        == log_r.shape[1]
        == log_pterm.shape[1]
        == generated_text.shape[1]
    ), f"Shape mismatch: log_pf {log_pf.shape}, log_r {log_r.shape}, log_pterm {log_pterm.shape}, generated_text {generated_text.shape}"
    assert (
        log_pf.shape[1] > 1
    ), "Need at least one transition before terminating"

    delta = (
        log_r[:, :-1]
        + log_pf[:, :-1]
        + log_pterm[:, 1:]
        - log_r[:, 1:]
        - log_pterm[:, :-1]
    )
    delta_cumsum = torch.cat([torch.zeros_like(delta[:, :1]), delta], 1).cumsum(1)

    # Mask tokens after the termination position
    mask = (generated_text[:, :-1] == termination_token_id).cumsum(-1) >= 1

    batch_loss = 0.0
    total_lambda = 0.0
    generated_len = generated_text.shape[1]
    for subtraj_len in range(1, generated_len):
        subtb_term = (
            delta_cumsum[:, subtraj_len:] - delta_cumsum[:, :-subtraj_len]
        ) ** 2
        subtb_term[mask[:, subtraj_len - 1 :]] = 0
        batch_loss += subtb_lambda ** (subtraj_len - 1) * subtb_term.sum()
        total_lambda += (
            subtb_lambda ** (subtraj_len - 1) * (~mask[:, subtraj_len - 1 :]).sum()
        )
    batch_loss /= total_lambda

    return batch_loss


def modified_subtb_loss_without_eos_reward(
    log_pf,
    log_r,
    log_pterm,
    generated_text,
    termination_token_id,
    prompt_len,
    subtb_lambda=1.0,
):
    """Modified Sub-Trajectory Balance loss without end-of-sentence reward (GOAT).

    Excludes termination probability from the per-step reward, matching the
    original GOAT formulation.
    """
    assert (
        log_pf.shape[1]
        == log_r.shape[1]
        == log_pterm.shape[1]
        == generated_text.shape[1]
    ), f"Shape mismatch: log_pf {log_pf.shape}, log_r {log_r.shape}, log_pterm {log_pterm.shape}, generated_text {generated_text.shape}"
    assert (
        log_pf.shape[1] > 1
    ), "Need at least one transition before terminating"

    delta = (
        log_r[:, :-1]
        + log_pf[:, :-1]
        - log_r[:, 1:]
    )
    delta_cumsum = torch.cat([torch.zeros_like(delta[:, :1]), delta], 1).cumsum(1)

    # Mask tokens after the termination position
    mask = (generated_text[:, :-1] == termination_token_id).cumsum(-1) >= 1

    batch_loss = 0.0
    total_lambda = 0.0
    generated_len = generated_text.shape[1]
    for subtraj_len in range(1, generated_len):
        subtb_term = (
            delta_cumsum[:, subtraj_len:] - delta_cumsum[:, :-subtraj_len]
        ) ** 2
        subtb_term[mask[:, subtraj_len - 1 :]] = 0
        batch_loss += subtb_lambda ** (subtraj_len - 1) * subtb_term.sum()
        total_lambda += (
            subtb_lambda ** (subtraj_len - 1) * (~mask[:, subtraj_len - 1 :]).sum()
        )
    batch_loss /= total_lambda

    return batch_loss


def get_termination_vals(
    generated_text,
    log_pf,
    log_pterm,
    log_r,
    log_r_unpenalized,
    termination_token_id,
    prompt_len,
):
    """Extract values at the termination position of each sequence.

    Args:
        generated_text: [B, T] generated token ids
        log_pf: [B, T] forward policy log-probs
        log_pterm: [B, T] termination log-probs
        log_r: [B, T] log rewards
        log_r_unpenalized: [B, T] unpenalized log rewards
        termination_token_id: end-of-sentence token id
        prompt_len: prompt length (unused, kept for API consistency)

    Returns:
        log_pfs: log P(s | x) at termination for each sequence
        log_r: log reward at termination for each sequence
        log_r_unpenalized: unpenalized log reward at termination
        gen_len: number of generated tokens before termination
    """
    batch_idx = torch.arange(generated_text.size(0))
    gen_len = (
        (generated_text == termination_token_id).byte().argmax(dim=-1)
    )
    if log_pf is None and log_pterm is None:
        log_pfs = None
    else:
        # Prepend 0 column for cumsum, drop last column
        log_pf = torch.cat([torch.zeros_like(log_pf[:, :1]), log_pf], dim=-1)[:, :-1]
        # logP(s) = cumsum of forward probs + termination prob at the final step
        log_pfs = log_pf.cumsum(dim=-1) + log_pterm
        log_pfs = log_pfs[batch_idx, gen_len]

    log_r = log_r[batch_idx, gen_len]
    log_r_unpenalized = log_r_unpenalized[batch_idx, gen_len]
    return log_pfs, log_r, log_r_unpenalized, gen_len


class ReplayBuffer:
    """Priority replay buffer that keeps the highest-reward sequences per prompt.

    Uses a min-heap per prompt to maintain the top buffer_size items by
    log-reward. Uses edit-distance deduplication to avoid near-duplicate entries.

    Buffer structure:
        self._buffer[prompt_str] = {
            "tensor_prompt": prompt embedding tensor,
            "sentences": min-heap of (logreward, str_sentence, tensor_sentence, full_logrewards),
            "exists": set of sentence strings for fast duplicate checking,
        }
    """

    def __init__(self, buffer_size, termination_token_id, sim_tolerance=0.25):
        self.buffer_size = buffer_size
        self.termination_token_id = termination_token_id
        self.sim_tolerance = sim_tolerance
        self.reset()

    def reset(self):
        """Clear all entries from the buffer."""
        self._buffer = {}

    def add(self, item):
        """Add a single item to the buffer.

        The item is skipped if it duplicates an existing entry or if it is
        within sim_tolerance edit distance of a higher-reward entry.
        """
        str_prompt = item["str_prompt"]
        if item["str_sentence"] in self._buffer[str_prompt]["exists"]:
            return

        tokenized_sentence = [
            x
            for x in item["tensor_sentence"].tolist()
            if x != self.termination_token_id
        ]
        for buffer_item in self._buffer[str_prompt]["sentences"]:
            tokenized_existing_sentence = [
                x for x in buffer_item[2].tolist() if x != self.termination_token_id
            ]
            if (
                editdistance.eval(tokenized_sentence, tokenized_existing_sentence)
                < (len(tokenized_sentence) + len(tokenized_existing_sentence))
                * self.sim_tolerance
            ):
                if buffer_item[0] >= item["logreward"]:
                    return
                else:
                    self._buffer[str_prompt]["exists"].remove(buffer_item[1])
                    self._buffer[str_prompt]["sentences"].remove(buffer_item)
                    heapq.heapify(self._buffer[str_prompt]["sentences"])
                    self._buffer[str_prompt]["exists"].add(item["str_sentence"])
                    heapq.heappush(
                        self._buffer[str_prompt]["sentences"],
                        (
                            item["logreward"],
                            item["str_sentence"],
                            item["tensor_sentence"],
                            item["full_logrewards"],
                        ),
                    )
                    return

        self._buffer[str_prompt]["exists"].add(item["str_sentence"])
        if len(self._buffer[str_prompt]["sentences"]) >= self.buffer_size:
            popped = heapq.heappushpop(
                self._buffer[str_prompt]["sentences"],
                (
                    item["logreward"],
                    item["str_sentence"],
                    item["tensor_sentence"],
                    item["full_logrewards"],
                ),
            )
            self._buffer[str_prompt]["exists"].remove(popped[1])
        else:
            heapq.heappush(
                self._buffer[str_prompt]["sentences"],
                (
                    item["logreward"],
                    item["str_sentence"],
                    item["tensor_sentence"],
                    item["full_logrewards"],
                ),
            )

    def add_batch(self, prompt, sentences, logrewards):
        """Add a batch of generated sequences to the buffer.

        Args:
            prompt: prompt embedding tensor [T, embed_dim]
            sentences: generated token ids [B, T]
            logrewards: per-step log rewards [B, T]
        """
        def batch_decode(sentences):
            token_sentences = []
            for sentence in sentences:
                name = " ".join([str(x) for x in sentence.tolist()])
                name = name.replace(str(self.termination_token_id), "").strip()
                token_sentences.append(name)
            return token_sentences

        str_prompt = " ".join([str(x) for x in prompt[:, 0].tolist()])
        if str_prompt not in self._buffer:
            self._buffer[str_prompt] = {
                "tensor_prompt": prompt,
                "sentences": [],
                "exists": set(),
            }

        # Fill all positions after the first termination with termination token
        sentences[
            (sentences == self.termination_token_id).cumsum(dim=-1) >= 1
        ] = self.termination_token_id

        token_sentences = batch_decode(sentences)
        for i in range(sentences.size(0)):
            str_sentence = token_sentences[i].strip()
            self.add(
                {
                    "logreward": logrewards[
                        i, (sentences[i] != self.termination_token_id).sum()
                    ].item(),
                    "str_prompt": str_prompt,
                    "str_sentence": str_sentence,
                    "tensor_sentence": sentences[i],
                    "full_logrewards": logrewards[i, :],
                }
            )

    def sample(self, batch_size, prompt):
        """Uniformly sample a batch of items from the buffer for a given prompt.

        Returns:
            tuple of (padded_sentences, padded_logrewards) or (None, None) if
            the prompt has no buffer entries.
        """
        str_prompt = " ".join([str(x) for x in prompt[:, 0].tolist()])
        if str_prompt not in self._buffer:
            return None, None

        prompt_buffer = self._buffer[str_prompt]["sentences"]
        idx = np.random.choice(
            len(prompt_buffer),
            batch_size,
            replace=True,
        )
        return torch.nn.utils.rnn.pad_sequence(
            [prompt_buffer[i][2] for i in idx],
            batch_first=True,
            padding_value=self.termination_token_id,
        ), torch.nn.utils.rnn.pad_sequence(
            [prompt_buffer[i][3] for i in idx],
            batch_first=True,
            padding_value=0,
        )

    def print(self):
        """Print all buffer contents (for debugging)."""
        for key in self._buffer:
            print(key)
            for item in self._buffer[key]["sentences"]:
                print(item[1])
            print("")

    def save(self, path):
        """Save the buffer to a gzip-compressed pickle file."""
        with gzip.open(path, "wb") as f:
            pickle.dump(self._buffer, f)
