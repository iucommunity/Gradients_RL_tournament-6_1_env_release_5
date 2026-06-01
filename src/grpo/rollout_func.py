import re
import random
import torch
import torch.nn.functional as F
from trl import GRPOTrainer

from src.rooms.base import BaseRoom


def parse_dataset(raw: str):
    data_strs = raw.split(",")
    idx = int(data_strs[0].split("=")[1])
    rid = int(data_strs[1].split("=")[1])
    return idx, rid


def rollout_func(
    prompts: list[str],
    trainer: GRPOTrainer,
    rooms: list[BaseRoom],
    max_new_tokens: int = 512,
) -> dict:
    num_generations = trainer.num_generations
    model           = trainer.model
    tokenizer       = trainer.processing_class
    device          = model.device

    room_idxs = []

    conversations = []
    strategy_list = []
    strategy_idx  = random.randint(1, num_generations - 1)

    for idx, prompt in enumerate(prompts):
        _, room_idx = parse_dataset(prompt)
        room_idxs.append(room_idx)
        conversations.append(rooms[room_idx].get_prompt(use_strategy=(idx % num_generations == strategy_idx)))
        strategy_list.append(idx % num_generations == strategy_idx)

    formatted = [
        tokenizer.apply_chat_template(
            conv,
            add_generation_prompt=True,
            truncation=True,
            padding=False,
            return_dict=True,
            return_tensors="pt",
        ) for conv in conversations
    ]

    input_ids_list      = [f["input_ids"]      for f in formatted]
    attention_mask_list = [f["attention_mask"]  for f in formatted]
    prompt_lengths      = torch.tensor([ids.shape[1] for ids in input_ids_list])

    max_len = prompt_lengths.max().item()

    padded_ids, padded_masks = [], []
    for ids, mask in zip(input_ids_list, attention_mask_list):
        pad_len = max_len - ids.shape[1]
        padded_ids.append(F.pad(ids,  (pad_len, 0), value=tokenizer.pad_token_id))
        padded_masks.append(F.pad(mask, (pad_len, 0), value=0))

    prompt_repeat = torch.cat(padded_ids,   dim=0).to(device)
    mask_repeat   = torch.cat(padded_masks, dim=0).to(device)

    del padded_ids, padded_masks, input_ids_list, attention_mask_list, formatted
    torch.cuda.empty_cache()

    model.eval()
    with torch.no_grad():
        generate_out = model.generate(
            input_ids=prompt_repeat,
            attention_mask=mask_repeat,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=trainer.temperature,
            top_k=trainer.top_k,
            top_p=trainer.top_p,
            repetition_penalty=trainer.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    model.train()

    sequences = generate_out

    del prompt_repeat, mask_repeat
    torch.cuda.empty_cache()

    all_prompt_ids     = []
    all_completion_ids = []
    all_logprobs       = []

    for i, p_len in enumerate(prompt_lengths):
        first_real  = (sequences[i] != tokenizer.pad_token_id).nonzero(as_tuple=True)[0][0].item()
        prompt_end  = first_real + p_len.item()

        base_i          = i - (i % num_generations)
        base_first_real = (sequences[base_i] != tokenizer.pad_token_id).nonzero(as_tuple=True)[0][0].item()
        base_prompt_end = base_first_real + prompt_lengths[base_i].item()

        prompt_ids_i     = sequences[base_i, base_first_real:base_prompt_end]
        completion_ids_i = sequences[i, prompt_end:]

        full_ids  = torch.cat([prompt_ids_i, completion_ids_i], dim=0).unsqueeze(0)
        full_mask = (full_ids != tokenizer.pad_token_id).long()

        with torch.no_grad():
            outputs = model(input_ids=full_ids, attention_mask=full_mask)

        logits    = outputs.logits[0, :-1, :]
        labels    = full_ids[0, 1:]
        log_probs = F.log_softmax(logits, dim=-1)

        all_token_lp = log_probs.gather(
            dim=-1,
            index=labels.unsqueeze(-1),
        ).squeeze(-1)

        comp_len         = completion_ids_i.shape[0]
        chosen_log_probs = all_token_lp[-comp_len:].detach().cpu()

        all_prompt_ids.append(prompt_ids_i.cpu())
        all_completion_ids.append(completion_ids_i.cpu())
        all_logprobs.append(chosen_log_probs)

        del outputs, logits, log_probs, all_token_lp, full_ids, full_mask, labels
        torch.cuda.empty_cache()

    del sequences
    torch.cuda.empty_cache()

    return {
        "prompt_ids":     all_prompt_ids,
        "completion_ids": all_completion_ids,
        "logprobs":       all_logprobs,
        "room_idxs":      room_idxs,
        "strategy_list":  strategy_list,
    }