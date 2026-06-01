import torch
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import Dataset, DatasetDict

from src.rooms.base import BaseRoom
from src.rooms.registry import ROOM_REGISTRY
from src.sft.trajectories.expert_conversation import generate_expert_conversations


def _tokenize_and_mask(dataset: DatasetDict, tokenizer, max_length: int = 512) -> DatasetDict:
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    num_threads = max(1, int(os.cpu_count() * 1 / 3))

    def _process(example):
        try:
            msgs = example["messages"]
            ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            input_ids = ids["input_ids"]
            labels = input_ids.copy()

            for i, msg in enumerate(msgs[:-2]):
                if msg["role"] == "assistant":
                    continue
                p = len(tokenizer.apply_chat_template(msgs[:i+1], tokenize=True, add_generation_prompt=False)["input_ids"])
                r = len(tokenizer.apply_chat_template(msgs[:i+2], tokenize=True, add_generation_prompt=False)["input_ids"])
                p = max(0, min(p, len(input_ids)))
                r = max(0, min(r, len(input_ids)))
                for j in range(p, r):
                    labels[j] = -100

            if len(input_ids) > max_length:
                input_ids, labels = input_ids[-max_length:], labels[-max_length:]

            if sum(1 for l in labels if l != -100) == 0:
                print(f"[WARN] skip example with no user tokens: {example}", flush=True)
                return {"input_ids": [eos_id], "attention_mask": [0], "labels": [0], "_skip": True}

            return {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
                "_skip": False,
            }
        except Exception as exc:
            print(f"[WARN] skip example due to {type(exc).__name__}: {exc}", flush=True)
            return {"input_ids": [eos_id], "attention_mask": [0], "labels": [0], "_skip": True}

    mapped = dataset.map(_process, num_proc=num_threads, desc="tokenize+mask")

    if "_skip" in mapped[list(mapped.keys())[0]].column_names:
        before = {s: len(mapped[s]) for s in mapped.keys()}
        mapped = mapped.filter(lambda x: not x["_skip"], num_proc=num_threads)
        mapped = mapped.remove_columns(["_skip"])
        after = {s: len(mapped[s]) for s in mapped.keys()}
        for split in before:
            dropped = before[split] - after[split]
            if dropped > 0:
                print(f"[WARN] {split}: dropped {dropped}/{before[split]} "
                      f"({100*dropped/max(before[split], 1):.2f}%) malformed/empty examples",
                      flush=True)
    return mapped


def _generate_for_room(room: BaseRoom) -> list:
    """Worker function for a single room."""
    try:
        conversations, _ = generate_expert_conversations(room)
        return conversations
    except Exception as e:
        print(f"[WARN] Failed to generate conversation for room {room}: {e}")
        return []


def build_trajectory_dataset(
    envs,
    model,
    tokenizer,
    rows,
    seed=42,
    test_size=0.1
) -> DatasetDict:
    try:
        gpu_count = torch.cuda.device_count()
    except Exception as e:
        print(f"[WARN] Failed to get GPU count: {e}")
        gpu_count = 1

    room_counts = {}
    for env in ROOM_REGISTRY.keys():
        if env in envs:
            room_counts[env] = 3 * gpu_count * rows * ROOM_REGISTRY[env][1]
        else:
            room_counts[env] = 1 * gpu_count * rows * ROOM_REGISTRY[env][1]

    rooms: list[BaseRoom] = []
    for env, count in room_counts.items():
        for _ in range(count):
            rooms.append(ROOM_REGISTRY[env][0](model, tokenizer))

    num_threads = max(1, int(os.cpu_count() * 1 / 3))
    print(f"[INFO] Generating {len(rooms)} conversations with {num_threads} threads...")

    all_conversations = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(_generate_for_room, room): room for room in rooms}
        for i, future in enumerate(as_completed(futures)):
            conversations = future.result()
            if conversations:
                all_conversations.extend(conversations)
            if (i + 1) % 10 == 0:
                print(f"[INFO] Progress: {i + 1}/{len(rooms)} rooms done")

    print(f"[INFO] Total conversations collected: {len(all_conversations)}")

    dataset = Dataset.from_list([{"messages": c} for c in all_conversations])
    dataset = dataset.shuffle(seed=seed)
    splits = dataset.train_test_split(test_size=test_size, seed=seed)
    splits = _tokenize_and_mask(splits, tokenizer)

    print(f"[INFO] Train rows: {len(splits['train'])}, eval rows: {len(splits['test'])}")

    return splits