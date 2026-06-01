import os
import re
import random
from dotenv import load_dotenv
from datasets import load_dataset, Dataset, DatasetDict
from huggingface_hub import snapshot_download

from src.rooms.gin_rummy import GAME_RULES as GIN_RUMMY_GAME_RULES
from src.rooms.liars_dice import GAME_RULES as LIARS_DICE_GAME_RULES
from src.rooms.leduc_poker import GAME_RULES as LEDUC_POKER_GAME_RULES

load_dotenv()

datasets_dir = os.environ.get("MINER_DATASETS_DIR")
dataset_list = os.environ.get("MINER_DATASETS", "").split(",")

dataset_path = None
if datasets_dir and dataset_list[0]:
    for name in dataset_list:
        data_path = os.path.join(datasets_dir, name, "data", "train-00000-of-00001.parquet")
        if os.path.exists(data_path):
            dataset_path = os.path.join(datasets_dir, name)
            break

GOD_DATASET_REPO = "gradients-io-tournaments/env_training_gradients"
GOD_DATASET_PATH_DEV = dataset_path or f"./cache/miner_datasets/{GOD_DATASET_REPO.replace('/', '--')}"
GOD_DATASET_PATH_PROD = dataset_path or f"/cache/miner_datasets/{GOD_DATASET_REPO.replace('/', '--')}"

_CHOICE_SUFFIXES = ("Your choice (action ID only):", "Your choice (ID only):")
_CANONICAL_CHOICE_SUFFIX = "Your choice (ID only):"


def _find_or_raise(haystack: str, needle: str, *, context: str) -> int:
    idx = haystack.find(needle)
    if idx == -1:
        raise ValueError(f"missing marker {needle!r} while parsing {context}")
    return idx


def format_observation(raw: str) -> str:
    player_start = _find_or_raise(raw, "\nYou are Player ", context="player header")
    raw = raw[player_start:]

    state_start_rel = _find_or_raise(raw, "\nCurrent State:", context="current state header")
    player_segment = raw[: state_start_rel + 1]

    state_start = _find_or_raise(raw, "Current State:", context="current state body")
    legal_start = _find_or_raise(raw, "Legal Actions:", context="legal actions header")

    choice_start = -1
    for suffix in _CHOICE_SUFFIXES:
        choice_start = raw.find(suffix)
        if choice_start != -1:
            break
    if choice_start == -1:
        raise ValueError(
            "missing 'Your choice (...ID only):' suffix while parsing "
            "observation; expected one of " + repr(_CHOICE_SUFFIXES)
        )

    player_match = re.search(r"You are Player (\d+)", player_segment)
    if not player_match:
        raise ValueError(
            f"could not parse player id from segment: {player_segment!r}"
        )
    player_idx = player_match.group(1)

    observation_string = raw[
        state_start + len("Current State:") : legal_start
    ].strip("\n").lstrip()
    legal_actions_body = raw[
        legal_start + len("Legal Actions:") : choice_start
    ].strip("\n")

    return (
        f"Current State:\n{observation_string}\n"
        f"\nYou are Player {player_idx}.\n"
        f"Legal Actions:\n{legal_actions_body}\n\n"
        f"{_CANONICAL_CHOICE_SUFFIX}"
    )


def format_assistant(raw: str) -> tuple[str, str]:
    raw = raw.strip()
    m = re.search(r"Action:\s*\n\s*(\d+)\s*$", raw, re.DOTALL)
    if m is not None:
        return raw, m.group(1)
    m = re.search(r"Action:\s*(\d+)\s*$", raw)
    if m is not None:
        action_id = m.group(1)
        prefix = raw[: m.start()].rstrip()
        canonical = f"{prefix}\n\nAction:\n{action_id}" if prefix else f"Action:\n{action_id}"
        return canonical, action_id
    m = re.search(r"^\s*(\d+)\s*$", raw)
    if m is not None:
        action_id = m.group(1)
        return f"Action:\n{action_id}", action_id
    raise ValueError(f"Could not extract action ID from assistant message: {raw!r}")


def build_system_prompt(game: str, game_rules: str) -> str:
    return (
        f"You are playing {game}."
        f"\n# Game Rules\n{game_rules}\n"
        "\n# Output Format"
        "\nYou must respond with ONLY the action ID (a single number)."
        "\nDo NOT include descriptions or explanations."
        "\nExamples:"
        '\n- For action "0 -> roll": respond "0"'
        '\n- For action "89 -> a3": respond "89"'
    )


def compute_max_turns(raw_dataset) -> int:
    max_turns = 0
    for row in raw_dataset:
        n_pairs = len(row["conversations"]) // 2
        if n_pairs > max_turns:
            max_turns = n_pairs
    return max_turns


def _row_passes_quality_filter(row: dict, min_reward: float, allowed_outcomes: set[str]) -> bool:
    reward = row.get("reward")
    if reward is not None and float(reward) < min_reward:
        return False
    outcome = row.get("outcome")
    if outcome is not None and str(outcome).lower() not in allowed_outcomes:
        return False
    return True


def parse_pairs(conversation_data: list[dict]) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    i = 0
    while i < len(conversation_data) - 1:
        turn = conversation_data[i]
        nxt = conversation_data[i + 1]
        if turn.get("from") == "user" and nxt.get("from") == "assistant":
            try:
                obs = format_observation(turn["value"])
                target_text, action_id = format_assistant(nxt["value"])
                triples.append((obs, target_text, action_id))
            except Exception as e:
                print(f"[WARN] Skipping malformed turn pair: {e}")
            i += 2
        else:
            i += 1
    return triples


def build_rows_for_conversation(
    triples: list[tuple[str, str, str]],
    system_prompt: str,
    expand_turns: bool,
) -> list[tuple[list[dict], str]]:
    out: list[tuple[list[dict], str]] = []
    if not triples:
        return out

    n_pairs = len(triples)
    prefix_range = range(1, n_pairs + 1) if expand_turns else [n_pairs]

    for k in prefix_range:
        messages = [{"role": "system", "content": system_prompt}]
        for user_msg, _, assistant_text in triples[:k]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_text})
        target_action_id = triples[k - 1][2]
        out.append((messages, target_action_id))
    return out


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


def load_raw_god_dataset():
    """Download (once) and load the shared GOD environment training dataset."""
    if os.path.exists(GOD_DATASET_PATH_PROD):
        return load_dataset(GOD_DATASET_PATH_PROD)["train"]
    if not os.path.exists(GOD_DATASET_PATH_DEV):
        print(f"[INFO] Downloading dataset from Hugging Face: {GOD_DATASET_REPO}")
        snapshot_download(
            repo_id=GOD_DATASET_REPO,
            local_dir=GOD_DATASET_PATH_DEV,
            repo_type="dataset",
        )
    return load_dataset(GOD_DATASET_PATH_DEV)["train"]


def build_god_dataset(
    *,
    tokenizer,
    test_size: float = 0.1,
    expand_turns: bool = True,
    seed: int = 42,
    min_reward: float = 0.5,
    allowed_outcomes: tuple[str, ...] = ("win",),
) -> DatasetDict:
    """Common entry point all per-game SFT adapters call.

    Returns a tokenized DatasetDict with ``input_ids``, ``attention_mask`` and
    ``assistant_masks`` columns — exactly what ``LossMaskingCollator`` consumes.
    """
    random.seed(seed)

    try:
        raw_dataset = load_raw_god_dataset()
    except Exception as e:
        print(f"[WARN] Failed to load GOD dataset: {e}")
        raw_dataset = Dataset.from_list([])

    print(f"[INFO] Scanning dataset for max turn count...")
    max_turns = compute_max_turns(raw_dataset)
    print(f"[INFO] Max turns: {max_turns}")
    if max_turns == 0:
        raise ValueError(f"[ERROR] No rows in dataset {GOD_DATASET_REPO}.")

    allowed = {o.lower() for o in allowed_outcomes}

    conversations: list[dict] = []
    skipped_quality = 0
    skipped_align = 0
    seen_for_game = 0

    for row in raw_dataset:
        match(row["game"]):
            case "gin_rummy":
                game_rules = GIN_RUMMY_GAME_RULES
            case "liars_dice":
                game_rules = LIARS_DICE_GAME_RULES
            case "leduc_poker":
                game_rules = LEDUC_POKER_GAME_RULES
            case other:
                print(f"[WARN] Skipping row with unrecognized game: {other}")
                continue

        seen_for_game += 1

        if not _row_passes_quality_filter(row, min_reward=min_reward, allowed_outcomes=allowed):
            skipped_quality += 1
            continue

        triples = parse_pairs(row["conversations"])
        if not triples:
            skipped_align += 1
            continue

        for messages, _ in build_rows_for_conversation(
            triples,
            system_prompt=build_system_prompt(row["game"], game_rules),
            expand_turns=expand_turns,
        ):
            conversations.append({"messages": messages})

    if not conversations:
        raise ValueError(
            f"[ERROR] No usable conversations after tokenization. "
            f"Saw {seen_for_game} rows, {skipped_quality} dropped by quality filter, "
            f"{skipped_align} dropped during tokenization."
        )

    temp_dataset = Dataset.from_list(conversations)

    print(
        f"[INFO] Saw {seen_for_game} rows, kept after quality filter "
        f"{seen_for_game - skipped_quality}, dropped at tokenization {skipped_align}; "
        f"final tokenized rows: {len(temp_dataset)}"
    )

    temp_dataset = temp_dataset.shuffle(seed=seed)
    splits = temp_dataset.train_test_split(test_size=test_size, seed=seed)
    splits = _tokenize_and_mask(splits, tokenizer)
    print(f"[INFO] Train rows: {len(splits['train'])}, eval rows: {len(splits['test'])}")

    return splits