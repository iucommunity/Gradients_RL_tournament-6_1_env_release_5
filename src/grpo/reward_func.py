import torch.distributed as dist

from src.rooms.base import BaseRoom


def reward_func(completions, rooms: list[BaseRoom], **kwargs):
    room_idxs: list[int] = kwargs["room_idxs"]
    strategy_list: list[bool] = kwargs["strategy_list"]

    rank = dist.get_rank() if dist.is_initialized() else 0

    actions: dict[int, list[tuple[str, bool, int]]] = {}
    for orig_idx, (completion, rid, strategy) in enumerate(zip(completions, room_idxs, strategy_list)):
        if rid not in actions:
            actions[rid] = []
        actions[rid].append((completion.strip(), strategy, orig_idx))

    all_rewards = [None] * len(completions)
    next_actions = {}

    for rid, entries in actions.items():
        _actions = [e[0] for e in entries]
        rewards = rooms[rid].calc_rewards(_actions)
        max_reward_idx = rewards.index(max(rewards))
        next_actions[rid] = (_actions[max_reward_idx], max(rewards))

        for (action, strategy, orig_idx), reward in zip(entries, rewards):
            all_rewards[orig_idx] = reward
            print(f"[INFO] Rank {rank} Room {rid} Env: {rooms[rid].environment_name} Player {rooms[rid].player_idx} Strategy {strategy} Action: {action} Score: {reward}")

    for rid, (action, reward) in next_actions.items():
        room = rooms[rid]
        if reward <= 0:
            print(f"[INFO] Rank {rank} Room {rid} Env: {room.environment_name} Player {room.player_idx} Action: {action} is not acceptable. Skipping room step.")
        else:
            print(f"[INFO] Rank {rank} Room {rid} Env: {room.environment_name} Player {room.player_idx} Action: {action} is the best. Stepping room.")
            room.step(action)
        
        if room.is_done:
            print(f"[INFO] Rank {rank} Room {rid} Env: {room.environment_name} Player {room.player_idx} is done.")
            print(f"[INFO] Rank {rank} Room {rid} Env: {room.environment_name} Player {room.player_idx} Final score: {room.state.rewards()[room.player_idx]}")
            room.reset()

    return all_rewards