import random

from src.rooms.base import BaseRoom


def get_expert_action(room: BaseRoom) -> str: 
    actions = room.state.legal_actions(room.player_idx)
    if 2 in actions:
        return "2"  # Raise if possible
    if 1 in actions:
        return "1"  # Call if possible
    return str(random.choice(actions)).strip() if actions else "1"