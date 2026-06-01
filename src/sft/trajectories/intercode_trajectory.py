from src.rooms.base import BaseRoom

def get_expert_action(room: BaseRoom) -> str:
    conversation = room.conversation
    expert_action = conversation[-1]["content"]

    return expert_action