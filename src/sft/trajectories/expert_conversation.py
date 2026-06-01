from src.rooms.base import BaseRoom
from .gin_rummy_trajectories import get_expert_action as gin_rummy_expert_action
from .liars_dice_trajectories import get_expert_action as liars_dice_expert_action
from .leduc_poker_trajectories import get_expert_action as leduc_poker_expert_action
from .intercode_trajectory import get_expert_action as intercode_expert_action


def generate_expert_conversations(
    room: BaseRoom,
) -> tuple[list[list[dict[str, str]]], float]:
    try:
        reward = 0.0
        while reward <= 0:
            expanded_conversations = []
            room.reset()
            while not room.is_done:
                match room.environment_name:
                    case "gin_rummy":
                        get_expert_action = gin_rummy_expert_action
                    case "liars_dice":
                        get_expert_action = liars_dice_expert_action
                    case "leduc_poker":
                        get_expert_action = leduc_poker_expert_action
                    case "intercode":
                        get_expert_action = intercode_expert_action
                    case _:
                        print(f"[WARN] Unsupported environment: {room.environment_name}")
                        break

                action = get_expert_action(room)
                room.step(action)

                reward = room.state.rewards()[room.player_idx]

                expanded_conversations.append(room.conversation)

            if room.environment_name == "leduc_poker":
                print(f"[INFO] Finished playing Leduc Poker for Player {room.player_idx} with reward {reward}.")
                break

            if reward <= 0:
                print(
                    f"[INFO] Finished playing for Env: {room.environment_name} Player {room.player_idx} "
                    f"with reward {reward}. Retrying to generate a winning conversation."
                )
            else:
                print(
                    f"[INFO] Finished playing for Env: {room.environment_name} Player {room.player_idx} "
                    f"with reward {reward}. Successfully generated a winning conversation."
                )

        return expanded_conversations, reward

    except Exception as exc:
        print(
            f"[ERROR] Failed to generate expert conversation for "
            f"Env: {room.environment_name} "
            f"Player {room.player_idx}: {exc}"
        )
        return [], 0.0