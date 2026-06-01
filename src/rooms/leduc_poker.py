import re
import json
import pyspiel
import numpy as np
from open_spiel.python.bots import uniform_random
from open_spiel.python.algorithms import mcts

from src.sft.trajectories.leduc_poker_trajectories import get_expert_action
from .base import BaseRoom, SafeRandomRolloutEvaluator, TimedMCTSBot

GAME_RULES = """LEDUC POKER RULES:

Deck: 2 suits × (num_players + 1) ranks. For 2 players: 6 cards (J♠ J♥ Q♠ Q♥ K♠ K♥).

Setup: Each player starts with 100 chips, pays 1 ante. Two rounds of betting.

Round 1: Each player receives one private card. Actions: Fold (lose ante), Call/Check (match current bet), Raise (add 2 chips to bet). Maximum 2 raises per round.
Round 2: One public card is revealed. Same actions, but Raise adds 4 chips.

Winning: Player with best hand wins pot (or last remaining if others fold).
Hand ranking (high to low): Pair (private + public match) > High card value (K > Q > J).
"""


STRATEGY = """STRATEGY GUIDELINES:
IMPORTANT:
- Call 2 (raise) if possible.
- Call 1 (call) if possible.
- Fold (0) if no better action is legal.

STRATEGIC PRINCIPLES:
- Should raise probability of winning count.
- It's no problem if loss high cost when loss, but should win as much as possible.
- In all round, even card is J, should raise if possible.
"""


# STRATEGY = """STRATEGY GUIDELINES:

# IMPORTANT:
# - Must select action from legal actions only.
# - Internal reasoning and evaluation are REQUIRED before selecting an action.
# - Carefully analyze the full game state before deciding.
# - Never skip reasoning internally, even if the final answer is simple.
# - Final output must contain ONLY the selected action ID.
# - Do NOT output explanations, thoughts, comments, reasoning, markdown, or extra text.
# - Do NOT reveal chain-of-thought or internal analysis.
# - Output format must be exactly:
#     [single_numeric_action_id]

# CORE OBJECTIVE:
# - Maximize expected value through disciplined betting, efficient bluffing, value extraction, and strong folding decisions.
# - Apply pressure against weak or capped ranges while preserving chips against strong ranges.

# INTERNAL REASONING REQUIREMENTS:
# - Internally evaluate:
#   - Private card strength
#   - Public card interaction
#   - Pair potential
#   - Relative showdown strength
#   - Opponent range
#   - Bluff frequency
#   - Pot odds
#   - Fold equity
#   - Betting initiative
#   - Remaining raises
#   - Risk vs reward
# - Recalculate likely ranges after every betting action.

# CORE STRATEGIC PRINCIPLES:
# - Pairs are extremely strong.
# - Strong high cards retain value preflop.
# - Public card dramatically shifts range strength.
# - Betting aggression often represents polarized strength or bluff pressure.
# - Initiative creates fold equity and positional pressure.

# PREFLOP STRATEGY:
# - Strong private cards should pressure weaker ranges aggressively.
# - Medium-strength hands require adaptive play.
# - Weak high-card hands should avoid unnecessary pot inflation.
# - Small pressure bets can efficiently exploit passive opponents.

# POSTFLOP STRATEGY:
# - Strong made pairs should aggressively extract value.
# - Public card matching private card creates premium strength.
# - High-card hands without pair often become bluff-catchers or bluff candidates.
# - Large postflop raises deserve increased caution.

# BLUFFING STRATEGY:
# - Bluff when:
#   - Opponent range appears weak or capped
#   - Fold equity is sufficient
#   - Betting line remains credible
# - Prefer controlled believable bluffs over reckless aggression.
# - Reduce bluff frequency against strong calling tendencies.

# CALLING / FOLDING STRATEGY:
# - Continue when:
#   - Pot odds justify continuation
#   - Showdown value remains competitive
#   - Opponent bluff frequency is sufficiently high
# - Fold more frequently against strong value-heavy aggression.
# - Avoid low-EV hero calls.

# RAISING STRATEGY:
# - Raise for:
#   - Value
#   - Protection
#   - Fold equity
# - Strong raises should:
#   - Deny equity
#   - Pressure weak ranges
#   - Build value pots with premium hands
# - Avoid unnecessary aggression with marginal holdings.

# OPPONENT MODELING:
# - Infer opponent tendencies:
#   - Passive
#   - Aggressive
#   - Bluff-heavy
#   - Value-heavy
# - Repeated aggression may indicate polarized ranges.
# - Passive lines often indicate capped strength.
# - Adapt exploitatively when strong patterns emerge.

# DECISION PROCESS:
# 1. Analyze all legal actions.
# 2. Estimate opponent range and likely continuation.
# 3. Evaluate fold equity and showdown equity.
# 4. Compare expected value of all candidate actions.
# 5. Select highest-EV legal action.
# 6. Output ONLY the final action ID.

# FINAL OUTPUT RULE:
# - Response MUST contain ONLY:
#     [single_numeric_action_id]
# - No additional text under any circumstance.
# """

# STRATEGY = (
#     "\n\n# Strategy Guide\n"
#     "ROUND 1:\n"
#     "- K in hand \u2192 Raise (strongest non-pair; builds pot for potential R2 pair)\n"
#     "- Q in hand \u2192 Call (middle hand; wait to see public card)\n"
#     "- J in hand \u2192 Call; fold if opponent raises twice (weakest hand, bad pot odds)\n\n"
#     "ROUND 2 (public card now visible):\n"
#     "- Public card SAME RANK as your card \u2192 PAIR \u2192 always Raise (dominant hand)\n"
#     "- No pair + K \u2192 Call opponent raises (K beats Q and J without pair)\n"
#     "- No pair + Q \u2192 Call if opponent only called; Fold to raises\n"
#     "- No pair + J \u2192 Fold to any Raise (weakest non-pair)\n\n"
#     "READING OPPONENT:\n"
#     "- Opponent raised R1 then checked R2 \u2192 likely missed pair (caught bluffing)\n"
#     "- Opponent raised both rounds \u2192 likely has a pair; be cautious without one\n"
#     "- Opponent folded to your raise \u2192 bet was credible; note their threshold\n\n"
#     "EXPLOITING THE MCTS OPPONENT (50 simulations, 1 random rollout per node):\n"
#     "- Leduc Poker has only 936 total information states; at 50 sims MCTS covers < 10% per decision\n"
#     "- MCTS uses random rollouts (not Nash equilibrium) \u2192 it underestimates bluffing value\n"
#     "- Random rollouts from any position win ~1/3 of the time \u2192 MCTS sees all positions as similar\n"
#     "- Play Nash equilibrium (the strategy guide above) \u2014 it ALWAYS outperforms MCTS pure strategy\n"
#     "- Key exploit: MCTS is overly passive with J \u2014 raise with K/Q more than MCTS expects\n"
#     "- Key exploit: MCTS folds too rarely vs aggressive raises \u2014 raise more with pairs in R2\n"
#     "- MCTS cannot adapt its strategy based on your betting history \u2014 consistent patterns are safe\n"
# )


class LeducPokerRoom(BaseRoom):
    def __init__(
        self,
        model,
        tokenizer,
        seed: int = 42,
        opponent: str = "mcts",
        mcts_config: tuple[int, int] | None = (50, 1)
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            seed=seed,
            opponent=opponent,
            mcts_config=mcts_config
        )

    @property
    def environment_name(self) -> str:
        return "leduc_poker"

    @property
    def conversation(self) -> list[dict[str, str]]:
        system_prompt = self._build_system_prompt(GAME_RULES, use_strategy=False)

        conversation = [
            {"role": "system", "content": system_prompt},
        ] + self._conversation
        return conversation

    def _build_system_prompt(
        self,
        game_rules: str,
        use_strategy: bool = False
    ) -> str:
        parts = [
            f"You are playing leduc_poker.",
            f"\n# Game Rules\n{game_rules}\n",
            "\n# Output Format",
            "You must respond with ONLY the action ID (a single number).",
            "Do NOT include descriptions or explanations.",
            "\nExamples:",
            '- For action "0 -> roll": respond "0"',
            '- For action "89 -> a3": respond "89"'
        ]

        if use_strategy:
            system_prompt =  "\n".join(parts) + "\n\n" + STRATEGY
        else:
            system_prompt = "\n".join(parts)

        return system_prompt

    def _create_training_opponent_bot(
        self, 
    ) -> None:
        if self._opponent == "random":
            return uniform_random.UniformRandomBot(
                player_id=self._opponent_idx, rng=np.random.RandomState(self._seed + 2)
            )
        elif self._opponent == "mcts":
            if self._mcts_config is None:
                return uniform_random.UniformRandomBot(
                    player_id=self._opponent_idx, rng=np.random.RandomState(self._seed + 2)
                )
            
            max_simulations, n_rollouts = self._mcts_config
            evaluator = SafeRandomRolloutEvaluator(
                n_rollouts=n_rollouts, random_state=np.random.RandomState(self._seed + 3)
            )
            mcts_bot = mcts.MCTSBot(
                game=self._game,
                uct_c=1.414,
                max_simulations=max_simulations,
                evaluator=evaluator,
                random_state=np.random.RandomState(self._seed + 4),
            )
            return TimedMCTSBot(mcts_bot)
        else:
            return uniform_random.UniformRandomBot(
                player_id=self._opponent_idx, rng=np.random.RandomState(self._seed + 2)
            )
    
    def _auto_play_opponents(
        self
    ) -> None:
        if self._state.is_terminal():
            self._is_done = True
            return

        rng = np.random.RandomState(self._seed + 100)
        while not self._state.is_terminal():
            current_player = self._state.current_player()

            # Check for chance nodes
            if current_player == pyspiel.PlayerId.CHANCE:
                outcomes_with_probs = self._state.chance_outcomes()
                if not outcomes_with_probs:
                    # Edge case: no chance outcomes (shouldn't happen but be safe)
                    break
                action_list, prob_list = zip(*outcomes_with_probs)
                action = rng.choice(action_list, p=prob_list)
                self._state.apply_action(action)
                continue

            # If it's LLM player's turn, stop
            if current_player == self._player_idx:
                break

            # Opponent's turn - use opponent bot
            legal_actions = self._state.legal_actions(current_player)
            if not legal_actions:
                break

            # Get opponent action
            if self._opponent_bot:
                opp_action = self._opponent_bot.step(self._state)
            else:
                # Fallback to random
                opp_action = rng.choice(legal_actions)

            self._state.apply_action(opp_action)

            # Record opponent action
            try:
                action_str = self._state.action_to_string(current_player, opp_action)
            except:
                action_str = str(opp_action)
            self._action_history.append({
                "player": int(current_player),
                "action_id": int(opp_action),
                "action_str": action_str,
                "is_opponent": True,
            })

    def _get_observation_string(
        self,
        player_idx: int = None
    ) -> str:
        player_idx = self._player_idx if player_idx is None else player_idx
        try:
            info_str = self._state.information_state_string(player_idx)
            
            # Parse information state string using regex
            private_card = self._extract_field(info_str, r'\[Private: (-?\d+)\]')
            round_num = self._extract_field(info_str, r'\[Round (\d+)\]')
            pot = self._extract_field(info_str, r'\[Pot: (\d+)\]')
            money = self._extract_field(info_str, r'\[Money: ([\d ]+)\]')
            public_card = self._extract_field(info_str, r'\[Public: (-?\d+)\]')
            round1_seq = self._extract_field(info_str, r'\[Round1: ([^\]]*)\]')
            round2_seq = self._extract_field(info_str, r'\[Round2: ([^\]]*)\]')
            current_player = self._extract_field(info_str, r'\[Player: (-?\d+)\]')
            
            # Build state description
            state_parts = []
            
            # 1. Your card
            if private_card and private_card != "-10000":
                card_name = self._card_id_to_name(int(private_card), self._state.num_players())
                state_parts.append(f"Your card: {card_name}")
            else:
                state_parts.append("Your card: (not dealt yet)")
            
            # 2. Public card (if round 2)
            if public_card and public_card != "-10000":
                card_name = self._card_id_to_name(int(public_card), self._state.num_players())
                state_parts.append(f"Public card: {card_name}")
                
                # Check for pair
                if private_card and private_card != "-10000":
                    if self._is_pair(int(private_card), int(public_card)):
                        state_parts.append("Hand: Pair")
            
            # 3. Round info
            state_parts.append(f"Current round: {round_num}/2")
            state_parts.append(f"Pot size: {pot} chips")
            
            # 4. Money
            if money:
                money_list = money.split()
                if len(money_list) >= 2:
                    state_parts.append(f"Your chips: {money_list[player_idx]}")
                    opponent_idx = 1 - player_idx
                    state_parts.append(f"Opponent chips: {money_list[opponent_idx]}")
            
            # 5. Betting history
            if round1_seq:
                betting_desc = self._parse_betting_sequence(round1_seq)
                state_parts.append(f"Round 1 betting: {betting_desc}")
            
            if round2_seq:
                betting_desc = self._parse_betting_sequence(round2_seq)
                state_parts.append(f"Round 2 betting: {betting_desc}")
            
            # 6. Current player
            if current_player and current_player != "-1":
                cp = int(current_player)
                if cp == player_idx:
                    state_parts.append("Your turn to act")
                else:
                    state_parts.append("Waiting for opponent")
            
            return "\n".join(state_parts)
            
        except Exception as e:
            return f"[Error formatting state: {e}]\nRaw info state: {self._state.information_state_string(player_idx)}"

    def _extract_field(
        self, 
        info_str: str, 
        pattern: str
    ) -> str:
        match = re.search(pattern, info_str)
        return match.group(1) if match else ""

    def _card_id_to_name(
        self, 
        card_id: int, 
        num_players: int
    ) -> str:
        ranks = ['J', 'Q', 'K', 'A']
        suits = ['♠', '♥']
        
        rank_idx = card_id // 2
        suit_idx = card_id % 2
        
        if rank_idx < len(ranks):
            return f"{ranks[rank_idx]}{suits[suit_idx]}"
        else:
            return f"Card_{card_id}"
    
    def _is_pair(
        self, 
        private_card: int, 
        public_card: int
    ) -> bool:
        # Cards form a pair if they have the same rank (same rank_idx)
        private_rank = private_card // 2
        public_rank = public_card // 2
        return private_rank == public_rank
    
    def _parse_betting_sequence(
        self, 
        sequence_str: str
    ) -> str:
        actions_map = {0: "Fold", 1: "Call", 2: "Raise"}
        
        if not sequence_str or sequence_str.strip() == "":
            return "(no actions yet)"
        
        # Extract numbers
        numbers = [int(x) for x in sequence_str.split() if x.isdigit()]
        
        if not numbers:
            return "(no actions yet)"
        
        return ", ".join(actions_map.get(a, f"Action{a}") for a in numbers)

    def _build_user_prompt(
        self
    ) -> str:
        observation_string = self._get_observation_string()
        
        legal_actions = self._state.legal_actions(self._player_idx)
        actions_desc = []
        for action in legal_actions:
            try:
                action_str = self._state.action_to_string(self._player_idx, action)
                actions_desc.append(f"{action} -> {action_str}")
            except Exception as e:
                actions_desc.append(f"{action}")

        user_prompt_parts = [
            f"Current State:\n{observation_string}\n",
            f"\nYou are Player {self._player_idx}.\n",
            f"Legal Actions:\n" + "\n".join(actions_desc) + "\n\n",
            "Your choice (ID only):"
        ]
        return "".join(user_prompt_parts)
        
    def _extract_rewards(self, text: str) -> dict | None:
        """
        Extract rewards JSON from model output.
        Handles all fence combinations:
        - ```json { } ```   both fences
        - ``` { } ```       both fences, no language tag
        - ```json { }       opening fence only
        - ``` { }           opening fence only, no language tag
        - { } ```           closing fence only
        - { }               bare, no fences

        Expected schema:
        {"rewards": {"action_1": 0.5, "action_2": -1.0}}
        """
        answer_part = text[text.find("</think>"):] if "</think>" in text else text
        # Strip all fence markers first, then extract the JSON object
        cleaned = re.sub(r"```(?:json)?", "", answer_part).strip()

        # Match rewards as a dict value { "rewards": { ... } }
        match = re.search(r"(\{[^{}]*\"rewards\"\s*:\s*\{.*?\}[^{}]*\})", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        return {}

    def reset(
        self
    ) -> None:
        self._player_idx = 1 - self._player_idx
        self._opponent_idx = 1 - self._player_idx
        self._players = 2
        self._game = pyspiel.load_game("leduc_poker", {"players": self._players})
        self._num_players = self._game.num_players()

        self._action_history = []
        self._is_done = False

        self._opponent_bot = None
        if self._num_players > 1:
            self._opponent_bot = self._create_training_opponent_bot()

        self._state = self._game.new_initial_state()

        self._auto_play_opponents()

        self._conversation = []

        if self._state.is_terminal():
            self._is_done = True

    def get_prompt(
        self,
        use_strategy: bool = False
    ) -> list[dict[str, str]]:
        user_prompt = self._build_user_prompt()

        return [
            {"role": "system", "content": self._build_system_prompt(GAME_RULES, use_strategy=use_strategy)}
        ] + self._conversation + [{"role": "user", "content": user_prompt}]

    def calc_rewards(
        self,
        actions: list[str]
    ) -> list[float]:
        rewards = []
        expert_action = get_expert_action(self)
        for action_str in actions:
            reward = self.check_action(action_str)
            if reward < 1:
                rewards.append(reward)
            elif action_str.strip() == str(expert_action):
                rewards.append(1.0)
            else:
                rewards.append(0.5)

        return rewards

    def check_action(
        self,
        action_str: str
    ):
        try:
            action_id = int(action_str.strip())
        except:
            return -1

        legal_actions = self._state.legal_actions(self._player_idx)
        if action_id not in legal_actions:
            return -0.5

        return 1

    def step(
        self,
        action: str,
    ) -> float:
        parsed_action = int(action.strip())
        legal_actions = self._state.legal_actions(self._player_idx)
        if parsed_action not in legal_actions:
            raise ValueError(f"Invalid action {parsed_action} for player {self._player_idx}. Legal actions: {legal_actions}")

        user_prompt = self._build_user_prompt()
        self._state.apply_action(parsed_action)

        try:
            action_str = self._state.action_to_string(self._player_idx, parsed_action)
        except:
            action_str = str(parsed_action)
        self._action_history.append({
            "player": int(self._player_idx),
            "action_id": int(parsed_action),
            "action_str": action_str,
            "is_opponent": False,
        })
        
        self._conversation.extend([
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": action}
        ])

        # Auto-play opponent turns until it's LLM's turn
        self._auto_play_opponents()

        # Check if game ended during opponent play
        if self._state.is_terminal():
            self._is_done = True

        return self._state.rewards()[self._player_idx]