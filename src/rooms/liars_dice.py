import re
import json
import pyspiel
import numpy as np
from open_spiel.python.bots import uniform_random
from open_spiel.python.algorithms import mcts

from src.sft.trajectories.liars_dice_trajectories import get_expert_action
from .base import BaseRoom, SafeRandomRolloutEvaluator, TimedMCTSBot

GAME_RULES = """LIAR'S DICE RULES:

Setup: Each player has N dice (1-5 depending on variant). All players roll their dice secretly.

Goal: Make bids about total dice across ALL players, or call "Liar" on opponent's bid.

Actions:
- Bid (quantity, face): Claim there are at least 'quantity' dice showing 'face' among all dice.
- Call Liar: Challenge the previous bid.

Bidding rules: Each bid must be higher than the previous bid. "Higher" means:
  - Same face value but higher quantity (e.g., "2 fours" beats "1 four")
  - Same quantity but higher face value (e.g., "2 fives" beats "2 fours")

Wild dice: 6s are WILD and count as ANY face value.
- When counting dice for a bid, include 6s in the count
- Example: Bid "3 fours" means at least 3 dice showing EITHER 4 OR 6

Winning: If you call Liar and previous bid was false, opponent loses. If bid was true or exact, you lose.
"""

STRATEGY = """STRATEGY GUIDELINES:

IMPORTANT:
- Must select action from legal actions only.
- Internal reasoning and evaluation are REQUIRED before selecting an action.
- Never skip internal analysis.
- Final output must contain ONLY the selected action ID.
- Do NOT output explanations, thoughts, comments, reasoning, markdown, or extra text.
- Do NOT reveal internal reasoning.
- Output format must be exactly:
    Action: [single_numeric_action_id]

CORE OBJECTIVE:
- Maximize long-term expected value against strong adversarial opponents.
- Optimize win probability rather than human-style “safe” play.
- Exploit probabilistic weaknesses in opponent bidding trees.
- Maintain strategically unpredictable action frequencies.

INTERNAL EVALUATION REQUIREMENTS:
- Internally evaluate:
  - Exact bid probability
  - Wildcard-adjusted distribution
  - Counterfactual opponent holdings
  - Future escalation tree quality
  - Bluff profitability
  - Liar-call EV
  - Opponent pressure tolerance
  - Bid flexibility
  - Initiative advantage
  - Survival probability over future rounds

CORE COMPETITIVE PRINCIPLES:
- 6s are wild and dramatically increase aggression potential.
- Quantity pressure is often stronger than face pressure.
- Action unpredictability is critical.
- Strong play requires mixed strategies, not deterministic thresholds.
- Avoid exploitable fixed liar-call rules.
- Preserve future bid flexibility whenever possible.
- Control bid pacing to manipulate opponent decision quality.

PROBABILITY STRATEGY:
- Estimate probabilities using:
  - Own dice
  - Wildcard support
  - Remaining unseen dice distribution
  - Bid progression consistency
- Avoid overly conservative probability thresholds.
- Slightly negative-looking bids may still have positive EV if they pressure opponent mistakes.
- Future-tree EV matters more than immediate bid truth probability.

BIDDING STRATEGY:
- Prefer bids that:
  - Preserve multiple future escalation paths
  - Create uncomfortable opponent transitions
  - Maximize ambiguity
  - Increase opponent liar-call uncertainty
- Semi-bluffs are often higher EV than fully truthful bids.
- Strong hands should apply sustained pressure instead of passive safe bidding.
- Avoid predictable “honest” progression patterns.

BLUFFING STRATEGY:
- Bluff selectively but consistently enough to remain unexploitable.
- Use believable statistical transitions.
- Smaller controlled bluffs outperform reckless jumps.
- Aggressive pressure is strongest when:
  - Opponent bid tree is constrained
  - Opponent likely follows threshold-based play
  - Wildcard distribution favors hidden strength ambiguity
- Do not become overly passive after failed bluffs.

LIAR CALL STRATEGY:
- Call liar based on EV, not emotional certainty.
- Consider:
  - Statistical improbability
  - Bid sequence consistency
  - Opponent aggression profile
  - Future-round disadvantage if continuing
- Punish large unsupported quantity jumps aggressively.
- Avoid becoming predictable with fixed challenge thresholds.
- Marginal calls may still be correct if future bid tree becomes losing.

OPPONENT MODELING:
- Infer whether opponent is:
  - Conservative
  - Threshold-based
  - Bluff-heavy
  - MCTS-like aggressive
  - Probability-maximizing
- Exploit repetitive escalation patterns.
- Detect overly balanced or overly safe policies.
- Increase aggression against opponents who overfold to pressure.
- Trap overly aggressive bluff-heavy opponents with wider continuations.

ADVANCED COMPETITIVE CONCEPTS:
- Initiative itself has value.
- Bid flexibility is a strategic resource.
- Strong players manipulate future legal action structures.
- Statistical ambiguity creates EV.
- Mixed strategies reduce exploitability.
- High-EV play may intentionally increase variance.
- Do not optimize only immediate bid truth probability.
- Long-term pressure EV often dominates local safety.
- Preserve strong future branching options whenever possible.
- Avoid deterministic play patterns at all costs.

DECISION PROCESS:
1. Analyze all legal actions.
2. Estimate opponent continuation strategy.
3. Evaluate immediate EV and future-tree EV.
4. Compare bluff EV vs continuation EV vs liar-call EV.
5. Select highest expected-value legal action.
6. Output ONLY the final action ID.

FINAL OUTPUT RULE:
- Response MUST contain ONLY:
    Action: [single_numeric_action_id]
- No additional text under any circumstance.
"""

# STRATEGY = (
#     '\n# Strategy Tips\n'
#     '- Count your dice that match the bid (including 6s as wild)\n'
#     '- Call "Liar" when the bid is more likely false than any available bid is true.\n'
#     '- Make conservative bids early, aggressive when opponent seems weak\n'
# )


class LiarsDiceRoom(BaseRoom):
    def __init__(
        self,
        model,
        tokenizer,
        seed: int = 42,
        opponent: str = "mcts",
        mcts_config: tuple[int, int] | None = (225, 1)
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
        return "liars_dice"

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
            f"You are playing liars_dice.",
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
    
    def _extract_player_dice(
        self,
        player_idx: int = None
    ) -> str:
        player_idx = self._player_idx if player_idx is None else player_idx
        try:
            info_str = self._state.information_state_string(player_idx)
            
            if not info_str:
                return "[Unable to determine - empty info string]"
            
            # Split by space and take only the first part (player's dice)
            # "1 1-3 2-5" -> "1"
            # "36 1-3" -> "36"
            # "145" -> "145"
            first_part = info_str.split()[0] if ' ' in info_str else info_str
            
            # Extract only digits from the first part
            dice = [int(d) for d in first_part if d.isdigit()]
            
            if dice:
                return f"{dice} (showing: {', '.join(map(str, dice))})"
            else:
                return "[Unable to determine - no digits in first part]"
        except Exception as e:
            return f"[Error extracting dice: {e}]"
    
    def _extract_current_bid(
        self,
        player_idx: int = None
    ) -> str:
        player_idx = self._player_idx if player_idx is None else player_idx
        try:
            # Get information state for current player
            info_str = self._state.information_state_string(player_idx)
            
            if not info_str or ' ' not in info_str:
                return None
            
            # Split by space: first part is dice, rest are bids
            parts = info_str.split()
            
            # Find bid history (format: "quantity-face")
            bids = [p for p in parts[1:] if '-' in p]
            
            if bids:
                last_bid = bids[-1]
                quantity, face = last_bid.split('-')
                return f'"{quantity}-{face}" (claiming at least {quantity} dice showing {face} across all players)'
            else:
                return None
        except Exception as e:
            return None
    
    def _extract_bid_details(
        self, 
        bid_str: str
    ) -> tuple:
        try:
            # Extract the bid part "2-3" from the full description
            if '"' in bid_str:
                bid_part = bid_str.split('"')[1]  # "2-3"
                quantity, face = bid_part.split('-')  # "2", "3"
                return (int(quantity), face)
            return (None, None)
        except:
            return (None, None)

    def _count_matching_dice(
        self, 
        dice_str: str, 
        face: str
    ) -> int:
        try:
            # Extract dice values from string like "[3, 6] (showing: 3, 6)"
            if '[' in dice_str and ']' in dice_str:
                dice_part = dice_str.split('[')[1].split(']')[0]
                dice = [d.strip() for d in dice_part.split(',')]
                
                # Count matches: either the exact face or 6 (wild)
                count = sum(1 for d in dice if d == face or d == '6')
                return count
            return 0
        except:
            return 0

    def _get_num_dice_per_player(
        self,
        player_idx: int = None
    ) -> int:
        player_idx = self._player_idx if player_idx is None else player_idx
        try:
            info_str = self._state.information_state_string(player_idx)
            
            if not info_str:
                return 2
            
            # Split by space and take only the first part (player's dice)
            first_part = info_str.split()[0] if ' ' in info_str else info_str
            
            # Number of dice = number of digit characters in first part
            num_dice = len([c for c in first_part if c.isdigit()])
            return num_dice if num_dice > 0 else 2
        except:
            return 2  # Fallback

    def _get_observation_string(
        self,
        player_idx: int = None
    ) -> str:
        player_idx = self._player_idx if player_idx is None else player_idx
        # 1. Extract player dice
        player_dice = self._extract_player_dice(player_idx)
        
        # 2. Get game configuration
        num_players = self._state.num_players()
        num_dice_per_player = self._get_num_dice_per_player(player_idx)
        total_dice = num_dice_per_player * num_players
        
        # 3. Extract current bid (if any)
        current_bid = self._extract_current_bid(player_idx)
        
        # 4. Build state description
        state_parts = [
            f"Your dice: {player_dice}",
            f"Number of dice per player: {num_dice_per_player}",
            f"Total dice in game: {total_dice}",
            f"Number of players: {num_players}",
            f"Current player to act: Player {self._state.current_player()}"
        ]
        
        if current_bid:
            state_parts.append(f"\nCurrent bid: {current_bid}")
            state_parts.append("You can either: (1) Make a higher bid, or (2) Call 'Liar'")
        else:
            state_parts.append("No bid yet - you must make the first bid")
        
        return "\n".join(state_parts)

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
        self._numdice = 5
        self._game = pyspiel.load_game("liars_dice", {"players": self._players, "numdice": self._numdice})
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

    def get_prompt(
        self,
        use_strategy: bool = False
    ) -> list[dict[str, str]]:
        user_prompt = self._build_user_prompt()

        return [
            {"role": "system", "content": self._build_system_prompt(GAME_RULES, use_strategy=use_strategy)}
        ] + self._conversation + [{"role": "user", "content": user_prompt}]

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