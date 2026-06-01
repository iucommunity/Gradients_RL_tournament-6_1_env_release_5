import re
import json
import random
import pyspiel
import numpy as np
from open_spiel.python.bots import uniform_random
from open_spiel.python.algorithms import mcts

from src.sft.trajectories.gin_rummy_trajectories import get_expert_action
from .base import BaseRoom, SafeRandomRolloutEvaluator, TimedMCTSBot

GAME_RULES = """GIN RUMMY RULES:

SETUP:
- 52-card deck, each player receives 7-10 cards (variant dependent)
- Goal: Form MELDS to minimize DEADWOOD (unmelded cards)

MELDS (Valid Combinations):
1. SET: 3+ cards of SAME RANK (e.g., 7♠ 7♥ 7♣)
2. RUN: 3+ CONSECUTIVE cards of SAME SUIT (e.g., 5♦ 6♦ 7♦)
Examples:
- Valid runs: A♠-2♠-3♠, 9♥-10♥-J♥-Q♥, 10♣-J♣-Q♣-K♣
- Invalid: K♠-A♠-2♠ (Ace is LOW only, not wraparound)

CARD NOTATION:
- Ranks: A(Ace), 2-9, T(10), J(Jack), Q(Queen), K(King)
- Suits: s(spades♠), h(hearts♥), d(diamonds♦), c(clubs♣)
- Example: 7c = 7 of clubs, Th = 10 of hearts, As = Ace of spades

GAME PHASES:
1. FirstUpcard: Choose to draw first upcard or pass (action IDs: 52=Draw upcard, 54=Pass)
2. Draw: Choose to draw from upcard or stock pile (action IDs: 52=Draw upcard, 53=Draw stock)
3. Discard: Choose which card to discard (action ID = card's index number, shown in Legal Actions)
4. Layoff: After opponent knocks, add cards to their melds or pass (action IDs: card indices or 54=Pass)
5. Knock: Declare end of hand when deadwood ≤ knock_card value

EACH TURN:
1. DRAW phase: Pick from stock pile (53) OR discard pile upcard (52)
2. DISCARD phase: Choose ONE card from hand to discard (use card's action ID from Legal Actions)

KNOCKING:
- When deadwood ≤ knock_card value (8-10), you MAY knock to end hand
- Gin: ALL cards form melds (0 deadwood) = 25-point bonus

SCORING: Winner scores difference in deadwood point values.
Card Values: A=1, 2-10=face value, J=11, Q=12, K=13

IMPORTANT: Always respond with the action ID number ONLY, never card names."""


STRATEGY = """STRATEGY GUIDELINES:

IMPORTANT:
- Must select action from legal actions only.
- Internal reasoning and evaluation are REQUIRED before selecting an action.
- Carefully analyze the full game state before deciding.
- Never skip reasoning internally, even if the final answer is simple.
- Final output must contain ONLY the selected action ID.
- Do NOT output explanations, thoughts, comments, reasoning, markdown, or extra text.
- Do NOT reveal chain-of-thought or internal analysis.
- Output format must be exactly:
    [single_numeric_action_id]

CORE OBJECTIVE:
- Minimize deadwood while maximizing meld efficiency and long-term winning probability.
- Build flexible meld structures while denying opponent improvements.
- Balance knock opportunities, gin potential, discard safety, and hand flexibility.

INTERNAL REASONING REQUIREMENTS:
- Internally evaluate:
  - Current melds
  - Potential melds
  - Deadwood total
  - Flexible card structures
  - Opponent pickup behavior
  - Opponent discard behavior
  - Discard safety
  - Knock potential
  - Gin potential
  - Card efficiency
  - Hidden card probabilities
- Re-evaluate the full hand structure every turn.
- Consider both short-term deadwood reduction and long-term flexibility.

DRAW STRATEGY:
- Prefer stock draws unless the upcard provides strong immediate value.
- Take upcard only when it:
  - Completes a meld
  - Strongly improves meld flexibility
  - Creates multiple strong continuation paths
  - Significantly lowers deadwood
  - Enables likely knock or gin
  - Blocks opponent improvement
- Avoid exposing hand information with weak upcard pickups.

DISCARD STRATEGY:
- Prefer discarding:
  - High isolated deadwood
  - Weak inflexible cards
  - Broken sequence cards
  - Dangerous duplicate deadwood
- Preserve:
  - Connected cards
  - Multi-path structures
  - Flexible low deadwood cards
  - Double-ended runs
- Avoid discarding cards likely useful to opponent.
- Evaluate opponent interest in suits/ranks before discarding.

OPPONENT MODELING:
- Infer opponent hand strength and structure from:
  - Upcard pickups
  - Refused upcards
  - Discard timing
  - Suit concentration
  - Rank clustering
- Assume repeated pickups indicate meld interest.
- Assume repeated refusals indicate safer discard regions.
- Adjust aggression if opponent likely approaches knock range.

MELD EVALUATION:
- Favor flexible structures over rigid partial melds.
- Double-ended runs are stronger than inside gaps.
- Multi-way connectors are highly valuable.
- Avoid overcommitting to speculative structures.
- Card efficiency matters more than raw meld count.

KNOCK / GIN STRATEGY:
- Strongly consider knock when:
  - Deadwood <= 10
  - Hand structure is stable
  - Opponent appears dangerous
- Prefer stable guaranteed value over risky gin chasing.
- Pursue gin mainly when:
  - Hand is already highly coordinated
  - Risk remains controlled
  - Opponent appears slow
- Late game prioritizes safety and certainty.

DECISION PROCESS:
1. Analyze all legal actions.
2. Estimate expected value for each candidate action.
3. Consider opponent response probabilities.
4. Compare immediate and long-term value.
5. Select highest-EV legal action.
6. Output ONLY the final action ID.

FINAL OUTPUT RULE:
- Response MUST contain ONLY:
    [single_numeric_action_id]
- No additional text under any circumstance.
"""

# STRATEGY = (
#     "\n\n**Think short and act quickly!**\n\n# Strategy Tips\n"
#     "- Early game: Draw from deck to see more cards\n"
#     "- Build runs and sets to reduce deadwood\n"
#     "- Track opponent's discards to guess their hand\n"
#     "- Knock when you have ≤10 deadwood points and think you're ahead\n"
#     "- Go for Gin (0 deadwood) when close for bonus points\n"
#     "- In Layoff phase: use 'Dead cards' hint to find extension opportunities\n"
#     "- IMPORTANT: YOU MUST PICK THE ACTION ID FROM THE LEGAL ACTIONS."
# )


class GinRummyRoom(BaseRoom):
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
        return "gin_rummy"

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
            f"You are playing gin_rummy.",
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

    def _build_user_prompt(
        self,
    ) -> str:
        observation_string = self._state.observation_string(self._player_idx)
        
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
        self._hand_size = random.randint(7, 9)
        self._knock_card = random.randint(8, 10)
        self._game = pyspiel.load_game("gin_rummy", {"hand_size": self._hand_size, "knock_card": self._knock_card})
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
        action: str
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