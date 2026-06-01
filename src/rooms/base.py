import re
import json
import time
import random
import pyspiel
import numpy as np
from abc import ABC, abstractmethod
from open_spiel.python.algorithms import mcts


class SafeRandomRolloutEvaluator(mcts.Evaluator):
    def __init__(self, n_rollouts=1, random_state=None):
        self._n_rollouts = n_rollouts
        self._random_state = random_state or np.random.RandomState()
    
    def evaluate(self, state):
        # If terminal state, return actual returns
        if state.is_terminal():
            return state.returns()
        
        # Safety check: if no legal actions in non-terminal state
        legal_actions = state.legal_actions()
        if not legal_actions:
            # This shouldn't happen in well-formed games, but Gin Rummy has edge cases
            # Return current returns as approximation
            return state.returns()
        
        # Perform n random rollouts
        total_returns = np.zeros(state.num_players())
        
        for _ in range(self._n_rollouts):
            working_state = state.clone()
            
            # Rollout until terminal
            while not working_state.is_terminal():
                legal_actions = working_state.legal_actions()
                
                # Safety check during rollout
                if not legal_actions:
                    # Edge case: non-terminal state with no legal actions
                    # Break and use current returns
                    break
                
                # Choose random action
                action = self._random_state.choice(legal_actions)
                working_state.apply_action(action)
            
            # Accumulate returns
            total_returns += working_state.returns()
        
        # Return average returns across rollouts
        return total_returns / self._n_rollouts
    
    def prior(self, state):
        legal_actions = state.legal_actions()
        
        # Safety check
        if not legal_actions:
            return []
        
        # Uniform prior
        prob = 1.0 / len(legal_actions)
        return [(action, prob) for action in legal_actions]


class TimedMCTSBot(pyspiel.Bot):
    """Wrapper for MCTS bot that tracks computation time"""
    
    def __init__(self, mcts_bot):
        pyspiel.Bot.__init__(self)
        self._mcts_bot = mcts_bot
        self.total_mcts_time = 0.0
        self.mcts_call_count = 0
    
    def restart_at(self, state):
        self._mcts_bot.restart_at(state)
        self.total_mcts_time = 0.0
        self.mcts_call_count = 0
    
    def inform_action(self, state, player_id, action):
        self._mcts_bot.inform_action(state, player_id, action)
    
    def step(self, state):
        start_time = time.time()
        action = self._mcts_bot.step(state)
        elapsed = time.time() - start_time
        self.total_mcts_time += elapsed
        self.mcts_call_count += 1
        return action
    
    def get_timing_stats(self):
        return {
            'total_mcts_time': self.total_mcts_time,
            'mcts_call_count': self.mcts_call_count,
            'avg_mcts_time_per_step': self.total_mcts_time / self.mcts_call_count if self.mcts_call_count > 0 else 0.0
        }


class BaseRoom(ABC):
    def __init__(
        self,
        model,
        tokenizer,
        seed: int = 42,
        opponent: str = "mcts",
        mcts_config: tuple[int, int] | None = (500, 10)
    ):
        self._seed = seed
        self._opponent = opponent
        self._mcts_config = mcts_config
        self._model = model
        self._tokenizer = tokenizer
        self._player_idx = random.randint(0, 1)
        
        self.reset()

    @property
    def environment_name(self) -> str:
        raise NotImplementedError("Subclasses must define environment_name property.")
    
    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def player_idx(self) -> int:
        return self._player_idx

    @property
    def hand_size(self) -> int:
        return self._hand_size

    @property
    def knock_card(self) -> int:
        return self._knock_card

    @property
    def game(self) -> pyspiel.Game:
        return self._game

    @property
    def num_players(self) -> int:
        return self._num_players

    @property
    def state(self) -> pyspiel.State:
        return self._state

    @property
    def conversation(self) -> list[dict[str, str]]:
        return self._conversation

    @property
    def action_history(self) -> list[dict[str,]]:
        return self._action_history

    @property
    def is_done(self) -> bool:
        return self._is_done

    @abstractmethod
    def reset(
        self
    ) -> None:
        pass

    @abstractmethod
    def get_prompt(
        self,
        use_strategy: bool = False
    ) -> list[dict[str, str]]:
        pass

    @abstractmethod
    def calc_rewards(
        self,
        actions: list[str]
    ) -> list[float]:
        pass

    @abstractmethod
    def check_action(
        self,
        action_str: str
    ):
        pass

    @abstractmethod
    def step(
        self,
        action: str
    ) -> None:
        pass