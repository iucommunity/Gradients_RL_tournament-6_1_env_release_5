import random
import torch
from functools import partial

from src.rooms.registry import ROOM_REGISTRY
from src.rooms.base import BaseRoom
from .dataset import build_dataset
from .rollout_func import rollout_func
from .reward_func import reward_func


class Environment:
    def __init__(
        self,
        envs,
        model,
        tokenizer,
        batch_size: int,
        steps_per_epoch: int,
        max_new_tokens: int = 512
    ):
        self._model = model
        self._tokenizer = tokenizer
        self._batch_size = batch_size
        self._steps_per_epoch = steps_per_epoch
        self._max_new_tokens = max_new_tokens

        self._initialize(envs)

    @property
    def batch_size(self):
        return self._batch_size
    
    @property
    def steps_per_epoch(self):
        return self._steps_per_epoch

    @property
    def max_new_tokens(self):
        return self._max_new_tokens

    @property
    def dataset(self):
        return self._dataset

    @property
    def rollout_func(self):
        return self._rollout_func

    @property
    def reward_func(self):
        return self._reward_func

    def _initialize(
        self,
        envs: list[str]
    ):
        try:
            gpu_count = torch.cuda.device_count()
        except Exception as e:
            print(f"[WARN] Failed to get GPU count: {e}")
            gpu_count = 1

        if not any(env in envs for env in ROOM_REGISTRY):
            raise ValueError(f"At least one of {list(ROOM_REGISTRY.keys())} must be included in envs.")
        rooms = {}
        for env in ROOM_REGISTRY.keys():
            if env in envs:
                rooms[env] = 3 * gpu_count
            else:
                rooms[env] = 1 * gpu_count

        self._rooms: list[BaseRoom] = []
        for env_name, room_count in rooms.items():
            for _ in range(room_count):
                # if env_name == "intercode":
                #     print(f"[WARN] Skipping intercode env for GRPO.")
                #     continue
                self._rooms.append(ROOM_REGISTRY[env_name][0](self._model, self._tokenizer))

        self._dataset = build_dataset(self._batch_size, self._steps_per_epoch, len(self._rooms))

        self._rollout_func = self._named_patial(rollout_func, rooms=self._rooms, max_new_tokens=self._max_new_tokens)

        self._reward_func = self._named_patial(reward_func, rooms=self._rooms)

    @staticmethod
    def _named_patial(
        func,
        *args,
        **kwargs
    ):
        p = partial(func, *args, **kwargs)
        p.__name__ = func.__name__
        return p