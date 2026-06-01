import os
from .model_utility import get_model_num_params

SFT_CONFIG = {
    "1b":   {"batch_size": 64, "num_train_epochs": 1, "learning_rate": 1e-4, "max_length": 512},
    "2b":   {"batch_size": 48, "num_train_epochs": 1, "learning_rate": 1e-4, "max_length": 512},
    "3b":   {"batch_size": 32, "num_train_epochs": 1, "learning_rate": 7.5e-5, "max_length": 512},
    "4b":   {"batch_size": 20, "num_train_epochs": 1, "learning_rate": 3.571e-5, "max_length": 512},
    "5b":   {"batch_size": 16, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
    "6b":   {"batch_size": 14, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
    "7b":   {"batch_size": 12, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
}
SFT_CONFIG_TEST = {
    "1b":   {"batch_size": 32, "num_train_epochs": 1, "learning_rate": 1e-4, "max_length": 512},
    "2b":   {"batch_size": 24, "num_train_epochs": 1, "learning_rate": 1e-4, "max_length": 512},
    "3b":   {"batch_size": 16, "num_train_epochs": 1, "learning_rate": 7.5e-5, "max_length": 512},
    "4b":   {"batch_size": 8, "num_train_epochs": 1, "learning_rate": 3.571e-5, "max_length": 512},
    "5b":   {"batch_size": 6, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
    "6b":   {"batch_size": 6, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
    "7b":   {"batch_size": 6, "num_train_epochs": 1, "learning_rate": 4.302e-5, "max_length": 512},
}

_MODEL_SIZES = ("1b", "2b", "3b", "4b", "5b", "6b", "7b")


def get_sft_config(model_name: str, model_cache_dir: str, test_mode: bool = False) -> dict:
    name = model_name.lower()
    model_size = next((s for s in _MODEL_SIZES if s in name), None)

    if model_size is None:
        model_path = os.path.join(model_cache_dir, model_name)
        num_params = get_model_num_params(model_name, model_path)
        if num_params is not None:
            if num_params < 2_000_000_000:
                model_size = "1b"
            elif num_params < 3_000_000_000:
                model_size = "2b"
            elif num_params < 4_000_000_000:
                model_size = "3b"
            elif num_params < 5_000_000_000:
                model_size = "4b"
            elif num_params < 6_000_000_000:
                model_size = "5b"
            elif num_params < 7_000_000_000:
                model_size = "6b"
            else:
                model_size = "7b"
        else:
            raise ValueError(f"Model name {model_name} does not contain valid size and number of parameters cannot be determined.")
    
    if model_size is None:
        raise ValueError(f"Model name {model_name} missing recognizable size for SFT config.")
    if model_size not in SFT_CONFIG:
        raise ValueError(f"SFT config for {model_size} not found.")
    if test_mode:
        return SFT_CONFIG_TEST[model_size]
    return SFT_CONFIG[model_size]


# Official allowlist of base checkpoints we train against in the tournament.
# Every model here is instruction-tuned, but per-model behaviour determines
# whether it can go straight to GRPO or first needs an SFT pass on the game
# traces to learn the action-ID-only output format.
SUPPORTED_ENV_MODELS = [
    "Qwen/Qwen2-7B-Instruct",
    "unsloth/Llama-3.2-3B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "codellama/CodeLlama-7b-Instruct-hf",
    "NousResearch/Hermes-3-Llama-3.2-3B",
]


def is_supported_model(model_name: str) -> bool:
    return model_name in SUPPORTED_ENV_MODELS