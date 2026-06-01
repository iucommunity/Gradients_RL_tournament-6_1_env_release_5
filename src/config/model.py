import os
from .model_utility import get_model_num_params

MODEL_CONFIG = {
    "default": {
        "1b": {
            "batch_size": 4,
            "num_generations": 8,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "2b": {
            "batch_size": 4,
            "num_generations": 8,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "3b": {
            "batch_size": 2,
            "num_generations": 8,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "4b": {
            "batch_size": 2,
            "num_generations": 4,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "5b": {
            "batch_size": 1,
            "num_generations": 4,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "6b": {
            "batch_size": 1,
            "num_generations": 2,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "7b": {
            "batch_size": 1,
            "num_generations": 2,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        }
    },
    "test": {
        "1b": {
            "batch_size": 4,
            "num_generations": 8,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "2b": {
            "batch_size": 2,
            "num_generations": 8,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "3b": {
            "batch_size": 2,
            "num_generations": 4,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "4b": {
            "batch_size": 1,
            "num_generations": 4,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "5b": {
            "batch_size": 1,
            "num_generations": 4,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "6b": {
            "batch_size": 1,
            "num_generations": 2,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        },
        "7b": {
            "batch_size": 1,
            "num_generations": 2,
            "epochs": 1,
            "steps": 3000,
            "saving_steps": 10,
            "num_token": 512,
            "top_k": 50,
            "top_p": 0.95,
            "repetition_penalty": 1,
            "temperature": 0.7,
            "learning_rate": 1e-5
        }
    }
}

def get_model_config(model_name: str, model_cache_dir: str, test_mode: bool = False):
    model_sizes = ["1b", "2b", "3b", "4b", "5b", "6b", "7b"]
    
    model_size = None
    for s in model_sizes:
        if s in model_name.split("/")[-1].strip().lower():
            model_size = s
            break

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
    
    key = "test" if test_mode else "default"
    if model_size not in MODEL_CONFIG[key]:
        raise ValueError(f"Model config for {model_size} not found.")

    return MODEL_CONFIG[key][model_size]