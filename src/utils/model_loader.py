import os
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


def load_model(model_repo: str, model_cache_dir: str):
    model_path = os.path.join(model_cache_dir, model_repo.replace("/", "--"))

    if not os.path.exists(model_path):
        print(f"[INFO] Downloading model from Hugging Face: {model_repo}")
        snapshot_download(repo_id=model_repo, local_dir=model_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="cuda",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    if tokenizer.pad_token_id is None:
        if tokenizer.unk_token_id is not None:
            # Prefer unk token (doesn't conflict with eos like eos-as-pad does)
            tokenizer.pad_token    = tokenizer.unk_token
            tokenizer.pad_token_id = tokenizer.unk_token_id
        else:
            # Last resort: add a dedicated pad token
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
            model.resize_token_embeddings(len(tokenizer))

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache    = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=128,
        lora_alpha=512,
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    return model, peft_model, lora_config, tokenizer