import os
import json
import wandb
import shutil
import pathlib
import argparse

from torch import OutOfMemoryError
from datetime import datetime, timedelta
from dotenv import load_dotenv
from trl import GRPOTrainer, GRPOConfig, SFTTrainer, SFTConfig

load_dotenv()

from src.utils.model_loader import load_model
from src.config.model import get_model_config
from src.config.sft import get_sft_config
from src.grpo.environment import Environment
from src.callbacks.submission import SubmissionCallback
from src.sft.datasets.god import build_god_dataset
from src.sft.datasets.trajectory import build_trajectory_dataset


STAGE_CHOICES = ("sft_then_grpo", "grpo")


# Log baseline stats for next tourn
def _log_baseline_stats():
    baseline_stats_path = os.getenv("BASELINE_STATS_PATH", None)
    if not baseline_stats_path or not os.path.exists(baseline_stats_path):
        print(f"[WARN] Baseline stats file not found at {baseline_stats_path}. Skipping baseline logging.")
        return
    
    try:
        with open(baseline_stats_path, "r") as f:
            baseline_stats = json.load(f)
        print(f"[INFO] Baseline stats loaded from {baseline_stats_path}: {baseline_stats}")
    except Exception as e:
        print(f"[ERROR] Failed to load or log baseline stats from {baseline_stats_path}: {e}")


def _run_sft(
    model_name,
    cache_dir,
    peft_model, 
    tokenizer, 
    game_environments,
    sft_output_dir,
    submission_dir,
    wandb_run_id,
    end_time,
    test_mode,
):
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "right"

    sft_cfg = get_sft_config(model_name, cache_dir, test_mode)
    sft_batch_size = sft_cfg["batch_size"]
    sft_epochs = sft_cfg["num_train_epochs"]
    sft_lr = sft_cfg["learning_rate"]
    sft_max_length = sft_cfg["max_length"]

    sft_dataset = build_god_dataset(
        tokenizer=tokenizer,
    )
    callback = SubmissionCallback(
        sft_output_dir,
        submission_dir,
        save_steps=100,
        end_time=end_time,
    )

    while datetime.utcnow() <= end_time:
        try:
            print(
                f"[INFO] SFT config: epochs={sft_epochs}, batch_size={sft_batch_size}, "
                f"lr={sft_lr}, max_length={sft_max_length}"
            )
            sft_config = SFTConfig(
                output_dir=sft_output_dir,
                max_length=sft_max_length,
                packing=False,
                num_train_epochs=sft_epochs,
                per_device_train_batch_size=sft_batch_size,
                per_device_eval_batch_size=sft_batch_size,
                gradient_checkpointing=False,
                optim="adamw_torch_fused",
                logging_steps=1,
                save_strategy="epoch",
                eval_strategy="epoch",
                learning_rate=sft_lr,
                lr_scheduler_type="constant",
                push_to_hub=False,
                report_to="wandb",
                dataset_kwargs={"skip_prepare_dataset": True},
                run_name=wandb_run_id,
            )

            print("[INFO] Starting SFT training on GOD dataset...")
            god_trainer = SFTTrainer(
                model=peft_model,
                args=sft_config,
                train_dataset=sft_dataset["train"],
                eval_dataset=sft_dataset["test"],
                processing_class=tokenizer,
                callbacks=[callback],
            )
            god_trainer.train()

            print("[INFO] Starting SFT training on trajectory dataset...")
            loop = 0
            while datetime.utcnow() <= end_time:
                try:
                    print(f"[INFO] Training loop {loop}...")
                    dataset_start_time = datetime.utcnow()
                    trajectory_dataset = build_trajectory_dataset(
                        envs=game_environments,
                        model=peft_model,
                        tokenizer=tokenizer,
                        rows=sft_batch_size,
                    )
                    dataset_end_time = datetime.utcnow()
                    print(f"[INFO] Trajectory dataset built in {(dataset_end_time - dataset_start_time).total_seconds()} seconds.")
                    trajectory_trainer = SFTTrainer(
                        model=peft_model,
                        args=sft_config,
                        train_dataset=trajectory_dataset["train"],
                        eval_dataset=trajectory_dataset["test"],
                        processing_class=tokenizer,
                        callbacks=[callback],
                    )
                    trajectory_trainer.train()

                    if datetime.utcnow() >= end_time:
                        print("[INFO] Approaching SFT end time, stopping training loop to ensure timely submission.")
                        break
                        
                    loop += 1
                except Exception as e:
                    print(f"[ERROR] Failed to build trajectory dataset: {e}. Retrying...")
            
            break

        except OutOfMemoryError as e:
            sft_batch_size = max(1, sft_batch_size - 2)
            print(f"[ERROR] SFT training failed: {e}. Reducing batch size to {sft_batch_size} and retrying...")
        except Exception as e:
            raise e
        

def _run_grpo(
    model_config,
    peft_model,
    tokenizer,
    game_environments,
    grpo_output_dir,
    submission_dir,
    wandb_run_id,
    end_time,
):
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "left"

    BATCH_SIZE = model_config.get("batch_size", 2)
    NUM_GENERATIONS = model_config.get("num_generations", 8)
    EPOCHS = model_config.get("epochs", 1)
    STEPS = model_config.get("steps", 100000)
    SAVING_STEPS = model_config.get("saving_steps", 10)
    NUM_TOKEN = model_config.get("num_token", 512)
    TOP_K = model_config.get("top_k", 50)
    TOP_P = model_config.get("top_p", 0.95)
    REPETITION_PENALTY = model_config.get("repetition_penalty", 1)
    TEMPERATURE = model_config.get("temperature", 0.7)
    LEARNING_RATE = model_config.get("learning_rate", 5e-5)

    environment = Environment(
        envs=game_environments,
        model=peft_model,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        steps_per_epoch=STEPS,
        max_new_tokens=NUM_TOKEN
    )
    submission_callback = SubmissionCallback(
        grpo_output_dir,
        submission_dir,
        SAVING_STEPS,
        end_time,
    )

    while datetime.utcnow() <= end_time:
        try:
            grpo_config = GRPOConfig(
                output_dir=grpo_output_dir,
                per_device_train_batch_size=BATCH_SIZE,
                generation_batch_size=BATCH_SIZE * NUM_GENERATIONS,
                num_train_epochs=EPOCHS,
                num_generations=NUM_GENERATIONS,
                save_steps=SAVING_STEPS,
                top_k=TOP_K,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                temperature=TEMPERATURE,
                learning_rate=LEARNING_RATE,
                logging_steps=1,
                push_to_hub=False,
                report_to="wandb",
                run_name=wandb_run_id,
                shuffle_dataset=False,
            )
            trainer = GRPOTrainer(
                model=peft_model,
                args=grpo_config,
                processing_class=tokenizer,
                train_dataset=environment.dataset,
                rollout_func=environment.rollout_func,
                reward_funcs=environment.reward_func,
                callbacks=[submission_callback],
            )

            print("[INFO] Starting GRPO training...")
            trainer.train()
        except OutOfMemoryError as e:
            if BATCH_SIZE == 1:
                NUM_GENERATIONS = NUM_GENERATIONS // 2 if NUM_GENERATIONS > 2 else 2
            else:
                BATCH_SIZE = max(1, BATCH_SIZE - 2)
            print(f"[ERROR] GRPO training failed: {e}. Reducing batch size and num generation to {BATCH_SIZE}, {NUM_GENERATIONS} and retrying...")
        except Exception as e:
            raise e


def _patch_wandb_symlinks(base_dir: str):
    for root, _, files in os.walk(base_dir):
        for name in files:
            full_path = os.path.join(root, name)

            if os.path.islink(full_path):
                target_path = os.readlink(full_path)

                print(f"Symlink: {full_path} → {target_path}")
                try:
                    os.unlink(full_path)
                except Exception as e:
                    print(f"Failed to unlink {full_path}: {e}")
                    continue

                if os.path.exists(target_path):
                    print("Copying real file")
                    try:
                        shutil.copy(target_path, full_path)
                    except Exception as e:
                        print(f"Failed to copy: {e}")
                else:
                    print("Target not found, creating dummy")
                    pathlib.Path(full_path).touch()


def main(args):
    # Log baseline stats for next tourn
    _log_baseline_stats()

    MODEL_REPO = args.model
    MODEL_NAME = MODEL_REPO.replace("/", "--")
    MODEL_CACHE_DIR = "./cache/models" if args.test_mode else "/cache/models"
    BASE_CHECKPOINT_DIR = \
        f"./checkpoints/{args.task_id}" if args.test_mode else \
        f"/app/checkpoints/{args.task_id}"

    SFT_OUTPUT_DIR = f"{BASE_CHECKPOINT_DIR}/sft"
    GRPO_OUTPUT_DIR = f"{BASE_CHECKPOINT_DIR}/temp_trainer"
    SUBMISSION_DIR = f"{BASE_CHECKPOINT_DIR}/{args.expected_repo_name}"
    WANDB_LOG_DIR = "./wandb" if args.test_mode else "/app/checkpoints/wandb_logs"
    WANDB_RUN_ID = (
        f"{args.task_id}_{args.expected_repo_name}"
        if args.expected_repo_name else args.task_id
    )
    SFT_END_TIME = datetime.utcnow() + timedelta(hours=args.hours_to_complete - 1, minutes=40)
    GRPO_END_TIME = datetime.utcnow() + timedelta(hours=args.hours_to_complete - 1, minutes=45)

    _, peft_model, _, tokenizer = load_model(MODEL_REPO, MODEL_CACHE_DIR)

    model_config = get_model_config(MODEL_NAME, MODEL_CACHE_DIR, args.test_mode)

    wandb.init(
        id=WANDB_RUN_ID,
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=WANDB_RUN_ID,
        mode=args.wandb_mode,
        config={
            "model_name": MODEL_REPO,
            "stage": args.stage,
            **model_config,
        },
        dir=WANDB_LOG_DIR,
    )

    game_config = json.loads(args.dataset_type)
    game_environments = game_config.get("environment_names", None) or game_config.get("environment_name", None) or ["gin_rummy", "liars_dice", "leduc_poker"]

    os.makedirs(BASE_CHECKPOINT_DIR, exist_ok=True)

    if args.stage == "sft_then_grpo":
        _run_sft(
            model_name=MODEL_NAME,
            cache_dir=MODEL_CACHE_DIR,
            peft_model=peft_model,
            tokenizer=tokenizer,
            game_environments=game_environments,
            sft_output_dir=SFT_OUTPUT_DIR,
            submission_dir=SUBMISSION_DIR,
            wandb_run_id=WANDB_RUN_ID,
            end_time=SFT_END_TIME,
            test_mode=args.test_mode,
        )

    if args.stage in ("grpo", "sft_then_grpo"):
        # For sft_then_grpo we re-use the same PEFT model in memory, so GRPO
        # picks up exactly where SFT finished — no checkpoint round-trip.
        _run_grpo(
            model_config=model_config,
            peft_model=peft_model,
            tokenizer=tokenizer,
            game_environments=game_environments,
            grpo_output_dir=GRPO_OUTPUT_DIR,
            submission_dir=SUBMISSION_DIR,
            wandb_run_id=WANDB_RUN_ID,
            end_time=GRPO_END_TIME,
        )

    _patch_wandb_symlinks(os.path.abspath(WANDB_LOG_DIR))


if __name__ == "__main__":
    print("---STARTING TRAINING SCRIPT---", flush=True)
    parser = argparse.ArgumentParser(
        description="SFT and/or GRPO training script for two-player PvP environments."
    )
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--dataset", required=True, help="Dataset path or HF dataset name")
    parser.add_argument(
        "--dataset-type",
        required=True,
        help="JSON string of dataset type config, e.g. '{\"environment_name\": \"gin_rummy\"}'",
    )
    parser.add_argument(
        "--task-type",
        required=True,
        choices=["InstructTextTask", "DpoTask", "GrpoTask", "ChatTask", "EnvTask"],
        help="Type of task",
    )
    parser.add_argument(
        "--file-format",
        required=False,
        choices=["csv", "json", "hf", "s3"],
        help="File format",
        default="s3",
    )
    parser.add_argument(
        "--hours-to-complete",
        type=float,
        required=True,
        help="Number of hours to complete the task",
    )
    parser.add_argument(
        "--expected-repo-name",
        required=True,
        help="Expected repository name",
    )
    parser.add_argument(
        "--max-data-size",
        type=int,
        help="Max data size to use for training",
        default=-1,
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Max steps to use for training",
        default=-1,
    )
    parser.add_argument(
        "--retries",
        type=int,
        help="Number of retries",
        default=5,
    )
    parser.add_argument(
        "--min-steps",
        type=int,
        help="Min steps to use for training",
        default=100,
    )
    parser.add_argument(
        "--reg-ratio",
        type=float,
        help="Reg ratio to use for training",
        default=1.0,
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        choices=["offline", "online", "disabled"],
        help="Wandb mode: offline (default), online, or disabled",
        default="offline",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        help="Wandb project name (required for online mode)",
        default=None,
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        help="Wandb entity/team name (optional for online mode)",
        default=None,
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="If set, runs in test mode with limited data and steps for quick iteration",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=list(STAGE_CHOICES),
        default="sft_then_grpo",
        help=(
            "Training pipeline to run. Two options: 'sft_then_grpo' (SFT with "
            "loss masking, then GRPO continues from the same in-memory LoRA) "
            "or 'grpo' (GRPO only). Default is 'sft_then_grpo'."
        ),
    )
    args = parser.parse_args()

    if args.wandb_mode == "online" and not args.wandb_project:
        args.wandb_project = "Gradients-On-Demand"
        print(
            f"[INFO] --wandb-mode is set to 'online' but --wandb-project not provided. "
            f"Using default project: '{args.wandb_project}'",
            flush=True,
        )

        wandb_api_key = os.getenv("WANDB_API_KEY", None)
        if not wandb_api_key:
            raise ValueError(
                "[ERROR] --wandb-mode is set to 'online' but WANDB_API_KEY not found in environment variables."
            )

    main(args)
