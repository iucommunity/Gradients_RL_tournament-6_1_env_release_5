import os
import gc
import torch
import shutil

from datetime import datetime
from transformers import TrainerCallback
from transformers.trainer_utils import is_main_process

LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))

class SubmissionCallback(TrainerCallback):
    def __init__(self, output_dir: str, submission_dir: str, save_steps: int, end_time: datetime):
        self.output_dir = output_dir
        self.submission_dir = submission_dir
        self.save_steps = save_steps
        self.end_time = end_time

    def on_step_end(self, args, state, control, **kwargs):
        if not is_main_process(LOCAL_RANK):
            return control
        if state.global_step % self.save_steps == 0:
            control.should_save = True

        if datetime.utcnow() >= self.end_time:
            print(f"[INFO] Reached the end time: {self.end_time}, saving the model at step: {state.global_step}")
            control.should_save = True
            control.should_training_stop = True

        return control
        
    def on_save(self, args, state, control, **kwargs):
        if not is_main_process(LOCAL_RANK):
            return control

        # if only save, do not evaluate 
        print(f"[INFO] Save the model at step: {state.global_step}")
        current_step = state.global_step
        # Remove existing directory if it exists
        if os.path.exists(self.submission_dir):
            shutil.rmtree(self.submission_dir)
            
        shutil.copytree(
            os.path.join(self.output_dir, f"checkpoint-{current_step}"),
            self.submission_dir
        )
        # add a loss.txt file to the submission directory
        with open(os.path.join(self.submission_dir, "loss.txt"), "w") as f:
            f.write(f"{current_step},no_eval")

        gc.collect()
        torch.cuda.empty_cache()