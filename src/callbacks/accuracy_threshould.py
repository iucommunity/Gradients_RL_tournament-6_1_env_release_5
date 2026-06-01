from transformers import TrainerCallback, TrainerState, TrainerControl

class AccuracyThresholdCallback(TrainerCallback):
    def __init__(self, threshold: float = 0.96, patience: int = 50):
        self.threshold = threshold
        self.patience = patience
        self.consecutive_count = 0
    
    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None:
            return control
        
        # Training metric — available in logs dict
        accuracy = logs.get("mean_token_accuracy")
        
        if accuracy is None:
            return control
        
        if accuracy >= self.threshold:
            self.consecutive_count += 1
            print(f"[AccuracyThreshold] {self.consecutive_count}/{self.patience} "
                  f"— mean_token_accuracy {accuracy:.4f} >= {self.threshold}")
            
            if self.consecutive_count >= self.patience:
                print(f"[AccuracyThreshold] Stopping — threshold met {self.patience} consecutive times.")
                control.should_save = True
                control.should_training_stop = True
        else:
            if self.consecutive_count > 0:
                print(f"[AccuracyThreshold] Resetting count — mean_token_accuracy {accuracy:.4f} < {self.threshold}")
            self.consecutive_count = 0
        
        return control