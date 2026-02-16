# src/train/early_stopping.py
import copy
from dataclasses import dataclass

@dataclass
class EarlyStopResult:
    best_epoch: int
    best_metric: float
    stopped_early: bool


class EarlyStopping:
    """
    Stops training when the monitored metric stops improving.

    - mode="max": bigger is better (e.g., accuracy)
    - patience: how many epochs with no improvement before stop
    - min_delta: required improvement to count as "better"
    """
    def __init__(self, patience=8, min_delta=1e-4, mode="max"):
        assert mode in ("max", "min")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode

        self.best_metric = None
        self.best_epoch = -1
        self.bad_epochs = 0
        self.best_state_dict = None

    def _is_improvement(self, metric: float) -> bool:
        if self.best_metric is None:
            return True
        if self.mode == "max":
            return metric > (self.best_metric + self.min_delta)
        else:
            return metric < (self.best_metric - self.min_delta)

    def step(self, metric: float, model, epoch_idx: int) -> bool:
        """
        Returns True if we should stop.
        """
        if self._is_improvement(metric):
            self.best_metric = float(metric)
            self.best_epoch = int(epoch_idx)
            self.bad_epochs = 0
            # deepcopy state dict so later training doesn't mutate it
            self.best_state_dict = copy.deepcopy(model.state_dict())
            return False

        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore_best_weights(self, model):
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
