import torch
import numpy as np
from typing import Dict, List, Optional, Any
import os
from datetime import datetime


class Callback:
    def on_train_begin(self, logs: Optional[Dict] = None):
        pass
    def on_train_end(self, logs: Optional[Dict] = None):
        pass
    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None):
        pass
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        pass
    def on_batch_begin(self, batch: int, logs: Optional[Dict] = None):
        pass
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        pass

class EarlyStopping(Callback):
    def __init__(self, patience: int = 10, min_delta: float = 0,
                 monitor: str = 'val_loss', mode: str = 'min',
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
        self.wait = 0
        self.stopped_epoch = 0
        self.best_state_dict = None
    def on_train_begin(self, logs: Optional[Dict] = None):
        self.wait = 0
        self.stopped_epoch = 0
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')
        self.best_epoch = 0
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        if logs is None or self.monitor not in logs:
            return
        current = logs[self.monitor]
        if self.mode == 'min':
            improvement = self.best_value - current > self.min_delta
        else:
            improvement = current - self.best_value > self.min_delta
        if improvement:
            self.best_value = current
            self.best_epoch = epoch
            self.wait = 0
            if self.restore_best_weights:
                from ..utils.device import get_device
                import copy
                device = get_device()
                self.best_state_dict = copy.deepcopy(
                    torch.load('best_model.pth', map_location=device) 
                    if os.path.exists('best_model.pth') else None
                )
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                if self.restore_best_weights and self.best_state_dict is not None:
                    print("Restoring best weights from epoch", self.best_epoch + 1)
                    torch.save(self.best_state_dict, 'model.pth')
    def on_train_end(self, logs: Optional[Dict] = None):
        if self.stopped_epoch > 0:
            print(f"Training stopped early at epoch {self.stopped_epoch + 1}")
    def should_stop(self, current_value: float) -> bool:
        if self.mode == 'min':
            return current_value >= self.best_value - self.min_delta
        else:
            return current_value <= self.best_value + self.min_delta
        
class ModelCheckpoint(Callback):
    def __init__(self, filepath: str = 'best_model.pth',
                 monitor: str = 'val_loss', mode: str = 'min',
                 save_best_only: bool = True, save_freq: str = 'epoch',
                 verbose: int = 1):
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.verbose = verbose
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.batches_since_last_save = 0
    def on_train_begin(self, logs: Optional[Dict] = None):
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')
        self.batches_since_last_save = 0
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        if self.save_freq == 'epoch' and logs is not None:
            self._save_model(epoch, logs)
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        if isinstance(self.save_freq, int):
            self.batches_since_last_save += 1
            if self.batches_since_last_save >= self.save_freq:
                self._save_model(None, logs)
                self.batches_since_last_save = 0
    def _save_model(self, epoch: Optional[int], logs: Optional[Dict] = None):
        if logs is None or self.monitor not in logs:
            save_model = True
        else:
            current = logs[self.monitor]
            if self.mode == 'min':
                save_model = current < self.best_value - 1e-8
            else:
                save_model = current > self.best_value + 1e-8
            if save_model:
                self.best_value = current
        if save_model or not self.save_best_only:
            from ..utils.device import get_device
            device = get_device()
            model = torch.load('model.pth', map_location=device) if os.path.exists('model.pth') else None
            if model is not None:
                torch.save(model.state_dict(), self.filepath)
                if self.verbose > 0:
                    msg = f"Model saved to {self.filepath}"
                    if epoch is not None:
                        msg += f" at epoch {epoch + 1}"
                    if logs is not None and self.monitor in logs:
                        msg += f" with {self.monitor}: {logs[self.monitor]:.4f}"
                    print(msg)

class LearningRateScheduler(Callback):
    def __init__(self, scheduler, update_freq: str = 'epoch'):
        self.scheduler = scheduler
        self.update_freq = update_freq
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        if self.update_freq == 'epoch':
            self.scheduler.step()
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        if self.update_freq == 'batch':
            self.scheduler.step()

class TensorBoardLogger(Callback):
    def __init__(self, log_dir: str = './logs/tensorboard',
                 update_freq: str = 'epoch'):
        self.log_dir = log_dir
        self.update_freq = update_freq
        self.writer = None
        self.global_step = 0
        os.makedirs(log_dir, exist_ok=True)
    def on_train_begin(self, logs: Optional[Dict] = None):
        from torch.utils.tensorboard import SummaryWriter
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.writer = SummaryWriter(f"{self.log_dir}/{timestamp}")
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        if self.writer is not None and logs is not None:
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, epoch)
            self.global_step += 1
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        if self.update_freq == 'batch' and self.writer is not None and logs is not None:
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f'batch_{key}', value, self.global_step)
            self.global_step += 1
    def on_train_end(self, logs: Optional[Dict] = None):
        if self.writer is not None:
            self.writer.close()
class CSVLogger(Callback):
    def __init__(self, filename: str = './logs/training_log.csv',
                 separator: str = ',', append: bool = False):
        self.filename = filename
        self.separator = separator
        self.append = append
        self.file = None
        self.keys = None
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    def on_train_begin(self, logs: Optional[Dict] = None):
        mode = 'a' if self.append else 'w'
        self.file = open(self.filename, mode, newline='')
        if not self.append or os.path.getsize(self.filename) == 0:
            self.keys = ['epoch'] + list(logs.keys()) if logs else ['epoch']
            self.file.write(self.separator.join(self.keys) + '\n')
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        if self.file is not None and logs is not None:
            if self.keys is None:
                self.keys = ['epoch'] + list(logs.keys())
            row = [str(epoch)]
            for key in self.keys[1:]:
                row.append(str(logs.get(key, '')))
            self.file.write(self.separator.join(row) + '\n')
            self.file.flush()
    def on_train_end(self, logs: Optional[Dict] = None):
        if self.file is not None:
            self.file.close()