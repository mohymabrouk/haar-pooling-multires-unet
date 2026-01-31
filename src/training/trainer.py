import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Callable, Any, Tuple
import time
import numpy as np
from tqdm import tqdm
from ..utils.device import get_device
from ..utils.seed import set_seed
from .callbacks import Callback, EarlyStopping, ModelCheckpoint



class Trainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable, device: Optional[torch.device] = None,
                 callbacks: Optional[List[Callback]] = None,
                 log_dir: str = './logs'):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device or get_device()
        self.callbacks = callbacks or []
        self.log_dir = log_dir
        self.model.to(self.device)
        self.epoch = 0
        self.best_loss = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }
    def train_one_epoch(self, train_loader: DataLoader,
                        val_loader: Optional[DataLoader] = None,
                        metrics: Optional[Dict[str, Callable]] = None) -> Dict[str, float]:
        self.model.train()
        epoch_loss = 0.0
        batch_metrics = {name: [] for name in (metrics or {})}
        pbar = tqdm(train_loader, desc=f'Epoch {self.epoch + 1}')
        for batch_idx, batch in enumerate(pbar):
            inputs, targets = self._prepare_batch(batch)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item()
            if metrics:
                with torch.no_grad():
                    for name, metric_fn in metrics.items():
                        metric_val = metric_fn(outputs, targets)
                        batch_metrics[name].append(metric_val)
            pbar.set_postfix({'loss': loss.item()})
            for callback in self.callbacks:
                callback.on_batch_end(batch_idx, loss.item())
        epoch_stats = {'train_loss': epoch_loss / len(train_loader)}
        if metrics:
            for name, values in batch_metrics.items():
                epoch_stats[f'train_{name}'] = np.mean(values)
        if val_loader is not None:
            val_stats = self.evaluate(val_loader, metrics)
            epoch_stats.update({f'val_{k}': v for k, v in val_stats.items()})
            if 'loss' in val_stats and val_stats['loss'] < self.best_loss:
                self.best_loss = val_stats['loss']
        self.history['train_loss'].append(epoch_stats['train_loss'])
        if val_loader is not None:
            self.history['val_loss'].append(epoch_stats['val_loss'])
        self.epoch += 1
        for callback in self.callbacks:
            callback.on_epoch_end(self.epoch, epoch_stats)
        return epoch_stats
    def evaluate(self, data_loader: DataLoader,
                 metrics: Optional[Dict[str, Callable]] = None) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        batch_metrics = {name: [] for name in (metrics or {})}
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Evaluating'):
                inputs, targets = self._prepare_batch(batch)
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                total_loss += loss.item()
                if metrics:
                    for name, metric_fn in metrics.items():
                        metric_val = metric_fn(outputs, targets)
                        batch_metrics[name].append(metric_val)
        stats = {'loss': total_loss / len(data_loader)}
        if metrics:
            for name, values in batch_metrics.items():
                stats[name] = np.mean(values)
        return stats
    def fit(self, train_loader: DataLoader, 
            val_loader: Optional[DataLoader] = None,
            epochs: int = 100,
            metrics: Optional[Dict[str, Callable]] = None) -> Dict[str, List]:
        for callback in self.callbacks:
            callback.on_train_begin()
        for epoch in range(epochs):
            for callback in self.callbacks:
                callback.on_epoch_begin(epoch)
            epoch_stats = self.train_one_epoch(train_loader, val_loader, metrics)
            print(f"Epoch {epoch + 1}/{epochs}:")
            for key, value in epoch_stats.items():
                print(f"  {key}: {value:.4f}")
            print()
            stop_training = False
            for callback in self.callbacks:
                if isinstance(callback, EarlyStopping):
                    if callback.should_stop(epoch_stats.get('val_loss', float('inf'))):
                        stop_training = True
                        print(f"Early stopping triggered at epoch {epoch + 1}")
            if stop_training:
                break
        for callback in self.callbacks:
            callback.on_train_end()
        return self.history
    def predict(self, data_loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Predicting'):
                inputs, targets = self._prepare_batch(batch)
                outputs = self.model(inputs)
                all_predictions.append(outputs.cpu())
                all_targets.append(targets.cpu())
        return torch.cat(all_predictions), torch.cat(all_targets)
    def _prepare_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch
        else:
            inputs = batch
            targets = None
        inputs = inputs.to(self.device)
        if targets is not None:
            targets = targets.to(self.device)
        return inputs, targets
    def save_checkpoint(self, path: str):
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'history': self.history
        }
        torch.save(checkpoint, path)
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.history = checkpoint['history']
def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    loss_fn: Callable, device: torch.device,
                    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    num_batches = len(loader)
    for batch in tqdm(loader, desc='Training'):
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch
        else:
            inputs = batch
            targets = None
        inputs = inputs.to(device)
        if targets is not None:
            targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if scheduler is not None:
        scheduler.step()
    return {'loss': total_loss / num_batches}
def eval_one_epoch(model: nn.Module, loader: DataLoader,
                   loss_fn: Callable, device: torch.device,
                   metrics: Optional[Dict[str, Callable]] = None) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    batch_metrics = {name: [] for name in (metrics or {})}
    num_batches = len(loader)
    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating'):
            if isinstance(batch, (list, tuple)):
                inputs, targets = batch
            else:
                inputs = batch
                targets = None
            inputs = inputs.to(device)
            if targets is not None:
                targets = targets.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            total_loss += loss.item()
            if metrics:
                for name, metric_fn in metrics.items():
                    metric_val = metric_fn(outputs, targets)
                    batch_metrics[name].append(metric_val)
    stats = {'loss': total_loss / num_batches}
    if metrics:
        for name, values in batch_metrics.items():
            stats[name] = np.mean(values)
    return stats
def fit(model: nn.Module, train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        loss_fn: Optional[Callable] = None,
        epochs: int = 100,
        device: Optional[torch.device] = None,
        callbacks: Optional[List[Callback]] = None,
        metrics: Optional[Dict[str, Callable]] = None) -> Dict[str, List]:
    device = device or get_device()
    model.to(device)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if loss_fn is None:
        loss_fn = nn.MSELoss()
    callbacks = callbacks or []
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': {name: [] for name in (metrics or {})},
        'val_metrics': {name: [] for name in (metrics or {})}
    }
    for callback in callbacks:
        callback.on_train_begin()
    for epoch in range(epochs):
        for callback in callbacks:
            callback.on_epoch_begin(epoch)
        train_stats = train_one_epoch(model, train_loader, optimizer, 
                                     loss_fn, device)
        history['train_loss'].append(train_stats['loss'])
        if val_loader is not None:
            val_stats = eval_one_epoch(model, val_loader, loss_fn,
                                      device, metrics)
            history['val_loss'].append(val_stats['loss'])
            if metrics:
                for name in metrics:
                    if f'train_{name}' in train_stats:
                        history['train_metrics'][name].append(train_stats[f'train_{name}'])
                    if name in val_stats:
                        history['val_metrics'][name].append(val_stats[name])
        print(f"Epoch {epoch + 1}/{epochs}:")
        print(f"  Train Loss: {train_stats['loss']:.4f}")
        if val_loader is not None:
            print(f"  Val Loss: {val_stats['loss']:.4f}")
        print()
        for callback in callbacks:
            callback.on_epoch_end(epoch, {**train_stats, **(val_stats if val_loader else {})})
        stop_training = False
        for callback in callbacks:
            if isinstance(callback, EarlyStopping):
                if callback.should_stop(val_stats.get('loss', float('inf'))):
                    stop_training = True
                    print(f"Early stopping triggered at epoch {epoch + 1}")
        if stop_training:
            break
    for callback in callbacks:
        callback.on_train_end()
    return history