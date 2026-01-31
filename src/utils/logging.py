import logging
import sys
import os
from typing import Optional, Dict, Any
from datetime import datetime
import json


def get_logger(name: str, log_path: Optional[str] = None,
               level: int = logging.INFO,
               format_string: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()  
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(format_string)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger
def setup_experiment_logging(experiment_name: str,
                            log_dir: str = './logs',
                            level: int = logging.INFO) -> Dict[str, Any]:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_dir = os.path.join(log_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)
    log_paths = {
        'experiment_dir': experiment_dir,
        'log_file': os.path.join(experiment_dir, 'experiment.log'),
        'metrics_file': os.path.join(experiment_dir, 'metrics.json'),
        'config_file': os.path.join(experiment_dir, 'config.yaml'),
        'checkpoints_dir': os.path.join(experiment_dir, 'checkpoints')
    }
    os.makedirs(log_paths['checkpoints_dir'], exist_ok=True)
    logger = get_logger(experiment_name, log_paths['log_file'], level)
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Log directory: {experiment_dir}")
    logger.info(f"Timestamp: {timestamp}")
    return {
        'logger': logger,
        'log_paths': log_paths
    }
def log_metrics(logger: logging.Logger, metrics: Dict[str, Any],
                step: Optional[int] = None, split: str = 'train',
                level: int = logging.INFO):
    if step is not None:
        message = f"[{split.upper()}] Step {step}:"
    else:
        message = f"[{split.upper()}]:"
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            message += f" {key}={value:.4f}"
        else:
            message += f" {key}={value}"
    logger.log(level, message)
def save_metrics_to_json(metrics: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def convert_tensors(obj):
        if isinstance(obj, dict):
            return {k: convert_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_tensors(item) for item in obj]
        elif hasattr(obj, 'item'):  
            return obj.item()
        else:
            return obj
    metrics = convert_tensors(metrics)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)
def load_metrics_from_json(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return json.load(f)
class MetricLogger:
    def __init__(self, name: str, log_dir: str = './logs'):
        self.name = name
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.metrics = {
            'train': {},
            'val': {},
            'test': {}
        }
        self.logger = get_logger(name)
    def log(self, split: str, metrics: Dict[str, Any], step: Optional[int] = None):
        if split not in self.metrics:
            self.metrics[split] = {}
        for key, value in metrics.items():
            if key not in self.metrics[split]:
                self.metrics[split][key] = []
            self.metrics[split][key].append({
                'step': step,
                'value': float(value) if hasattr(value, '__float__') else value
            })
        log_metrics(self.logger, metrics, step, split)
    def save(self):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = os.path.join(self.log_dir, f'{self.name}_metrics_{timestamp}.json')
        save_metrics_to_json(self.metrics, path)
        self.logger.info(f"Metrics saved to {path}")
    def get_metric(self, split: str, metric_name: str) -> list:
        if split in self.metrics and metric_name in self.metrics[split]:
            return [entry['value'] for entry in self.metrics[split][metric_name]]
        return []
    def get_best(self, split: str, metric_name: str,
                 mode: str = 'min') -> Dict[str, Any]:
        values = self.get_metric(split, metric_name)
        if not values:
            return {}
        if mode == 'min':
            best_idx = values.index(min(values))
        else:
            best_idx = values.index(max(values))
        return {
            'value': values[best_idx],
            'step': self.metrics[split][metric_name][best_idx]['step']
        }
def log_experiment_config(logger: logging.Logger, config: Dict[str, Any]):
    logger.info("Experiment Configuration:")
    logger.info("=" * 50)
    def log_dict(d, indent=0):
        for key, value in d.items():
            if isinstance(value, dict):
                logger.info(' ' * indent + f"{key}:")
                log_dict(value, indent + 2)
            else:
                logger.info(' ' * indent + f"{key}: {value}")
    log_dict(config)
    logger.info("=" * 50)
def log_model_summary(logger: logging.Logger, model):
    logger.info("Model Summary:")
    logger.info("=" * 50)
    logger.info(f"Model type: {model.__class__.__name__}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    logger.info("=" * 50)