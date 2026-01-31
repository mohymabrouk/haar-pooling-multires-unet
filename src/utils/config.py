import yaml
import json
import os
from typing import Dict, Any, Optional, Union
import argparse


def load_config(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    
    _, ext = os.path.splitext(path)
    
    with open(path, 'r') as f:
        if ext.lower() in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif ext.lower() == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration format: {ext}")
    
    return config or {}


def save_config(config: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    _, ext = os.path.splitext(path)
    
    with open(path, 'w') as f:
        if ext.lower() in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False)
        elif ext.lower() == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported configuration format: {ext}")
    
    print(f"Configuration saved to {path}")


def merge_configs(base: Dict[str, Any], 
                  override: Dict[str, Any]) -> Dict[str, Any]:
    merged = base.copy()
    
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Training configuration')
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'multiresnet'],
                       help='Model type')
    parser.add_argument('--in_channels', type=int, default=1,
                       help='Input channels')
    parser.add_argument('--out_channels', type=int, default=1,
                       help='Output channels')
    parser.add_argument('--base_channels', type=int, default=64,
                       help='Base channels')
    parser.add_argument('--depth', type=int, default=4,
                       help='Network depth')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--dataset', type=str, default='mnist',
                       help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Data directory')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Log directory')
    parser.add_argument('--experiment_name', type=str, default='exp',
                       help='Experiment name')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    
    return parser.parse_args()


def merge_cli_overrides(config: Dict[str, Any], 
                        args: argparse.Namespace) -> Dict[str, Any]:
    cli_to_config = {
        'model': 'model.type',
        'in_channels': 'model.in_channels',
        'out_channels': 'model.out_channels',
        'base_channels': 'model.base_channels',
        'depth': 'model.depth',
        'batch_size': 'training.batch_size',
        'epochs': 'training.epochs',
        'lr': 'training.optimizer.lr',
        'weight_decay': 'training.optimizer.weight_decay',
        'dataset': 'data.dataset',
        'data_dir': 'data.data_dir',
        'log_dir': 'logging.log_dir',
        'experiment_name': 'logging.experiment_name',
        'seed': 'training.seed',
        'device': 'training.device',
        'num_workers': 'data.num_workers'
    }
    
    for cli_key, config_key in cli_to_config.items():
        cli_value = getattr(args, cli_key)
        if cli_value is not None:
            # Skip if value is default and config already has value
            if cli_value == parser.get_default(cli_key):
                continue
            
            # Set nested config value
            keys = config_key.split('.')
            current = config
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[keys[-1]] = cli_value
    
    return config


def load_config_with_cli() -> Dict[str, Any]:
    args = parse_cli_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = {}
    config = merge_cli_overrides(config, args)
    
    return config


def print_config(config: Dict[str, Any], indent: int = 0):

    for key, value in config.items():
        if isinstance(value, dict):
            print(' ' * indent + f'{key}:')
            print_config(value, indent + 2)
        else:
            print(' ' * indent + f'{key}: {value}')


def save_config_as_code(config: Dict[str, Any], path: str):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    with open(path, 'w') as f:
        f.write('# Configuration generated from file\n')
        f.write('config = ')

        def dict_to_str(d, indent=0):
            lines = []
            for key, value in d.items():
                if isinstance(value, dict):
                    lines.append(' ' * indent + f"'{key}': {{")
                    lines.append(dict_to_str(value, indent + 2))
                    lines.append(' ' * indent + '},')
                elif isinstance(value, str):
                    lines.append(' ' * indent + f"'{key}': '{value}',")
                else:
                    lines.append(' ' * indent + f"'{key}': {value},")
            return '\n'.join(lines)
        
        f.write('{\n')
        f.write(dict_to_str(config, 2))
        f.write('\n}\n')
    
    print(f"Configuration saved as Python code to {path}")
