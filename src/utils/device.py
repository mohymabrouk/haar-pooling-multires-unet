import torch
from typing import Optional


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device

def get_device_count() -> int:
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0
def set_device(device: torch.device):
    torch.set_default_device(device)
    print(f"Default device set to: {device}")
def empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("CUDA cache cleared")
def get_device_memory_info(device: Optional[torch.device] = None) -> dict:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        memory_allocated = torch.cuda.memory_allocated(device) / 1024**3  
        memory_reserved = torch.cuda.memory_reserved(device) / 1024**3  
        memory_free = torch.cuda.get_device_properties(device).total_memory / 1024**3 - memory_allocated
        return {
            'device': str(device),
            'memory_allocated_gb': memory_allocated,
            'memory_reserved_gb': memory_reserved,
            'memory_free_gb': memory_free,
            'memory_total_gb': torch.cuda.get_device_properties(device).total_memory / 1024**3
        }
    else:
        return {
            'device': 'cpu',
            'memory_allocated_gb': 0,
            'memory_reserved_gb': 0,
            'memory_free_gb': 0,
            'memory_total_gb': 0
        }
def print_device_info():
    print("=" * 50)
    print("Device Information")
    print("=" * 50)
    print(f"CPU count: {torch.get_num_threads()}")
    if torch.cuda.is_available():
        print(f"CUDA available: Yes")
        print(f"CUDA version: {torch.version.cuda}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nDevice {i}: {props.name}")
            print(f"  Compute capability: {props.major}.{props.minor}")
            print(f"  Total memory: {props.total_memory / 1024**3:.2f} GB")
            print(f"  Multiprocessors: {props.multi_processor_count}")
    else:
        print(f"CUDA available: No")
    print("=" * 50)
def move_to_device(data, device: torch.device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (list, tuple)):
        return type(data)(move_to_device(item, device) for item in data)
    elif isinstance(data, dict):
        return {key: move_to_device(value, device) for key, value in data.items()}
    else:
        return data