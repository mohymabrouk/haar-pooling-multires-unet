import random
import numpy as np
import torch
import os

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    print(f"Random seed set to {seed}")
    print(f"CUDA deterministic: {torch.backends.cudnn.deterministic}")
    print(f"CUDA benchmark: {torch.backends.cudnn.benchmark}")

def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
def get_dataloader_seed_generator(seed: int = 42):
    g = torch.Generator()
    g.manual_seed(seed)
    return g