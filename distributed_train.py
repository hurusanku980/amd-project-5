import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def train(rank, world_size):
    setup(rank, world_size)

    model_name = "meta-llama/Llama-3-8b-hf"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])

    print(f"GPU {rank}: {torch.cuda.get_device_name(rank)}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")

    # Training loop placeholder
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    for epoch in range(3):
        print(f"Rank {rank}, Epoch {epoch}")
        # Actual training would go here

    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    print(f"Using {world_size} AMD GPUs")
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size)
