import torch
from torch.optim import Optimizer
import torch.nn as nn
from pathlib import Path



def latest_checkpoint_path(checkpoint_dir: Path) -> Path | None:
    checkpoint_files = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    return checkpoint_files[-1] if checkpoint_files else None

def find_checkpoint(
        resume_from: str | None,
        checkpoint_dir: Path,
) -> Path | None:
    """ 根据 resume_from 寻找 checkpoint """
    
    if resume_from is None:
        return None
    
    if resume_from == "latest":
        checkpoint_path = latest_checkpoint_path(checkpoint_dir)
    else:
        checkpoint_path = checkpoint_dir / resume_from

    if checkpoint_path is None or checkpoint_path.is_file() == False:
        raise FileNotFoundError(f"Checkpoint not exists: {checkpoint_path}")

    return checkpoint_path

def load_checkpoint(
        checkpoint_path: Path | None,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        ) -> tuple[int, int, float]:
    """ 加载 epoch 时 model、optimizer 相关信息，返回 [initial_epoch, global_step, best_validation_loss] """
    
    if checkpoint_path is None:
        return 0, 0, float('inf')
    if checkpoint_path.is_file() == False:
        raise FileNotFoundError(f"Checkpoint not exists: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    initial_epoch = state["epoch"] + 1
    global_step = state["global_step"]
    best_validation_loss = state["best_validation_loss"]

    return initial_epoch, global_step, best_validation_loss

def load_model_checkpoint(
        checkpoint_path: Path,
        model: nn.Module,
        ) -> None:
    """ 从 checkpoint 中恢复 model 参数 """

    if checkpoint_path.is_file() == False:
        raise FileNotFoundError(f"Checkpoint not exists: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])

def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
        ) -> None:
    """ 保存当前 epoch 相关信息"""
    checkpoint_state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_validation_loss": best_validation_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        }
    torch.save(
        checkpoint_state,
        checkpoint_path   
    )
    