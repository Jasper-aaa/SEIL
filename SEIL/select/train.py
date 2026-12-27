from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from collate_function import collate_fn
from dataset import SelectDataset
from model import build_classifier


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    running_loss, total, correct = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for actions, images, labels, _, lengths in tqdm(loader, desc="Train" if training else "Val"):
            images = images.to(device) if model.encoder.img_encoder is not None else None
            labels = labels.to(device)
            logits = model(actions.to(device), images, lengths)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return running_loss / total, correct / total


@hydra.main(config_path=".", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)
    output_dir = Path(to_absolute_path(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.use_wandb:
        import wandb
        wandb.init(
            project="evolve-selector",
            config=OmegaConf.to_container(cfg, resolve=True),
            mode="offline",
        )

    dataset_args = dict(
        expert_shots=cfg.data.expert_shots,
        path=to_absolute_path(cfg.data.data_path),
        suite=cfg.data.suite,
        save_demo_path=[to_absolute_path(p) for p in cfg.data.save_path],
        random_seed=cfg.seed,
    )
    train_set = SelectDataset(split="train", **dataset_args)
    val_set = SelectDataset(split="val", **dataset_args)
    loader_args = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=collate_fn)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    print(f"Training samples: {len(train_set)}, validation samples: {len(val_set)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classifier(cfg.model, train_set.img_shape).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr
    )
    best_val_acc = -1.0
    for epoch in range(1, cfg.epochs + 1):
        loss, acc = run_epoch(model, train_loader, device, optimizer)
        print(f"Epoch {epoch}/{cfg.epochs} | Train loss {loss:.4f}, accuracy {acc:.4f}")
        metrics = {
            "epoch": epoch, "train/loss": loss, "train/acc": acc,
            "lr": scheduler.get_last_lr()[0],
        }
        scheduler.step()
        if epoch % cfg.eval_epoch == 0 or epoch == cfg.epochs:
            val_loss, val_acc = run_epoch(model, val_loader, device)
            print(f"Val loss {val_loss:.4f}, accuracy {val_acc:.4f}")
            metrics.update({"val/loss": val_loss, "val/acc": val_acc})
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = output_dir / "best_model.pt"
                torch.save(model.state_dict(), model_path)
                if cfg.use_wandb:
                    wandb.run.summary["best_val_acc"] = val_acc
                    wandb.run.summary["best_model_path"] = str(model_path)
        if cfg.use_wandb:
            wandb.log(metrics)

    torch.save(model.state_dict(), output_dir / "last_model.pt")


if __name__ == "__main__":
    main()
