import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from dataset import SelectDataset
import os
from tqdm import tqdm
import wandb
from model import DecisionTransformer,SeqClassifier
from collate_function import collate_fn
# Remember to set the NAME2CLASS.py the map between task name and cls_id

@hydra.main(config_path=".", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    
    torch.manual_seed(cfg.seed)

    # 初始化wandb
    wandb.init(
        project="evolve-selector",
        config=OmegaConf.to_container(cfg, resolve=True),
        mode="offline", 
    )

    train_set = SelectDataset(expert_shots=cfg.data.expert_shots,val_ratio = cfg.data.val_ratio,test_ratio =cfg.data.test_ratio, path=cfg.data.data_path,suite=cfg.data.suite,save_demo_path=cfg.data.save_path,split="train",random_seed=cfg.seed)
    val_set = SelectDataset(expert_shots=cfg.data.expert_shots,val_ratio = cfg.data.val_ratio,test_ratio =cfg.data.test_ratio,path=cfg.data.data_path,suite=cfg.data.suite,save_demo_path=cfg.data.save_path,split="val",random_seed=cfg.seed)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=True,num_workers=cfg.num_workers,collate_fn=collate_fn)

    print("total training samples:",len(train_set))
    print("total samples:",train_set.total_sample)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    img_input_shape = None
    if cfg.model.use_img:
        img_input_shape = val_set.img_shape
    context_len = val_set.max_sequence_len

    model = SeqClassifier(
        input_dim=cfg.model.action_dim, 
        embedding_dim=128, 
        hidden_dim=cfg.model.h_dim, 
        n_layers=cfg.model.n_blocks, 
        dropout=cfg.model.drop_p,
        num_cls=cfg.model.num_cls,
        img_shape=img_input_shape
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr
    )
    best_val_acc = 0.0
    for epoch in range(cfg.epochs):
        # ---- Training ----
        model.train()
        running_loss, total, correct = 0.0, 0, 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [Train]")
        for actions,img, y,mask,lengths in train_bar:
            actions = actions.to(device)
            imgs = None
            if cfg.model.use_img:
                imgs = img.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(actions,imgs,lengths)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * actions.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += actions.size(0)
            train_bar.set_postfix(loss=loss.item())
        train_loss = running_loss / total
        train_acc = correct / total

        # ---- Validation ----
        if epoch > 0 and epoch % cfg.eval_epoch==0:
            model.eval()
            val_loss, val_total, val_correct = 0.0, 0, 0
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [Val]")
            with torch.no_grad():
                for actions,img, y,mask,lengths in val_bar:
                    actions = actions.to(device)
                    imgs = None
                    if cfg.model.use_img:
                        imgs = img.to(device)
                    y = y.to(device)               
                    logits = model(actions,imgs,lengths)
                    loss = loss_fn(logits, y)
                    preds = logits.argmax(dim=1)
                    val_loss += loss.item() * actions.size(0)
                    val_correct += (preds == y).sum().item()
                    val_total += actions.size(0)
                    val_bar.set_postfix(loss=loss.item())
            val_loss = val_loss / val_total
            val_acc = val_correct / val_total
            # ---- wandb记录 ----
            wandb.log({
                "epoch": epoch + 1,
                # "train/loss": train_loss,
                # "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                # "lr": scheduler.get_last_lr()[0]
            })
            print(
            f"Epoch {epoch+1}/{cfg.epochs}|"
            f" Val Loss: {val_loss:.4f}, Acc:{val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                os.makedirs(cfg.output_dir, exist_ok=True)
                model_path = os.path.join(cfg.output_dir, 'best_model.pt')
                torch.save(model.state_dict(), model_path)
                wandb.run.summary["best_val_acc"] = val_acc
                wandb.run.summary["best_model_path"] = model_path

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "train/acc": train_acc,
            # "val/loss": val_loss,
            # "val/acc": val_acc,
            "lr": scheduler.get_last_lr()[0]
        })

        print(
            f"Epoch {epoch+1}/{cfg.epochs}|"
            f" Train Loss: {train_loss:.4f}, Acc:{train_acc:.4f} |")
            # f" Val Loss: {val_loss:.4f}, Acc:{val_acc:.4f}")


    os.makedirs(cfg.output_dir, exist_ok=True)
    model_path = os.path.join(cfg.output_dir, 'last_model.pt')
    torch.save(model.state_dict(), model_path)

if __name__ == "__main__":
    main()
