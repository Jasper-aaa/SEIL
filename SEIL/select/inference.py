import pickle
import random
from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from collate_function import collate_fn
from dataset import InferenceTool, selector_sample
from model import build_classifier


def select_indices(scored, mode, count, rng, threshold=0.5):
    """Choose up to count distinct trajectories from (index, confidence) pairs."""
    if count < 0:
        raise ValueError("num_to_save must be nonnegative")
    count = min(count, len(scored))
    if mode in ("random", "uniform"):
        return rng.sample([i for i, _ in scored], count)
    if mode == "threshold":
        return [i for i, score in scored if score > threshold][:count]

    ranked = [i for i, _ in sorted(scored, key=lambda pair: pair[1])]
    if mode == "ascending":
        return ranked[:count]
    if mode == "descending":
        return ranked[::-1][:count]
    if mode in ("divided", "mixed"):
        # The low-confidence half gets the extra sample when count is odd.
        return ranked[:(count + 1) // 2] + ranked[::-1][:count // 2]
    raise ValueError(f"Unknown select_mode {mode!r}")


def save(data, cls, save_idx, cfg, rng=None):
    task = data[cls]
    selected = select_indices(
        save_idx, cfg.select_mode, cfg.num_to_save,
        rng or random.Random(getattr(cfg, "seed", 0)), getattr(cfg, "threshold", 0.5),
    )
    output = {
        "observations": [task["observations"][i] for i in selected],
        "actions": [task["actions"][i][0] for i in selected],
        "states": [task["states"][i] for i in selected],
        "task_emb": task["task_emb"],
    }
    save_dir = Path(to_absolute_path(cfg.save_dir))
    save_dir.mkdir(parents=True, exist_ok=True)
    with (save_dir / f"{cls}.pkl").open("wb") as f:
        pickle.dump(output, f)
    return len(selected)


@torch.no_grad()
def predict(model, task, label, batch_size, device):
    """Score the true task class using the same first frame and lengths as training."""
    logits = []
    for start in range(0, len(task["actions"]), batch_size):
        batch = [
            selector_sample(action, task["observations"][i], label)
            for i, (action, _) in enumerate(task["actions"][start:start + batch_size], start)
        ]
        actions, images, _, _, lengths = collate_fn(batch)
        images = images.to(device) if model.encoder.img_encoder is not None else None
        logits.append(model(actions.to(device), images, lengths).cpu())
    return torch.cat(logits)


@hydra.main(config_path=".", config_name="config_inf")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    recordings = InferenceTool(
        [to_absolute_path(p) for p in cfg.inf_demo_path], suite=cfg.data.suite
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not cfg.model_weight and cfg.select_mode not in ("random", "uniform"):
        raise ValueError("Provide model_weight for confidence-based selection")

    model = None
    results = {}
    for cls, task in recordings:
        label = recordings.class2label[cls]
        count = len(task["actions"])
        accuracy = None
        confidence = []
        scored = [(i, None) for i in range(count)]
        if count and cfg.model_weight:
            if model is None:
                _, image, _ = selector_sample(task["actions"][0][0], task["observations"][0], label)
                model = build_classifier(cfg.model, image.shape, load_checkpoint=True)
                model.load_state_dict(torch.load(to_absolute_path(cfg.model_weight), map_location="cpu"))
                model.to(device).eval()
            logits = predict(model, task, label, cfg.batch_size, device)
            accuracy = (logits.argmax(dim=1) == label).sum().item() / count
            scored = list(enumerate(logits.softmax(dim=1)[:, label].tolist()))
            confidence = [(score, task["actions"][i][1]) for i, score in scored]

        saved = save({cls: task}, cls, scored, cfg, rng)
        print(f"{cls}: selected {saved}/{count}")
        results[cls] = {
            "test_acc": accuracy, "confidence_score": confidence,
            "num_demo": count, "num_save_demo": saved,
        }
    output_dir = Path(to_absolute_path(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_result_dict.pkl").open("wb") as f:
        pickle.dump(results, f)


if __name__ == "__main__":
    main()
