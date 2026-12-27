import pickle
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from NAME2CLASS import SHORT_TO_FULL, TASK_MAP


def task_files(directory, suite):
    """Resolve full BAKU names and the original selector's short Long names."""
    files = {}
    for path in sorted(Path(directory).glob("*.pkl")):
        name = SHORT_TO_FULL.get(path.stem, path.stem)
        if name not in TASK_MAP[suite]:
            continue
        if name in files:
            raise ValueError(f"Duplicate data for {name} in {directory}")
        files[name] = path
    if not files:
        raise FileNotFoundError(f"No {suite} task files in {directory}")
    return files


def selector_sample(actions, observation, label):
    # Materialize just the first global RGB frame so the full video can be freed.
    image = to_tensor(observation["pixels"][0].copy())
    return torch.as_tensor(actions, dtype=torch.float32), image, label


class SelectDataset(Dataset):
    def __init__(
        self,
        split,
        path,
        suite,
        expert_shots,
        task=None,
        save_demo_path=(),
        val_ratio=0.1,
        test_ratio=0.1,
        random_seed=0,
    ):
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        if expert_shots < 0:
            raise ValueError("expert_shots must be nonnegative")

        rng = random.Random(random_seed)
        self.samples = []
        self.class2label = TASK_MAP[task or suite]
        sources = [Path(path) / suite]
        if split == "train":
            sources.extend(save_demo_path)
        for source_id, source in enumerate(sources):
            for name, file in task_files(source, task or suite).items():
                with file.open("rb") as f:
                    data = pickle.load(f)
                count = len(data["actions"])
                if count != len(data["observations"]):
                    raise ValueError(f"Mismatched actions and observations in {file}")
                if source_id:
                    indices = range(count)
                elif split == "train":
                    indices = range(min(count, expert_shots))
                else:
                    # Sample up to 20 unseen expert demonstrations per task.
                    unseen = range(expert_shots, count)
                    indices = rng.sample(unseen, min(20, len(unseen)))
                for i in indices:
                    self.samples.append(selector_sample(
                        data["actions"][i], data["observations"][i], self.class2label[name]
                    ))
                del data
        if not self.samples:
            raise ValueError(f"No {split} samples available with expert_shots={expert_shots}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @property
    def total_sample(self):
        return len(self.samples)

    @property
    def max_sequence_len(self):
        return max(len(actions) for actions, _, _ in self.samples)

    @property
    def img_shape(self):
        return self.samples[0][1].shape


class InferenceTool:
    """Merge recording directories one task at a time to bound video memory."""

    def __init__(self, save_demo_path, suite="libero_10"):
        if not save_demo_path:
            raise ValueError("Provide at least one recording directory in inf_demo_path")
        self.class2label = TASK_MAP[suite]
        self.sources = [task_files(path, suite) for path in save_demo_path]

    def __iter__(self):
        for name in self.class2label:
            task = {"actions": [], "observations": [], "states": [], "task_emb": None}
            for files in self.sources:
                if name not in files:
                    continue
                path = files[name]
                with path.open("rb") as f:
                    data = pickle.load(f)
                if not len(data["actions"]) == len(data["observations"]) == len(data["states"]):
                    raise ValueError(f"Mismatched episode counts in {path}")
                task["actions"].extend((a, path.parent.name) for a in data["actions"])
                task["observations"].extend(data["observations"])
                task["states"].extend(data["states"])
                if task["task_emb"] is None or len(data["actions"]):
                    task["task_emb"] = data.get("task_emb", data.get("task_embed"))
                del data
            yield name, task

    def get_data(self):
        return dict(self)

    def cls_dist(self):
        return {name: len(task["actions"]) for name, task in self}
