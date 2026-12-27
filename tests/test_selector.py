import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

SEIL = Path(__file__).resolve().parents[1] / "SEIL"
SELECTOR = SEIL / "select"
sys.path.insert(0, str(SELECTOR))
try:
    from NAME2CLASS import SHORT_TO_FULL, TASK_MAP
    from collate_function import collate_fn
    from dataset import InferenceTool, SelectDataset
    from inference import predict, save, select_indices
    from model import build_classifier
finally:
    sys.path.pop(0)


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_class_ids_match_baku(self):
        for suite, labels in TASK_MAP.items():
            cfg = OmegaConf.load(SEIL / "baku/cfgs/suite/task" / f"{suite}.yaml")
            tasks = [name for scene in cfg.tasks for group in scene.values() for name in group]
            self.assertEqual([labels[name] for name in tasks], list(range(10)))

    def test_schemes(self):
        rng = random.Random(42)
        scored = [(i, i / 25) for i in range(25)]
        self.assertEqual(select_indices(scored, "ascending", 2, rng), [0, 1])
        self.assertEqual(select_indices(scored, "descending", 2, rng), [24, 23])
        self.assertEqual(set(select_indices(scored, "mixed", 15, rng)),
                         set(range(8)) | set(range(18, 25)))
        self.assertEqual(select_indices(scored, "random", 15, rng),
                         select_indices(scored, "uniform", 15, random.Random(42)))
        for n in (0, 1, 8, 14, 15, 25):
            tied = [(i, 0.5) for i in range(n)]
            for mode in ("divided", "random"):
                chosen = select_indices(tied, mode, 15, rng)
                self.assertEqual(len(chosen), min(n, 15))
                self.assertEqual(len(chosen), len(set(chosen)))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.short, self.full = next(iter(SHORT_TO_FULL.items()))

    def write_episodes(self, folder, name, count):
        folder.mkdir(exist_ok=True)
        lengths = [2 + i % 4 for i in range(count)]
        episodes = {
            "actions": [np.full((n, 7), i, dtype=np.float32) for i, n in enumerate(lengths)],
            "observations": [
                {"pixels": np.full((n, 32, 32, 3), i, dtype=np.uint8)}
                for i, n in enumerate(lengths)
            ],
            "states": [np.full((n, 2), i) for i, n in enumerate(lengths)],
            "task_emb": np.ones(384),
        }
        with (folder / f"{name}.pkl").open("wb") as f:
            pickle.dump(episodes, f)

    def test_splits_and_round_trip(self):
        self.write_episodes(self.root / "libero_10", self.full, 30)
        self.write_episodes(self.root / "record", self.short, 3)
        self.write_episodes(self.root / "record", list(TASK_MAP["libero_10"])[1], 0)
        data = InferenceTool([self.root / "record"]).get_data()
        cfg = OmegaConf.create({
            "select_mode": "descending", "num_to_save": 15, "seed": 42,
            "save_dir": str(self.root / "selected"),
        })
        self.assertEqual(save(data, self.full, [(i, i) for i in range(3)], cfg), 3)
        other = list(TASK_MAP["libero_10"])[1]
        self.assertEqual(save(data, other, [], cfg), 0)
        with (self.root / "selected" / f"{self.full}.pkl").open("rb") as f:
            selected = pickle.load(f)
        self.assertEqual(selected["states"][0][0, 0], 2)
        self.assertEqual(selected["task_emb"].shape, (384,))

        args = dict(path=self.root, suite="libero_10", expert_shots=2,
                    save_demo_path=[cfg.save_dir], random_seed=42)
        train = SelectDataset(split="train", **args)
        val = SelectDataset(split="val", **args)
        self.assertEqual([a[0, 0] for a, _, _ in train], [0, 1, 2, 1, 0])
        unseen = [int(a[0, 0]) for a, _, _ in val]
        self.assertEqual(len(set(unseen)), 20)
        self.assertGreaterEqual(min(unseen), 2)
        self.assertEqual(unseen, [int(a[0, 0]) for a, _, _ in SelectDataset(split="val", **args)])

    def test_backbone_freezing_and_defaults(self):
        cfg = OmegaConf.load(SELECTOR / "config.yaml")
        self.assertEqual(cfg.lr, 0.001)
        self.assertTrue(cfg.model.pretrain_img_encoder)
        cfg.model.pretrain_img_encoder = False
        for freeze in (True, False):
            cfg.model.freeze_img_encoder = freeze
            model = build_classifier(cfg.model, (3, 32, 32)).train()
            encoder = model.encoder.img_encoder
            self.assertEqual(encoder.block_4.bn1.training, not freeze)
            self.assertEqual(encoder.block_4.conv1.weight.requires_grad, not freeze)
            self.assertTrue(encoder.projection_layer.projection.weight.requires_grad)

    @torch.no_grad()
    def test_training_and_inference_logits_match(self):
        self.write_episodes(self.root / "libero_10", self.full, 2)
        train = SelectDataset("train", self.root, "libero_10", 2)
        task = InferenceTool([self.root / "libero_10"]).get_data()[self.full]
        actions, images, _, mask, lengths = collate_fn(list(train))
        self.assertEqual(mask.sum(1).tolist(), [2, 3])
        self.assertTrue(torch.allclose(images[1], torch.full_like(images[1], 1 / 255)))
        for use_img in (True, False):
            cfg = OmegaConf.load(SELECTOR / "config.yaml").model
            cfg.use_img = use_img
            cfg.pretrain_img_encoder = False
            model = build_classifier(cfg, train.img_shape).eval()
            expected = model(actions, images if use_img else None, lengths)
            inf_cfg = OmegaConf.load(SELECTOR / "config_inf.yaml").model
            inf_cfg.use_img = use_img
            restored = build_classifier(inf_cfg, images.shape[1:], load_checkpoint=True).eval()
            restored.load_state_dict(model.state_dict())
            actual = predict(restored, task, 0, batch_size=1, device="cpu")
            torch.testing.assert_close(actual, expected)
