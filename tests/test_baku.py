"""Regression tests for the few-shot training and recording loop."""
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

BAKU = Path(__file__).resolve().parents[1] / "SEIL" / "baku"
sys.path.insert(0, str(BAKU))
try:
    import utils
    from agent.baku import BCAgent
    from logger import MetersGroup
    from read_data.libero import BCDataset
    from replay_buffer import _worker_init_fn
finally:
    sys.path.pop(0)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(suffix=".demos")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_task(self, directory, ids, name="task"):
        folder = self.root / directory
        folder.mkdir(exist_ok=True)
        obs = dict(
            pixels=np.zeros((1, 8, 8, 3), dtype=np.uint8),
            pixels_egocentric=np.zeros((1, 8, 8, 3), dtype=np.uint8),
            joint_states=np.zeros((1, 7)), gripper_states=np.zeros((1, 2)),
        )
        data = dict(
            observations=[obs for _ in ids],
            actions=[np.full((1, 7), i) for i in ids],
            states=[np.full((1, 4), i) for i in ids],
            task_emb=np.ones(384),
        )
        with (folder / f"{name}.pkl").open("wb") as f:
            pickle.dump(data, f)
        return str(folder)

    def dataset(self, rounds, limits=None, shots=2, names=("task",)):
        return BCDataset(
            path=self.root, suite="libero_10", scenes=["scene"], tasks=[{"scene": names}],
            num_demos_per_task=shots, obs_type="pixels", history=False, history_len=1,
            prompt="text", temporal_agg=True, num_queries=10, img_size=8,
            store_actions=True, use_save_demo=True, save_demo_path=rounds,
            num_demo_per_round=limits,
        )

    def test_exact_round_counts_and_no_expert_leakage(self):
        self.write_task("libero_10", [1, 2, 3, 4])
        one = self.write_task("one", [9])
        many = self.write_task("many", range(10, 25))
        self.assertEqual(len(self.dataset(one)), 3)
        rounds = OmegaConf.create([one, many])
        pool = self.dataset(rounds)
        self.assertEqual([a[0, 0] for a in pool.actions], [1, 2, *range(9, 25)])
        self.assertEqual(pool._sample()["actions"].shape, (1, 10, 7))
        listing = self.root / "rounds.json"
        listing.write_text(json.dumps([one, many]))
        self.assertEqual(len(self.dataset(listing, limits=[1, 3])), 6)
        with self.assertRaises(ValueError):
            self.dataset(rounds, limits=[1])
        with self.assertRaises(ValueError):
            self.dataset([], shots=0)
        with self.assertRaises(ValueError):
            self.dataset(one, shots=-1)

    def test_no_success_for_one_task_keeps_other_tasks_sampleable(self):
        for name in ("empty", "task"):
            self.write_task("libero_10", [1, 2], name)
        self.write_task("record", [], "empty")
        record = self.write_task("record", [7])
        pool = self.dataset(record, shots=0, names=("empty", "task"))
        episode, task_index = pool._sample_episode()
        self.assertEqual(task_index, 1)
        self.assertEqual(episode["action"][0, 0], 7)

    def test_paper_settings_compose(self):
        with hydra.initialize_config_dir(config_dir=str(BAKU / "cfgs")):
            train = hydra.compose(config_name="config", overrides=["use_ema=true", "root_dir=/data"])
            record = hydra.compose(config_name="config_record")
            evaluate = hydra.compose(config_name="config_eval")
        self.assertFalse(train.load_bc or train.use_save_demo)
        self.assertEqual(train.expert_dataset.path, "/data")
        self.assertEqual(train.ema_decay, 0.999)
        self.assertEqual(record.suite.num_eval_episodes, 25)
        self.assertTrue(evaluate.benchmarking)
        self.assertEqual(evaluate.suite.num_eval_episodes, 50)
        self.assertIsInstance(evaluate.expert_dataset.num_demos_per_task, int)
        _worker_init_fn(0)

    def test_reusing_training_directory_without_episode_counter(self):
        path = self.root / "train.csv"
        path.write_text("actor_loss,frame,step\n3,0,0\n2,100,100\n")
        meters = MetersGroup(path, formating=[])
        meters._remove_old_entries(dict(actor_loss=1, frame=100, step=100))
        self.assertEqual(path.read_text().splitlines(), ["actor_loss,frame,step", "3,0,0"])

    def test_ema_and_renamed_checkpoints(self):
        base, ema = torch.nn.BatchNorm1d(2), torch.nn.BatchNorm1d(2)
        base.weight.data.fill_(2)
        base.num_batches_tracked.fill_(8)
        utils.ema_update(ema, base)
        torch.testing.assert_close(ema.weight, torch.full((2,), 1.001))
        self.assertEqual(int(ema.num_batches_tracked), 8)
        for value in (ema, ema.state_dict()):
            filename = self.root / "renamed.pt"
            torch.save({"actor": value, "encoder": value}, filename)
            loaded = utils.load_policy_snapshot(filename, "cpu")
            torch.testing.assert_close(loaded["actor"], ema.state_dict())

    def test_zero_action_components_are_valid(self):
        # Bypass the network and supply an action chunk with a stationary joint.
        action = torch.tensor([[[0.5, 0.0, -0.5, 0.0]]])
        agent = SimpleNamespace(
            obs_type="features", feature_key="features", use_language=False,
            observation_buffer=[], encoder=lambda x: x, prompt="text",
            device="cpu", policy_head="deterministic", stddev_schedule=0.1,
            actor=lambda *args: SimpleNamespace(mean=action), temporal_agg=True,
            num_queries=2, _act_dim=2, all_time_actions=torch.zeros(2, 4, 2),
        )
        out = BCAgent.act(agent, {"features": np.zeros(5)}, None, None, 0, 0, eval_mode=True)
        np.testing.assert_allclose(out, [0.5, 0.0])
