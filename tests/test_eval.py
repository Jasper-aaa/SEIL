"""Exercise the production LIBERO wrapper chain without MuJoCo or assets."""
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "SEIL" / "baku"))
try:
    from eval import WorkspaceIL
    from record import WorkspaceIL as Recorder
    from suite import libero
finally:
    sys.path.pop(0)


class Simulator:
    def __init__(self, **kwargs):
        self.env = SimpleNamespace(action_spec=(-np.ones(7), np.ones(7)))
        self.events = []

    def seed(self, seed):
        self.seed_value = seed

    def reset(self, **kwargs):
        self.events.append(("reset", kwargs))
        self.state = np.array([0])
        return self.obs()

    def set_init_state(self, state):
        self.events.append(("restore", state[0]))
        self.state = state.copy()
        return self.obs()

    def obs(self):
        image = np.full((2, 3, 3), self.state[0], dtype=np.uint8)
        return {
            "agentview_image": image, "robot0_eye_in_hand_image": image + 1,
            "robot0_joint_pos": np.zeros(7), "robot0_gripper_qpos": np.zeros(2),
            "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.zeros(4),
        }

    def get_sim_state(self):
        return self.state

    def check_success(self):
        return self.state[0] == 1

    def step(self, action):
        # 1 succeeds immediately, 2 terminates without success, 3 hits the horizon.
        return self.obs(), float(self.check_success()), self.state[0] < 3, {}


def make_envs(benchmarking=True, names=("B", "A"), repeat=1):
    suite = MagicMock()
    suite.get_task_names.return_value = ["A", "B"]
    suite.get_task.return_value = SimpleNamespace(problem_folder="test", bddl_file="task")
    suite.get_task_init_states.side_effect = lambda i: np.array([[1 + i], [3]])
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"test": lambda: suite})
    modules = {
        "libero.libero": SimpleNamespace(benchmark=benchmark, get_libero_path=lambda _: ""),
        "libero.libero.envs": SimpleNamespace(OffScreenRenderEnv=Simulator),
    }
    with patch.dict(sys.modules, modules), patch.object(libero, "open", create=True):
        return libero.make(
            "test", ["scene"], [{"scene": names}], frame_stack=2, action_repeat=repeat,
            seed=1, height=2, width=3, max_episode_len=3, max_state_dim=4,
            eval=True, benchmarking=benchmarking,
        )


class LiberoWrapperTests(unittest.TestCase):
    def test_numpy_benchmark_state_file(self):
        states = np.arange(12, dtype=np.float64).reshape(3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pruned_init"
            torch.save(states, path)
            suite = SimpleNamespace(get_task_init_states=lambda idx: torch.load(path))
            np.testing.assert_array_equal(libero._benchmark_states(suite, 0), states)

    def test_reset_restores_both_views_and_clears_previous_episode(self):
        envs, names, states = make_envs()
        self.assertEqual(names, ["B", "A"])
        self.assertEqual([s[0, 0] for s in states], [2, 1])
        env = envs[0]
        for state in states[0]:
            first = env.reset(init_state=state, tag="episode")
            self.assertEqual(env.events[-2:], [("reset", {"tag": "episode"}), ("restore", state[0])])
            self.assertTrue(first.first())
            self.assertEqual(first.observation["pixels"].shape, (6, 2, 3))
            np.testing.assert_array_equal(first.observation["pixels"], state[0])
            np.testing.assert_array_equal(first.observation["pixels_egocentric"], state[0] + 1)
            self.assertEqual(first.observation["features"][0], state[0])
            env.step(np.zeros(7))
        first = env.reset()
        self.assertEqual(env.events[-1], ("reset", {}))
        np.testing.assert_array_equal(first.observation["pixels"], 0)

    def test_no_silent_task_fallback(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            make_envs(names=["missing"])
        self.assertEqual(len(make_envs(benchmarking=False)), 2)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        ws = self.ws = WorkspaceIL.__new__(WorkspaceIL)
        ws.work_dir = Path(directory.name)
        ws.env, ws.task_descriptions, ws.init_states = make_envs(repeat=2)
        ws.cfg = SimpleNamespace(
            seed=9, prompt="text", bc_weight="test.pt", experiment_label="base",
            suite=SimpleNamespace(name="libero", num_eval_episodes=2, action_repeat=2),
        )
        ws.dataset, ws.agent, ws.logger, ws.video_recorder = [MagicMock() for _ in range(4)]
        ws.agent.act.return_value = np.zeros(7)

    def test_evaluation_counts_terminal_failures_and_partial_action_repeats(self):
        self.ws.eval()
        lines = (self.ws.work_dir / "eval_episodes.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        self.assertEqual([r["success"] for r in rows], [False, False, True, False])
        self.assertEqual([r["actual_init_state"] for r in rows], [[2], [3], [1], [3]])
        self.assertEqual([r["reset_seed"] for r in rows], [9, 10, 9, 10])
        self.assertEqual([r["length"] for r in rows], [1, 3, 1, 3])
        log = self.ws.logger.log_and_dump_ctx.return_value.__enter__.return_value
        log.assert_any_call("success", 0.25)
        log.assert_any_call("episode_length", 2)
        log.assert_any_call("episode", 4)

    def test_recorder_writes_only_successful_trajectories(self):
        recorder = Recorder.__new__(Recorder)
        recorder.work_dir = self.ws.work_dir
        recorder.cfg = self.ws.cfg
        recorder.cfg.record_path = recorder.work_dir
        recorder.env, recorder.task_descriptions, recorder.init_states = make_envs()
        recorder.envs_till_idx = len(recorder.env)
        recorder.dataset, recorder.agent = self.ws.dataset, self.ws.agent
        recorder.dataset.sample_test.return_value = {"task_emb": np.ones(384)}
        recorder._global_step = 0
        recorder.play_seed = [9, 10]
        recorder.success_num_save_dict = {}
        recorder.record_action()
        with (recorder.work_dir / "A.pkl").open("rb") as f:
            success = pickle.load(f)
        self.assertEqual(len(success["actions"]), 1)
        self.assertEqual(success["actions"][0].shape, (1, 7))
        np.testing.assert_array_equal(success["observations"][0]["pixels"], 1)
        np.testing.assert_array_equal(success["states"][0], [1])
        with (recorder.work_dir / "B.pkl").open("rb") as f:
            self.assertEqual(pickle.load(f)["actions"], [])

    def test_fail_before_evaluation_if_states_missing_or_not_restored(self):
        self.ws.cfg.suite.num_eval_episodes = 3
        with self.assertRaisesRegex(ValueError, "initial states"):
            self.ws.eval()
        self.ws.cfg.suite.num_eval_episodes = 2
        with patch.object(Simulator, "set_init_state", lambda sim, state: sim.obs()):
            with self.assertRaisesRegex(RuntimeError, "restore"):
                self.ws.eval()
        self.ws.agent.act.assert_not_called()
