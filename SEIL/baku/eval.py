#!/usr/bin/env python3

import json
import os
import warnings
from pathlib import Path

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import hydra
import numpy as np
import torch

import utils
from logger import Logger
from video import VideoRecorder


warnings.filterwarnings("ignore", category=DeprecationWarning)
torch.backends.cudnn.benchmark = True


def make_agent(obs_spec, action_spec, cfg):
    obs_shape = {}
    for key in cfg.suite.pixel_keys:
        obs_shape[key] = obs_spec[key].shape
    if cfg.use_proprio:
        obs_shape[cfg.suite.proprio_key] = obs_spec[cfg.suite.proprio_key].shape
    obs_shape[cfg.suite.feature_key] = obs_spec[cfg.suite.feature_key].shape
    cfg.agent.obs_shape = obs_shape
    cfg.agent.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg.agent)


class WorkspaceIL:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")
        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.logger = Logger(self.work_dir, use_tb=cfg.use_tb)
        self.video_recorder = VideoRecorder(self.work_dir if cfg.save_video else None)

        # Evaluation only needs test prompts, never training minibatches.
        self.dataset = hydra.utils.call(cfg.expert_dataset)
        make_fn = cfg.suite.task_make_fn
        make_fn.max_episode_len = self.dataset._max_episode_len
        make_fn.max_state_dim = self.dataset._max_state_dim
        if cfg.suite.name == "dmc":
            make_fn.max_action_dim = self.dataset._max_action_dim
        if make_fn.get("benchmarking", False):
            self.env, self.task_descriptions, self.init_states = hydra.utils.call(make_fn)
        else:
            self.env, self.task_descriptions = hydra.utils.call(make_fn)
            self.init_states = None
        self.dataset.envs_till_idx = len(self.env)
        self.agent = make_agent(
            self.env[0].observation_spec(), self.env[0].action_spec(), cfg
        )

    def load_snapshot(self, snapshots):
        payload = utils.load_policy_snapshot(snapshots["bc"], self.device)
        if "vqvae" in snapshots:
            payload["vqvae"] = utils.load_policy_snapshot(snapshots["vqvae"], self.device)
        self.agent.load_snapshot(payload, eval=True)
        self.cfg.bc_weight = str(snapshots["bc"])

    def _rollout(self, env_idx, episode):
        env = self.env[env_idx]
        task = self.task_descriptions[env_idx]
        reset_seed = None
        if self.init_states is None:
            time_step = env.reset()
        else:
            # Some fixture placements are drawn during reset and are not part
            # of MuJoCo's flattened state. Reproduce them across policies too.
            reset_seed = (self.cfg.seed + episode) % (2**32)
            utils.set_seed_everywhere(reset_seed)
            env.seed(reset_seed)
            requested = np.asarray(self.init_states[env_idx][episode])
            time_step = env.reset(init_state=requested)

        actual = None
        if self.cfg.suite.name == "libero":
            actual = np.asarray(env.get_sim_state()).copy()
            if self.init_states is not None and (
                actual.shape != requested.shape or not np.allclose(actual, requested)
            ):
                raise RuntimeError(f"Failed to restore {task} initial state {episode}")

        self.agent.buffer_reset()
        prompt = None
        if self.cfg.prompt not in (None, "intermediate_goal"):
            prompt = self.dataset.sample_test(env_idx)
        if episode == 0:
            self.video_recorder.init(env)
        step, reward = 0, 0.0
        while not time_step.last():
            if self.cfg.prompt == "intermediate_goal":
                prompt = self.dataset.sample_test(env_idx, step)
            action = self.agent.act(
                time_step.observation, prompt, self.dataset.stats, step, 0, eval_mode=True
            )
            time_step = env.step(action)
            if episode == 0:
                self.video_recorder.record(env)
            reward += time_step.reward
            step += 1
            if self.cfg.suite.name == "calvin" and time_step.reward == 1:
                self.agent.buffer_reset()
        if episode == 0:
            self.video_recorder.save(f"0_env{env_idx}.mp4")
        return {
            "task": task,
            "seed": self.cfg.seed,
            "reset_seed": reset_seed,
            "episode": episode,
            "init_state_index": episode if self.init_states is not None else None,
            "actual_init_state": actual.tolist() if actual is not None else None,
            "checkpoint": str(self.cfg.bc_weight),
            "experiment_label": self.cfg.experiment_label,
            "success": bool(time_step.observation["goal_achieved"]),
            "length": getattr(env, "episode_steps", step * self.cfg.suite.action_repeat),
            "reward": float(reward),
        }

    @torch.no_grad()
    def eval(self):
        count = self.cfg.suite.num_eval_episodes
        if count <= 0:
            raise ValueError("num_eval_episodes must be positive")
        if self.init_states is not None:
            if len(self.init_states) != len(self.env):
                raise ValueError("Expected one benchmark state set per task")
            for name, states in zip(self.task_descriptions, self.init_states):
                if len(states) < count:
                    raise ValueError(f"{name} has {len(states)} initial states, need {count}")

        self.agent.train(False)
        episode_rewards, successes, lengths = [], [], []
        with (self.work_dir / "eval_episodes.jsonl").open("w") as f:
            for env_idx, task in enumerate(self.task_descriptions):
                rewards, success = [], []
                for episode in range(count):
                    result = self._rollout(env_idx, episode)
                    print(json.dumps(result), file=f, flush=True)
                    rewards.append(result["reward"])
                    success.append(result["success"])
                    lengths.append(result["length"])
                episode_rewards.append(np.mean(rewards))
                successes.append(np.mean(success))
                print(f"{task}: {sum(success)}/{count} successful")

        print("success", np.mean(successes))
        with self.logger.log_and_dump_ctx(sum(lengths), ty="eval") as log:
            for env_idx, reward in enumerate(episode_rewards):
                log(f"episode_reward_env{env_idx}", reward)
                log(f"success_env{env_idx}", successes[env_idx])
            log("episode_reward", np.mean(episode_rewards))
            log("success", np.mean(successes))
            log("episode_length", np.mean(lengths))
            log("episode", len(lengths))
            log("step", sum(lengths))


@hydra.main(config_path="cfgs", config_name="config_eval")
def main(cfg):
    bc_snapshot = Path(hydra.utils.to_absolute_path(cfg.bc_weight))
    if not bc_snapshot.is_file():
        raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
    print(f"loading bc weight: {bc_snapshot}")
    workspace = WorkspaceIL(cfg)
    try:
        workspace.load_snapshot({"bc": bc_snapshot})
        workspace.eval()
    finally:
        for env in workspace.env:
            env.close()


if __name__ == "__main__":
    main()
