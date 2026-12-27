#!/usr/bin/env python3

import warnings
import os

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import copy
import hydra
import torch
import cv2
import numpy as np

import utils
from logger import Logger
from replay_buffer import make_expert_replay_loader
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

        # load data
        dataset_iterable = hydra.utils.call(self.cfg.expert_dataset)
        self.expert_replay_loader = make_expert_replay_loader(
            dataset_iterable, self.cfg.batch_size
        )
        self.expert_replay_iter = iter(self.expert_replay_loader)
        self.stats = self.expert_replay_loader.dataset.stats

        # create logger
        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        # create envs
        self.cfg.suite.task_make_fn.max_episode_len = (
            self.expert_replay_loader.dataset._max_episode_len
        )
        self.cfg.suite.task_make_fn.max_state_dim = (
            self.expert_replay_loader.dataset._max_state_dim
        )
        if self.cfg.suite.name == "dmc":
            self.cfg.suite.task_make_fn.max_action_dim = (
                self.expert_replay_loader.dataset._max_action_dim
            )
        envs = hydra.utils.call(self.cfg.suite.task_make_fn)
        self.env, self.task_descriptions = envs[:2]
        self.init_states = envs[2] if cfg.benchmarking else None

        # create agent
        self.agent = make_agent(
            self.env[0].observation_spec(), self.env[0].action_spec(), cfg
        )
        # create ema agent
        self.use_ema = self.cfg.use_ema
        if self.use_ema:
            print(f"Training EMA model with decay {cfg.ema_decay}")
            model_keys = ["actor", "encoder"]
            if self.agent.obs_type == "pixels" and self.agent.use_proprio:
                model_keys += ["proprio_projector"] 
            
            if self.agent.use_language:
                model_keys += ["language_projector"]

            self.base_models = {k: getattr(self.agent, k) for k in model_keys}
            if self.agent.separate_encoders:
                encoders = self.base_models.pop("encoder")
                self.base_models.update({f"encoder_{k}": v for k, v in encoders.items()})
            self.ema_models = copy.deepcopy(self.base_models)
            for ema_model in self.ema_models.values():
                ema_model.requires_grad_(False)

        self.envs_till_idx = self.expert_replay_loader.dataset.envs_till_idx

        # Discretizer for BeT
        if repr(self.agent) != "mtact":
            if repr(self.agent) == "rt1" or self.cfg.agent.policy_head in [
                "bet",
                "vqbet",
            ]:
                self.agent.discretize(
                    self.expert_replay_loader.dataset.actions,
                    self.expert_replay_loader.dataset.preprocess,
                )

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None
        )

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def eval(self):
        self.agent.train(False)
        episode_rewards = []
        successes = []

        num_envs = self.envs_till_idx
        total_steps = 0

        for env_idx in range(num_envs):
            print(f"evaluating env {env_idx}")
            episode, total_reward = 0, 0
            eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)
            success = []

            while eval_until_episode(episode):
                if self.init_states is None:
                    time_step = self.env[env_idx].reset()
                else:
                    time_step = self.env[env_idx].reset(init_state=self.init_states[env_idx][episode])
                self.agent.buffer_reset()
                step = 0

                # prompt
                if self.cfg.prompt != None and self.cfg.prompt != "intermediate_goal":
                    prompt = self.expert_replay_loader.dataset.sample_test(env_idx)
                else:
                    prompt = None

                if episode == 0:
                    self.video_recorder.init(self.env[env_idx], enabled=True)

                # plot obs with cv2
                while not time_step.last():
                    if self.cfg.prompt == "intermediate_goal":
                        prompt = self.expert_replay_loader.dataset.sample_test(
                            env_idx, step
                        )
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = self.agent.act(
                            time_step.observation,
                            prompt,
                            self.stats,
                            step,
                            self.global_step,
                            eval_mode=True,
                        )
                    time_step = self.env[env_idx].step(action)
                    self.video_recorder.record(self.env[env_idx])
                    total_reward += time_step.reward
                    step += 1

                total_steps += step
                episode += 1
                success.append(time_step.observation["goal_achieved"])
            self.video_recorder.save(f"{self.global_step}_env{env_idx}.mp4")
            episode_rewards.append(total_reward / episode)
            successes.append(np.mean(success))

        for _ in range(len(self.env) - num_envs):
            episode_rewards.append(0)
            successes.append(0)

        with self.logger.log_and_dump_ctx(self.global_step, ty="eval") as log:
            for env_idx, reward in enumerate(episode_rewards):
                log(f"episode_reward_env{env_idx}", reward)
                log(f"success_env{env_idx}", successes[env_idx])
            log("episode_reward", np.mean(episode_rewards[:num_envs]))
            log("success", np.mean(successes))
            log("episode_length", total_steps * self.cfg.suite.action_repeat / (num_envs * episode))
            log("episode", self.global_episode)
            log("step", self.global_step)
        result_dict = {
            "success": np.mean(successes),
            # "episode_length": step * self.cfg.suite.action_repeat / episode,
            # "episode": self.global_episode,
            # "step": self.global_step
        }    
        with open(f"{self.work_dir}/results_{self.global_step}.txt", "w") as file:
            for key, value in result_dict.items():
                file.write(f"{key}: {value}\n")

        self.agent.train(True)

    def train(self):
        # predicates
        train_until_step = utils.Until(self.cfg.suite.num_train_steps, 1)
        log_every_step = utils.Every(self.cfg.suite.log_every_steps, 1)
        eval_every_step = utils.Every(self.cfg.suite.eval_every_steps, 1)
        save_every_step = utils.Every(self.cfg.suite.save_every_steps, 1)

        metrics = None
        while train_until_step(self.global_step):
            # try to evaluate
            if (
                self.cfg.eval
                and eval_every_step(self.global_step)
                and self.global_step > 0
            ):
                self.logger.log(
                    "eval_total_time", self.timer.total_time(), self.global_frame
                )
                self.eval()

            # update
            metrics = self.agent.update(self.expert_replay_iter, self.global_step)
            # ema update
            if self.use_ema:
                for key, model in self.base_models.items():
                    utils.ema_update(self.ema_models[key], model, decay=self.cfg.ema_decay)

            self.logger.log_metrics(metrics, self.global_frame, ty="train")

            # log
            if log_every_step(self.global_step):
                elapsed_time, total_time = self.timer.reset()
                with self.logger.log_and_dump_ctx(self.global_frame, ty="train") as log:
                    log("total_time", total_time)
                    log("actor_loss", metrics["actor_loss"])
                    log("step", self.global_step)

            # save snapshot
            if save_every_step(self.global_step):
                if self.use_ema:
                    self.save_ema_snapshot()
                self.save_snapshot()


            self._global_step += 1

    def save_snapshot(self):
        snapshot_dir = self.work_dir / "snapshot"
        snapshot_dir.mkdir(exist_ok=True)
        snapshot = snapshot_dir / f"{self.global_step}.pt"
        self.agent.clear_buffers()
        keys_to_save = ["timer", "_global_step", "_global_episode", "stats"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        payload.update(self.agent.save_snapshot())
        with snapshot.open("wb") as f:
            torch.save(payload, f)

        self.agent.buffer_reset()

    def save_ema_snapshot(self):
        snapshot_dir = self.work_dir / "ema_snapshot"
        snapshot_dir.mkdir(exist_ok=True)
        snapshot = snapshot_dir / f"{self.global_step}.pt"
        payload = {key: model.state_dict() for key, model in self.ema_models.items()}
        with snapshot.open("wb") as f:
            torch.save(payload, f)


    def load_snapshot(self, snapshots):
        payload = utils.load_policy_snapshot(snapshots["bc"], self.device)
        if "vqvae" in snapshots:
            payload["vqvae"] = utils.load_policy_snapshot(snapshots["vqvae"], self.device)
        self.agent.load_snapshot(payload, eval=False)
        if self.use_ema:
            for key, model in self.base_models.items():
                self.ema_models[key].load_state_dict(model.state_dict())


@hydra.main(config_path="cfgs", config_name="config")
def main(cfg):
    workspace = WorkspaceIL(cfg)
    try:
        if cfg.load_bc:
            bc_snapshot = Path(hydra.utils.to_absolute_path(cfg.bc_weight))
            if not bc_snapshot.is_file():
                raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
            print(f"loading bc weight: {bc_snapshot}")
            workspace.load_snapshot({"bc": bc_snapshot})
        workspace.train()
    finally:
        for env in workspace.env:
            env.close()


if __name__ == "__main__":
    main()
