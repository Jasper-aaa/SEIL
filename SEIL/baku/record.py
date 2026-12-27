#!/usr/bin/env python3

import warnings
import os

import pickle
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path

import hydra
import torch
import numpy as np

import utils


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
    
        self.dataset = hydra.utils.call(self.cfg.expert_dataset)
        # create envs
        self.cfg.suite.task_make_fn.max_episode_len = (
            self.dataset._max_episode_len
        )
        self.cfg.suite.task_make_fn.max_state_dim = (
            self.dataset._max_state_dim
        )
        if self.cfg.suite.name == "dmc":
            self.cfg.suite.task_make_fn.max_action_dim = (
                self.dataset._max_action_dim
            )
        if self.cfg.suite.task_make_fn.benchmarking:
            self.env, self.task_descriptions,self.init_states = hydra.utils.call(self.cfg.suite.task_make_fn) 
        else:
            self.env, self.task_descriptions = hydra.utils.call(self.cfg.suite.task_make_fn)
            self.init_states = None
        # create agent
        self.agent = make_agent(
            self.env[0].observation_spec(), self.env[0].action_spec(), cfg
        )

        self.envs_till_idx = len(self.env)
        self._global_step = 0
        self._global_episode = 0

        count = self.cfg.suite.num_eval_episodes
        if cfg.env_aug:
            rng = np.random.default_rng(int(cfg.record_seed))
            self.play_seed = rng.integers(0, 2**32, size=count).tolist()
        else:
            self.play_seed = list(range(100, 100 + count))
        self.success_num_save_dict = {}
        Path(cfg.record_path).mkdir(parents=True, exist_ok=True)

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def record_action(self):
        self.agent.train(False)
        total_success = 0
        for env_idx in range(self.envs_till_idx):
            # save per environment 
            data= {}
            data['task_emb'] = np.zeros(384) 
            data['observations'] = []
            data['actions'] = []
            data['states'] = []
            print(f"recording env {env_idx}")
            episode = 0
            eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)

            success_save = 0
            while eval_until_episode(episode):
                seed = self.play_seed[episode]
                utils.set_seed_everywhere(seed)
                self.env[env_idx].seed(seed)
                if self.init_states is None:
                    time_step = self.env[env_idx].reset()
                else:
                    time_step = self.env[env_idx].reset(init_state=self.init_states[env_idx][episode])

                if "libero" in self.cfg.suite.name:
                    state = self.env[env_idx].get_sim_state()

                elif self.cfg.suite.name == "metaworld":
                    state = []

                self.agent.buffer_reset()
                step = 0
                # save_per_episode 
                
                obs_save = {}
                obs_save['pixels']= [] 
                obs_save['pixels_egocentric'] = []
                obs_save['joint_states'] = []
                obs_save['eef_states'] = []
                obs_save['gripper_states'] = []
                actions = []
                
                # prompt
                if self.cfg.prompt != None and self.cfg.prompt != "intermediate_goal":
                    prompt = self.dataset.sample_test(env_idx)
                else:
                    prompt = None

                if episode == 0 and prompt is not None:
                    data['task_emb'] = prompt['task_emb']
                # plot obs with cv2
                while not time_step.last():
                    if self.cfg.prompt == "intermediate_goal":
                        prompt = self.dataset.sample_test(
                            env_idx, step
                        )
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = self.agent.act(
                            time_step.observation,
                            prompt,
                            self.dataset.stats,
                            step,
                            self.global_step,
                            eval_mode=True,
                        )
                    # append if success
                    if "libero" in self.cfg.suite.name:
                        obs_save['pixels'].append(time_step.observation['pixels'].transpose(1,2,0).copy())
                        obs_save['pixels_egocentric'].append(time_step.observation['pixels_egocentric'].transpose(1,2,0).copy())
                        obs_save['joint_states'].append(time_step.observation['joint_states'])
                        obs_save['eef_states'].append(time_step.observation['eef_states'])
                        obs_save['gripper_states'].append(time_step.observation['gripper_states'])

                    elif self.cfg.suite.name == "metaworld":
                        obs_save['pixels'].append(time_step.observation['pixels'].transpose(1,2,0).copy())
                        state.append(time_step.observation['features'].copy())
                    actions.append(action)
                    time_step = self.env[env_idx].step(action)
                    step += 1

                    if self.cfg.suite.name == "calvin" and time_step.reward == 1:
                        self.agent.buffer_reset()
                assert len(actions) == len(obs_save['pixels'])

                if time_step.observation["goal_achieved"]:
                    for key,value in obs_save.items():
                        if len(obs_save[key]) == 0:
                            continue
                        obs_save[key] = np.stack(value,axis=0)
                    data['observations'].append(obs_save)
                    data['actions'].append(np.stack(actions,axis=0))
                    if isinstance(state,list):
                        assert len(state) > 0
                        state = np.stack(state,axis=0)
                    data['states'].append(state)
                    # data['']
                    success_save  += 1 
                    total_success += 1 
                episode += 1

            self.success_num_save_dict[self.task_descriptions[env_idx]] = success_save
            file_name = self.task_descriptions[env_idx] + '.pkl'
            save_data_path = os.path.join(self.cfg.record_path,file_name)
            with open(save_data_path,"wb") as f:
                pickle.dump(data,f)
            print("saving to",save_data_path)
        self.success_num_save_dict['total_success'] = total_success
        self.success_num_save_dict['play_list'] = self.play_seed
        with open(f"{self.work_dir}/save_result.txt", "w") as file:
            for key, value in self.success_num_save_dict.items():
                file.write(f"{key}: {value}\n")

    def load_snapshot(self, snapshots):
        payload = utils.load_policy_snapshot(snapshots["bc"], self.device)
        if "vqvae" in snapshots:
            payload["vqvae"] = utils.load_policy_snapshot(snapshots["vqvae"], self.device)
        self.agent.load_snapshot(payload, eval=True)


@hydra.main(config_path="cfgs", config_name="config_record")
def main(cfg):
    bc_snapshot = Path(hydra.utils.to_absolute_path(cfg.bc_weight))
    if not bc_snapshot.is_file():
        raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
    print(f"loading bc weight: {bc_snapshot}")
    cfg.record_path = hydra.utils.to_absolute_path(cfg.record_path)
    workspace = WorkspaceIL(cfg)
    try:
        workspace.load_snapshot({"bc": bc_snapshot})
        workspace.record_action()
    finally:
        for env in workspace.env:
            env.close()


if __name__ == "__main__":
    main()
