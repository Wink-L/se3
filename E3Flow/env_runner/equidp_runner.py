import torch
import os
import numpy as np
import hydra
from pathlib import Path
from collections import deque

import yaml
from datetime import datetime
import importlib
import dill
from argparse import ArgumentParser
from E3Flow.common.pytorch_util import dict_apply
from E3Flow.policy.base_image_policy import BaseImagePolicy
from E3Flow.model.common.rotation_transformer import RotationTransformer

class EquiDPRunner:

    def __init__(
        self,
        output_dir,
        eval_episodes=20,
        max_steps=600,
        n_obs_steps=2,
        n_action_steps=8,
        fps=10,
        crf=22,
        tqdm_interval_sec=5.0,
        task_name=None,
    ):
        self.task_name = task_name
        self.eval_episodes = eval_episodes
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec

        self.obs = deque(maxlen=n_obs_steps + 1)
        self.env = None
        self.rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

    def stack_last_n_obs(self, all_obs, n_steps):
        assert len(all_obs) > 0
        all_obs = list(all_obs)
        if isinstance(all_obs[0], np.ndarray):
            result = np.zeros((n_steps, ) + all_obs[-1].shape, dtype=all_obs[-1].dtype)
            start_idx = -min(n_steps, len(all_obs))
            result[start_idx:] = np.array(all_obs[start_idx:])
            if n_steps > len(all_obs):
                # pad
                result[:start_idx] = result[start_idx]
        elif isinstance(all_obs[0], torch.Tensor):
            result = torch.zeros((n_steps, ) + all_obs[-1].shape, dtype=all_obs[-1].dtype)
            start_idx = -min(n_steps, len(all_obs))
            result[start_idx:] = torch.stack(all_obs[start_idx:])
            if n_steps > len(all_obs):
                # pad
                result[:start_idx] = result[start_idx]
        else:
            raise RuntimeError(f"Unsupported obs type {type(all_obs[0])}")
        return result

    def reset_obs(self):
        self.obs.clear()

    def update_obs(self, current_obs):
        self.obs.append(current_obs)

    def get_n_steps_obs(self):
        assert len(self.obs) > 0, "no observation is recorded, please update obs first"

        result = dict()
        for key in self.obs[0].keys():
            result[key] = self.stack_last_n_obs([obs[key] for obs in self.obs], self.n_obs_steps)

        return result

    def undo_transform_action(self, action):
        raw_shape = action.shape
        d_rot = action.shape[-1] - 4
        pos = action[...,:3]
        rot = action[...,3:3+d_rot]
        gripper = action[...,[-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([
            pos, rot, gripper
        ], axis=-1)
        return uaction

    def get_action(self, policy: BaseImagePolicy, observaton=None):
        device, dtype = policy.device, policy.dtype
        if observaton is not None:
            self.obs.append(observaton)  # update
        obs = self.get_n_steps_obs()

        # create obs dict
        np_obs_dict = dict(obs)
        # device transfer
        obs_dict = dict_apply(np_obs_dict, lambda x: torch.from_numpy(x).to(device=device))
        # run policy
        with torch.no_grad():
            obs_dict_input = {}  # flush unused keys
            obs_dict_input["agentview_image"] = obs_dict["agentview_image"].unsqueeze(0).permute(0, 1, 4, 2, 3) 
            # obs_dict_input['front_cam'] = obs_dict['front_cam'].unsqueeze(0)
            obs_dict_input["robot0_eye_in_hand_image"] = obs_dict["robot0_eye_in_hand_image"].unsqueeze(0).permute(0, 1, 4, 2, 3) 
            # obs_dict_input["right_cam"] = obs_dict["right_cam"].unsqueeze(0)
            obs_dict_input["robot0_eef_pos"] = obs_dict["robot0_eef_pos"].unsqueeze(0)
            # print('robot0_eef_pos:', obs_dict["robot0_eef_pos"])
            # print('robot0_eef_quat:', obs_dict["robot0_eef_quat"])
            # print('robot0_gripper_qpos:', obs_dict["robot0_gripper_qpos"])            
            obs_dict_input["robot0_eef_quat"] = obs_dict["robot0_eef_quat"].unsqueeze(0)
            obs_dict_input["robot0_gripper_qpos"] = obs_dict["robot0_gripper_qpos"].unsqueeze(0)
            action_dict = policy.predict_action(obs_dict_input)

        # device_transfer
        np_action_dict = dict_apply(action_dict, lambda x: x.detach().to("cpu").numpy())
        action = np_action_dict["action"].squeeze(0)
        # action = self.undo_transform_action(action)
        return action