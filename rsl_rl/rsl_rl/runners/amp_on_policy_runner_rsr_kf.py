# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import AMPPORSRKF
from rsl_rl.modules import ActorCriticRSRKF
from rsl_rl.env import VecEnv
from rsl_rl.algorithms.amp_discriminator import AMPDiscriminator
from rsl_rl.datasets.motion_loader import AMPLoader
from rsl_rl.utils.utils import Normalizer


class AMPOnPolicyRunnerRSRKF:
    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):

        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_obs

        actor_critic_class = {"ActorCriticRSRKF": ActorCriticRSRKF}[self.cfg["policy_class_name"]]
        actor_critic: ActorCriticRSRKF = actor_critic_class(
            num_actor_obs=self.env.num_obs,
            num_critic_obs=num_critic_obs,
            num_proprioception=self.env.cfg.env.num_proprioception,
            num_history_timesteps=self.env.cfg.env.history_len,
            num_privileged_scan=self.env.cfg.env.num_privileged_scan,
            privileged_encoder_dims=self.policy_cfg["privileged_encoder_dims"],
            num_actions=self.env.num_actions,
            actor_hidden_dims=self.policy_cfg["actor_hidden_dims"],
            critic_hidden_dims=self.policy_cfg["critic_hidden_dims"],
            activation=self.policy_cfg["activation"],
            causal_tcn=self.policy_cfg.get("causal_tcn", False),
        ).to(self.device)

        amp_data = AMPLoader(
            device,
            time_between_frames=self.env.dt,
            preload_transitions=True,
            num_preload_transitions=train_cfg["runner"]["amp_num_preload_transitions"],
            motion_files=self.cfg["amp_motion_files"],
        )

        amp_normalizer = Normalizer(amp_data.observation_dim)

        discriminator = AMPDiscriminator(
            input_dim=amp_data.observation_dim * 2,
            amp_reward_coef=train_cfg["runner"]["amp_reward_coef"],
            hidden_layer_sizes=train_cfg["runner"]["amp_discr_hidden_dims"],
            device=device,
            task_reward_lerp=train_cfg["runner"]["amp_task_reward_lerp"],
        ).to(self.device)

        alg_class = {"AMPPORSRKF": AMPPORSRKF}[self.cfg["algorithm_class_name"]]

        min_std = torch.tensor(self.cfg["min_normalized_std"], device=self.device) * (
            torch.abs(self.env.dof_pos_limits[:, 1] - self.env.dof_pos_limits[:, 0])
        )

        self.alg: AMPPORSRKF = alg_class(
            actor_critic,
            discriminator=discriminator,
            amp_data=amp_data,
            amp_normalizer=amp_normalizer,
            num_learning_epochs=self.alg_cfg["num_learning_epochs"],
            num_mini_batches=self.alg_cfg["num_mini_batches"],
            clip_param=self.alg_cfg["clip_param"],
            gamma=self.alg_cfg["gamma"],
            lam=self.alg_cfg["lam"],
            value_loss_coef=self.alg_cfg["value_loss_coef"],
            entropy_coef=self.alg_cfg["entropy_coef"],
            learning_rate=self.alg_cfg["learning_rate"],
            max_grad_norm=self.alg_cfg["max_grad_norm"],
            use_clipped_value_loss=self.alg_cfg["use_clipped_value_loss"],
            schedule=self.alg_cfg["schedule"],
            desired_kl=self.alg_cfg["desired_kl"],
            device=self.device,
            amp_replay_buffer_size=self.alg_cfg["amp_replay_buffer_size"],
            min_std=min_std,
            priv_reg_coef_schedual=self.alg_cfg["priv_reg_coef_schedual"],
        )

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.estimator_update_freq = self.alg_cfg["dagger_update_freq"]

        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [self.env.num_obs],
            [self.env.num_privileged_obs],
            [self.env.num_actions],
            self.env.cfg.env.history_len * self.env.cfg.env.num_proprioception,
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        _, _ = self.env.reset()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):

        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        self.alg.actor_critic.train()

        amp_obs = self.env.get_amp_observations()
        obs, critic_obs, amp_obs = obs.to(self.device), critic_obs.to(self.device), amp_obs.to(self.device)
        self.alg.discriminator.train()

        proprioception_history = self.env.get_proprioception_history().to(self.device)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        rewbuffer_task = deque(maxlen=100)
        rewbuffer_amp = deque(maxlen=100)

        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_reward_sum_task = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_reward_sum_amp = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        tot_iter = self.current_learning_iteration + num_learning_iterations

        cur_env_episode = self.env.get_cur_env_episode()
        actions = torch.zeros(self.env.num_envs, self.env.num_actions, device=self.device)

        for it in range(self.current_learning_iteration, tot_iter):
            self.env.training_iteration = it
            start = time.time()

            estimation_update = it % self.estimator_update_freq == 0

            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    rest_flag = cur_env_episode < self.env.cfg.env.episode_threshold
                    actions[rest_flag] = torch.zeros(
                        self.env.num_envs, self.env.num_actions, device=self.device
                    )[rest_flag]

                    actions[~rest_flag] = self.alg.act(
                        obs, critic_obs, amp_obs, proprioception_history, privileged=not estimation_update
                    )[~rest_flag]

                    rollout_history = proprioception_history
                    key_terrain_features = self.env.get_key_terrain_features().to(self.device)
                    obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = (
                        self.env.step(actions)
                    )

                    next_amp_obs = self.env.get_amp_observations()
                    proprioception_history = self.env.get_proprioception_history().to(self.device)

                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, critic_obs, next_amp_obs, rewards, dones = (
                        obs.to(self.device),
                        critic_obs.to(self.device),
                        next_amp_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )

                    next_amp_obs_with_term = torch.clone(next_amp_obs)
                    next_amp_obs_with_term[reset_env_ids] = terminal_amp_states

                    task_reward, amp_reward, total_reward = self.alg.discriminator.predict_amp_reward(
                        amp_obs, next_amp_obs_with_term, rewards, normalizer=self.alg.amp_normalizer
                    )

                    amp_obs = torch.clone(next_amp_obs)
                    self.alg.process_env_step(
                        total_reward,
                        dones,
                        infos,
                        next_amp_obs_with_term,
                        rollout_history.reshape(self.env.num_envs, -1),
                        key_terrain_features,
                    )

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        cur_reward_sum += total_reward
                        cur_reward_sum_task += task_reward
                        cur_reward_sum_amp += amp_reward
                        cur_episode_length += 1

                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        rewbuffer_task.extend(cur_reward_sum_task[new_ids][:, 0].cpu().numpy().tolist())
                        rewbuffer_amp.extend(cur_reward_sum_amp[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())

                        cur_reward_sum[new_ids] = 0
                        cur_reward_sum_task[new_ids] = 0
                        cur_reward_sum_amp[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                start = stop
                self.alg.compute_returns(critic_obs)

            (
                mean_value_loss,
                mean_surrogate_loss,
                mean_amp_loss,
                mean_grad_pen_loss,
                mean_policy_pred,
                mean_expert_pred,
                mean_estimation_loss,
                mean_entropy_loss,
                mean_total_loss,
                adaption_coef,
            ) = self.alg.update()

            if estimation_update:
                print("Updating proprioceptive estimator...")
                mean_hist_latent_loss, mean_decoder_loss = self.alg.update_estimator()

            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, "model_{}.pt".format(it)), iteration=it)
            ep_infos.clear()

        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, "model_{}.pt".format(self.current_learning_iteration)))

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar("Episode/" + key, value, locs["it"])
                ep_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs["collection_time"] + locs["learn_time"]))

        self.writer.add_scalar("Loss/critic_loss", locs["mean_value_loss"], locs["it"])
        self.writer.add_scalar("Loss/actor_loss", locs["mean_surrogate_loss"], locs["it"])
        self.writer.add_scalar("Loss/AMP_loss", locs["mean_amp_loss"], locs["it"])
        self.writer.add_scalar("Loss/AMP_grad_loss", locs["mean_grad_pen_loss"], locs["it"])
        self.writer.add_scalar("Loss/policy_d_loss", locs["mean_policy_pred"], locs["it"])
        self.writer.add_scalar("Loss/expert_d_loss", locs["mean_expert_pred"], locs["it"])
        self.writer.add_scalar("Loss/adaptation_coef", locs["adaption_coef"], locs["it"])
        self.writer.add_scalar("Loss/estimation_loss", locs["mean_estimation_loss"], locs["it"])

        if locs["estimation_update"]:
            self.writer.add_scalar("Loss/hist_latent_loss", locs["mean_hist_latent_loss"], locs["it"])
            self.writer.add_scalar("Loss/decoder_loss", locs["mean_decoder_loss"], locs["it"])

        self.writer.add_scalar("Loss/entropy_loss", locs["mean_entropy_loss"], locs["it"])
        self.writer.add_scalar("Loss/total_loss", locs["mean_total_loss"], locs["it"])

        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])

        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar(
                "Train/mean_reward_task", statistics.mean(locs["rewbuffer_task"]), locs["it"]
            )
            self.writer.add_scalar(
                "Train/mean_reward_amp", statistics.mean(locs["rewbuffer_amp"]), locs["it"]
            )
            self.writer.add_scalar(
                "Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"]
            )

        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "

        log_string = (
            f"""{"#" * width}\n"""
            f"""{str.center(width, " ")}\n\n"""
            f"""{"Computation:":>{pad}} {fps:.0f} steps/s (collection: {
                locs["collection_time"]:.3f}s, learning {locs["learn_time"]:.3f}s)\n"""
            f"""{"Mean action noise std:":>{pad}} {mean_std.item():.2f}\n"""
            f"""{"Mean reward:":>{pad}} {statistics.mean(locs["rewbuffer"]) if locs["rewbuffer"] else float("nan"):.2f}\n"""
            f"""{"Mean reward task:":>{pad}} {statistics.mean(locs["rewbuffer_task"]) if locs["rewbuffer_task"] else float("nan"):.2f}\n"""
            f"""{"Mean reward amp:":>{pad}} {statistics.mean(locs["rewbuffer_amp"]) if locs["rewbuffer_amp"] else float("nan"):.2f}\n"""
            f"""{"Mean episode length:":>{pad}} {statistics.mean(locs["lenbuffer"]) if locs["lenbuffer"] else float("nan"):.2f}\n"""
        )

        log_string += ep_string
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Total timesteps:":>{pad}} {self.tot_timesteps}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Total time:":>{pad}} {self.tot_time:.2f}s\n"""
            f"""{"ETA:":>{pad}} {
                self.tot_time / (locs["it"] + 1) * (locs["num_learning_iterations"] - locs["it"]):.1f}s\n"""
        )
        print(log_string)

    def save(self, path, infos=None, iteration=None):
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "history_optimizer": self.alg.hist_encoder_optimizer.state_dict(),
                "discriminator_state_dict": self.alg.discriminator.state_dict(),
                "amp_normalizer": self.alg.amp_normalizer,
                "iter": self.current_learning_iteration if iteration is None else iteration,
                "completed_updates": self.current_learning_iteration if iteration is None else iteration + 1,
                "infos": infos,
            },
            path,
        )

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        self.alg.amp_normalizer = loaded_dict["amp_normalizer"]
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            if "history_optimizer" in loaded_dict:
                self.alg.hist_encoder_optimizer.load_state_dict(loaded_dict["history_optimizer"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        self.current_learning_iteration = loaded_dict.get("completed_updates", loaded_dict["iter"])
        self.alg.counter = self.current_learning_iteration
        self.env.training_iteration = self.current_learning_iteration
        if hasattr(self.env.cfg.terrain, "updates_per_level") and self.env.cfg.terrain.curriculum:
            self.env.reset()
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    def get_proprioceptive_estimator(self, device=None):
        self.alg.actor_critic.proprioceptive_estimator.eval()
        if device is not None:
            self.alg.actor_critic.proprioceptive_estimator.to(device)
        return self.alg.actor_critic.proprioceptive_estimator

    def get_privileged_encoder(self, device=None):
        self.alg.actor_critic.privileged_encoder.eval()
        if device is not None:
            self.alg.actor_critic.privileged_encoder.to(device)
        return self.alg.actor_critic.privileged_encoder
