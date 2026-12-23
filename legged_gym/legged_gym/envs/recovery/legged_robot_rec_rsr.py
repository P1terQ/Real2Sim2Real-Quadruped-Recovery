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

import numpy as np


import torch
from torch import Tensor


from legged_gym.envs.recovery.legged_robot_rec import AMPRobotRecovery
from legged_gym.envs.go2.amp_go2_rsr_kf_config import Go2AMPRSRKFCfg


class AMPRobotRSR(AMPRobotRecovery):
    def __init__(self, cfg: Go2AMPRSRKFCfg, sim_params, physics_engine, sim_device, headless):
        super(AMPRobotRSR, self).__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def _init_buffers(self):
        super()._init_buffers()
        self.training_iteration = 0
        self.proprioception_history_buf = torch.zeros(
            self.num_envs,
            self.cfg.env.history_len,
            self.cfg.env.num_proprioception,
            device=self.device,
            dtype=torch.float,
        )

    def reset_idx(self, env_ids: Tensor):
        super().reset_idx(env_ids)
        self.proprioception_history_buf[env_ids, :, :] = 0.0

    def compute_observations(self):
        proprioception_buf = torch.cat(
            (
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
            ),
            dim=-1,
        )

        if self.add_noise:
            proprioception_buf += (2 * torch.rand_like(proprioception_buf) - 1) * self.noise_scale_vec[
                : self.cfg.env.num_proprioception
            ]

        if self.cfg.terrain.measure_heights:
            heights = (
                torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.0)
                * self.obs_scales.height_measurements
            )
            self.obs_buf = torch.cat((proprioception_buf, heights), dim=-1)
        else:
            self.obs_buf = proprioception_buf

        history_frame = getattr(self, "previous_frame", proprioception_buf)
        self.previous_frame = proprioception_buf
        self.proprioception_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([proprioception_buf] * self.cfg.env.history_len, dim=1),
            torch.cat([self.proprioception_history_buf[:, 1:], history_frame.unsqueeze(1)], dim=1),
        )

    def get_key_terrain_features(self):
        heights_average = torch.mean(self.measured_heights, dim=1)
        heights_var = torch.var(self.measured_heights, dim=1, unbiased=True)

        grid = self.measured_heights.reshape(self.num_envs, len(self.cfg.terrain.measured_points_x), -1)
        roughness = (grid[:, :, 2:] - 2 * grid[:, :, 1:-1] + grid[:, :, :-2]).abs().mean(dim=(1, 2))
        sorted_idx = torch.argsort(self.height_point_x, dim=1)
        z_sorted = torch.gather(self.measured_heights, dim=1, index=sorted_idx)

        z_diff = z_sorted[:, 1:] - z_sorted[:, :-1]
        z_diff_std = torch.std(z_diff, dim=1, unbiased=True)

        return torch.stack([heights_average, heights_var, roughness, z_diff_std], dim=1)

    def get_proprioception_history(self):
        return self.proprioception_history_buf

    def _get_env_origins(self):
        """Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
        Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)

            max_init_level = self.cfg.terrain.max_init_terrain_level

            if not self.cfg.terrain.curriculum:
                max_init_level = self.cfg.terrain.num_rows - 1

            self.terrain_levels = torch.randint(0, max_init_level + 1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(
                torch.arange(self.num_envs, device=self.device),
                (self.num_envs / self.cfg.terrain.num_cols),
                rounding_mode="floor",
            ).to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows

            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)

            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]
            self.env_origins[:, 2] = 0.0

    def _update_terrain_curriculum(self, env_ids):
        """Move resetting environments to the row for the current training update.

        Args:
            env_ids (List[int]): ids of environments being reset
        """

        if not self.init_done:
            return

        level = min(self.training_iteration // self.cfg.terrain.updates_per_level, self.max_terrain_level - 1)
        if level > 0 and self.cfg.terrain.sample_unlocked_rows:
            level = torch.randint(level + 1, (len(env_ids),), device=self.device)
        self.terrain_levels[env_ids] = level

        self.env_origins[env_ids] = self.terrain_origins[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]
        ]
