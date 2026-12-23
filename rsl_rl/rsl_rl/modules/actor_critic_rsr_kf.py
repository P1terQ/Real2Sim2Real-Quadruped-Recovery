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


import torch
import torch.nn as nn
from torch.distributions import Normal


class CausalHistoryEncoder(nn.Module):
    """Encode ten past observations with left-only padding and temporal downsampling."""

    def __init__(self, activation_fn, input_size, tsteps, output_size):
        super().__init__()
        if tsteps != 10:
            raise ValueError("The paper TCN requires 10 history frames")
        self.tsteps = tsteps
        self.input_size = input_size
        self.encoder = nn.Sequential(nn.Linear(input_size, 30), activation_fn)
        self.temporal = nn.Sequential(
            nn.ConstantPad1d((4, 0), 0.0),
            nn.Conv1d(30, 30, kernel_size=3, dilation=2),
            activation_fn,
            nn.Conv1d(30, 20, kernel_size=4, stride=2),
            activation_fn,
            nn.ConstantPad1d((3, 0), 0.0),
            nn.Conv1d(20, 20, kernel_size=2, dilation=3),
            activation_fn,
            nn.Conv1d(20, 10, kernel_size=2, stride=2),
            activation_fn,
            nn.Flatten(),
        )
        self.linear_output = nn.Sequential(nn.Linear(20, output_size), activation_fn)

    def forward(self, obs):
        sequence = obs.reshape(obs.shape[0], self.tsteps, self.input_size)
        channels = self.encoder(sequence).transpose(1, 2)
        return self.linear_output(self.temporal(channels))


class ActorCriticRSRKF(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_proprioception,
        num_history_timesteps,
        num_privileged_scan,
        privileged_encoder_dims,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        fixed_std=False,
        causal_tcn=True,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super(ActorCriticRSRKF, self).__init__()

        activation = get_activation(activation)

        self.num_proprioception = num_proprioception
        self.num_history_timesteps = num_history_timesteps
        self.num_privileged_scan = num_privileged_scan
        privileged_encoder_output_dim = privileged_encoder_dims[-1]

        mlp_input_dim_a = num_actor_obs - num_privileged_scan + privileged_encoder_output_dim
        mlp_input_dim_c = num_critic_obs

        priv_encoder_layers = []
        priv_encoder_layers.append(nn.Linear(num_privileged_scan, privileged_encoder_dims[0]))
        priv_encoder_layers.append(activation)
        for layer_idx in range(len(privileged_encoder_dims) - 1):
            priv_encoder_layers.append(
                nn.Linear(privileged_encoder_dims[layer_idx], privileged_encoder_dims[layer_idx + 1])
            )
            priv_encoder_layers.append(activation)
        self.privileged_encoder = nn.Sequential(*priv_encoder_layers)
        print("privileged_encoder: ", self.privileged_encoder)

        self.causal_tcn = causal_tcn
        if not causal_tcn:
            raise ValueError("The Go2 KF policy requires a causal TCN")
        encoder = CausalHistoryEncoder
        self.proprioceptive_estimator = encoder(
            activation, num_proprioception, num_history_timesteps, privileged_encoder_output_dim
        )
        print("proprioceptive_estimator: ", self.proprioceptive_estimator)

        self.decoder = nn.Sequential(
            nn.Linear(privileged_encoder_output_dim, 64),
            activation,
            nn.Linear(64, 16),
            activation,
            nn.Linear(16, 4),
        )
        print("decoder: ", self.decoder)

        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for layer_idx in range(len(actor_hidden_dims)):
            if layer_idx == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_idx], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_idx], actor_hidden_dims[layer_idx + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_idx in range(len(critic_hidden_dims)):
            if layer_idx == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_idx], 1))
            else:
                critic_layers.append(
                    nn.Linear(critic_hidden_dims[layer_idx], critic_hidden_dims[layer_idx + 1])
                )
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        self.fixed_std = fixed_std
        std = init_noise_std * torch.ones(num_actions)
        self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
        self.distribution = None

        Normal.set_default_validate_args(False)

    @staticmethod
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self, observations, proprioception_history, privileged):
        if privileged:
            latent = self.infer_privileged_latent(observations)
        else:
            latent = self.infer_proprioceptive_latent(proprioception_history)

        actor_input = torch.cat([observations[:, : -self.num_privileged_scan], latent], dim=1)
        actions_mean = self.actor(actor_input)

        return actions_mean

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations, proprioception_history, privileged):
        if privileged:
            latent = self.infer_privileged_latent(observations)
        else:
            latent = self.infer_proprioceptive_latent(proprioception_history)

        actor_input = torch.cat([observations[:, : -self.num_privileged_scan], latent], dim=1)
        mean = self.actor(actor_input)

        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, observations, proprioception_history, privileged=True):
        self.update_distribution(observations, proprioception_history, privileged)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, proprioception_history, privileged=True):
        if privileged:
            latent = self.infer_privileged_latent(observations)
        else:
            latent = self.infer_proprioceptive_latent(proprioception_history)

        actor_input = torch.cat([observations[:, : -self.num_privileged_scan], latent], dim=1)
        actions_mean = self.actor(actor_input)

        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

    def infer_privileged_latent(self, observation):
        privileged_state = observation[:, -self.num_privileged_scan :]
        privileged_latent = self.privileged_encoder(privileged_state)
        return privileged_latent

    def infer_proprioceptive_latent(self, proprioception_history):
        proprioceptive_latent = self.proprioceptive_estimator(proprioception_history)
        return proprioceptive_latent


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
