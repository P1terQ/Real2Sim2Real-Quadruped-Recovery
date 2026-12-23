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

import os
import json

import isaacgym  # noqa: F401
import legged_gym.envs  # noqa: F401
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


SNAPSHOT_FILES = {
    "go2_amp_recovery_rsr_kf": [
        "legged_gym/envs/recovery/legged_robot_rec_rsr.py",
        "legged_gym/envs/go2/amp_go2_rsr_kf_config.py",
    ]
}


def save_run_metadata(log_dir, task_name, env_cfg, train_cfg):
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, "env_cfg.json"), "w") as fp:
        json.dump(class_to_dict(env_cfg), fp, indent=2)
    with open(os.path.join(log_dir, "train_cfg.json"), "w") as fp:
        json.dump(class_to_dict(train_cfg), fp, indent=2)

    for rel_path in SNAPSHOT_FILES.get(task_name, []):
        src = os.path.join(LEGGED_GYM_ROOT_DIR, rel_path)
        dst = os.path.join(log_dir, os.path.basename(rel_path))
        with open(src, encoding="utf-8") as src_file, open(dst, "w", encoding="utf-8") as dst_file:
            dst_file.write(src_file.read())


def train(args):
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        env_cfg=env_cfg,
        save_cfg=True,
    )
    save_run_metadata(ppo_runner.log_dir, args.task, env_cfg, train_cfg)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    args = get_args()
    train(args)
