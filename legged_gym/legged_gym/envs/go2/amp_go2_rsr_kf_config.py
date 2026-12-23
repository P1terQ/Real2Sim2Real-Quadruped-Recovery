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
import glob

from legged_gym.envs.recovery.legged_robot_amp_config import LeggedRobotAmpCfg, LeggedRobotAmpCfgPPO

from legged_gym import LEGGED_GYM_ROOT_DIR

MOTION_FILES = sorted(glob.glob(f"{LEGGED_GYM_ROOT_DIR}/../datasets/dataset_post/*.txt"))


class Go2AMPRSRKFCfg(LeggedRobotAmpCfg):
    class env(LeggedRobotAmpCfg.env):
        num_envs = 1024
        previous_frames_only = True

        num_proprioception = 42
        num_privileged_scan = 187
        num_observations = num_proprioception + num_privileged_scan
        history_len = 10

        reference_state_initialization = False

        amp_motion_files = MOTION_FILES
        episode_length_s = 5

        episode_threshold = 50

    class init_state(LeggedRobotAmpCfg.init_state):
        pos = [0.0, 0.0, 0.0]
        default_joint_angles = {
            "FL_hip_joint": 0.1,
            "RL_hip_joint": 0.1,
            "FR_hip_joint": -0.1,
            "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0,
            "FR_thigh_joint": 0.8,
            "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        }

    class control(LeggedRobotAmpCfg.control):
        control_type = "P"
        stiffness = {"joint": 40.0}
        damping = {"joint": 1.0}

        action_scale = 0.25

        decimation = 4

    class terrain(LeggedRobotAmpCfg.terrain):
        mesh_type = "trimesh"

        measure_heights = True

        curriculum = True
        selected = False

        fixed_difficulty = None

        terrain_proportions = [0.0, 0.25, 0.0, 0.25, 0.0, 0.50]
        row_difficulties = [0.1, 0.2, 0.3, 0.4, 0.5]
        num_rows = len(row_difficulties)
        updates_per_level = 1000
        sample_unlocked_rows = True

        num_cols = 20
        max_init_terrain_level = 0
        terrain_length = 6.0
        terrain_width = 6.0
        border_size = 5.0

    class asset(LeggedRobotAmpCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2_real_fix.urdf"

        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf", "base"]
        terminate_after_contacts_on = []
        self_collisions = 1

    class domain_rand(LeggedRobotAmpCfg.domain_rand):
        push_robots = False
        randomize_friction = True
        friction_range = [0.6, 2.0]
        randomize_base_mass = True
        added_mass_range = [-1.0, 3.0]
        randomize_gains = True
        stiffness_multiplier_range = [0.9, 1.1]
        damping_multiplier_range = [0.9, 1.1]
        randomize_motor_strength = True
        motor_strength_range = [0.9, 1.1]
        randomize_action_delay = True
        action_delay_range = [0, 5]

    class noise(LeggedRobotAmpCfg.noise):
        add_noise = False

    class rewards(LeggedRobotAmpCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.33

        class scales:
            foot_contact = 1.5 / 3
            base_upright = 3.0
            base_height = -50.0

            stand_still_dof = 5.0
            stand_still_hip = 4.0
            stand_still_height = 10.0

            roll_pitch = -5.0
            dof_acc = -1e-6
            action_rate = -0.02
            joint_power = -2e-3
            ang_vel_xyz = -0.5 / 3


class Go2AMPRSRKFCfgPPO(LeggedRobotAmpCfgPPO):
    seed = 5
    runner_class_name = "AMPOnPolicyRunnerRSRKF"

    class algorithm(LeggedRobotAmpCfgPPO.algorithm):
        learning_rate = 5.0e-4

        entropy_coef = 0.01
        amp_replay_buffer_size = 1000000
        num_learning_epochs = 5
        num_mini_batches = 4

        dagger_update_freq = 20
        priv_reg_coef_schedual = [0, 0.1, 2000, 3000]

    class policy(LeggedRobotAmpCfgPPO.policy):
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [512, 256, 128]
        privileged_encoder_dims = [128, 64, 32]
        causal_tcn = True

    class runner(LeggedRobotAmpCfgPPO.runner):
        run_name = ""
        experiment_name = "Go2_amp_recovery_rsr_kf_paper"
        algorithm_class_name = "AMPPORSRKF"
        policy_class_name = "ActorCriticRSRKF"

        max_iterations = 5000
        save_interval = 500

        amp_reward_coef = 0.2
        amp_motion_files = MOTION_FILES
        amp_num_preload_transitions = 2000000
        amp_task_reward_lerp = 0.5
        amp_discr_hidden_dims = [1024, 512]
        min_normalized_std = [0.05, 0.02, 0.05] * 4
