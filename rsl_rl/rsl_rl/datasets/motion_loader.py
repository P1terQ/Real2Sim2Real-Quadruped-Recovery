import json

import torch
import numpy as np


class AMPLoader:
    RP_DIM = 2
    OMEGA_DIM = 2
    JPOS_DIM = 12
    JVEL_DIM = 12

    def __init__(
        self,
        device,
        time_between_frames,
        preload_transitions=False,
        num_preload_transitions=1000000,
        motion_files=None,
    ):
        """Sample recovery transitions from hardware demonstrations.

        time_between_frames: Amount of time in seconds between transition.
        """
        self.device = device
        self.time_between_frames = time_between_frames

        self.trajectories_full = []
        self.trajectory_names = []
        self.trajectory_idxs = []
        self.trajectory_lens = []
        self.trajectory_weights = []
        self.trajectory_frame_durations = []
        self.trajectory_num_frames = []

        if not motion_files:
            raise ValueError("No AMP motion files. Check the datasets directory.")

        for i, motion_file in enumerate(motion_files):
            self.trajectory_names.append(motion_file.split(".")[0])
            with open(motion_file, "r") as f:
                motion_json = json.load(f)
                motion_data = np.array(motion_json["Frames"])

                if (
                    motion_data.ndim != 2
                    or motion_data.shape[1] != 28
                    or len(motion_data) < 2
                    or not np.isfinite(motion_data).all()
                ):
                    raise ValueError(f"{motion_file}: expected at least two finite 28-D frames")
                self.trajectories_full.append(
                    torch.tensor(motion_data[:, :], dtype=torch.float32, device=device)
                )
                self.trajectory_idxs.append(i)
                self.trajectory_weights.append(float(motion_json["MotionWeight"]))
                frame_duration = float(motion_json["FrameDuration"])
                self.trajectory_frame_durations.append(frame_duration)
                traj_len = (motion_data.shape[0] - 1) * frame_duration
                self.trajectory_lens.append(traj_len)
                self.trajectory_num_frames.append(float(motion_data.shape[0]))

            print(f"Loaded {traj_len}s. motion from {motion_file}.")

        self.trajectory_weights = np.array(self.trajectory_weights) / np.sum(self.trajectory_weights)
        self.trajectory_frame_durations = np.array(self.trajectory_frame_durations)
        self.trajectory_lens = np.array(self.trajectory_lens)
        self.trajectory_num_frames = np.array(self.trajectory_num_frames)

        self.preload_transitions = preload_transitions
        if self.preload_transitions:
            print(f"Preloading {num_preload_transitions} transitions")
            traj_idxs = self.weighted_traj_idx_sample_batch(num_preload_transitions)
            times = self.traj_time_sample_batch(traj_idxs)
            self.preloaded_s = self.get_full_frame_at_time_batch(traj_idxs, times)
            self.preloaded_s_next = self.get_full_frame_at_time_batch(
                traj_idxs, times + self.time_between_frames
            )
            print("Finished preloading")

        self.all_trajectories_full = torch.vstack(self.trajectories_full)

    def weighted_traj_idx_sample(self):
        """Get traj idx via weighted sampling."""
        return np.random.choice(self.trajectory_idxs, p=self.trajectory_weights)

    def weighted_traj_idx_sample_batch(self, size):
        """Batch sample traj idxs."""

        return np.random.choice(self.trajectory_idxs, size=size, p=self.trajectory_weights, replace=True)

    def traj_time_sample_batch(self, traj_idxs):
        """Sample random time for multiple trajectories."""
        subst = self.time_between_frames + self.trajectory_frame_durations[traj_idxs]

        time_samples = self.trajectory_lens[traj_idxs] * np.random.uniform(size=len(traj_idxs)) - subst
        return np.maximum(np.zeros_like(time_samples), time_samples)

    def slerp(self, val0, val1, blend):
        return (1.0 - blend) * val0 + blend * val1

    def get_trajectory(self, traj_idx):
        """Returns trajectory of AMP observations."""
        return self.trajectories_full[traj_idx]

    def get_full_frame_batch(self, size):
        indices = self.weighted_traj_idx_sample_batch(size)
        return self.get_full_frame_at_time_batch(indices, self.traj_time_sample_batch(indices))

    def get_full_frame_at_time_batch(self, traj_idxs, times):
        p = times / self.trajectory_lens[traj_idxs]
        n = self.trajectory_num_frames[traj_idxs]
        idx_low, idx_high = np.floor(p * n).astype(np.int32), np.ceil(p * n).astype(np.int32)

        all_frame_starts = torch.zeros(
            len(traj_idxs),
            AMPLoader.RP_DIM + AMPLoader.OMEGA_DIM + AMPLoader.JPOS_DIM + AMPLoader.JVEL_DIM,
            device=self.device,
        )
        all_frame_ends = torch.zeros(
            len(traj_idxs),
            AMPLoader.RP_DIM + AMPLoader.OMEGA_DIM + AMPLoader.JPOS_DIM + AMPLoader.JVEL_DIM,
            device=self.device,
        )

        for traj_idx in set(traj_idxs):
            trajectory = self.trajectories_full[traj_idx]
            traj_mask = traj_idxs == traj_idx
            all_frame_starts[traj_mask] = trajectory[idx_low[traj_mask]]
            all_frame_ends[traj_mask] = trajectory[idx_high[traj_mask]]

        blend = torch.tensor(p * n - idx_low, device=self.device, dtype=torch.float32).unsqueeze(-1)
        frame_blend = self.slerp(all_frame_starts, all_frame_ends, blend)

        return frame_blend

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        """Generates a batch of AMP transitions."""
        for _ in range(num_mini_batch):
            idxs = np.random.choice(self.preloaded_s.shape[0], size=mini_batch_size)
            s = self.preloaded_s[idxs, :]

            s_next = self.preloaded_s_next[idxs, :]

            yield s, s_next

    @property
    def observation_dim(self):
        """Size of AMP observations."""
        return self.trajectories_full[0].shape[1]

    @property
    def num_motions(self):
        return len(self.trajectory_names)

    @staticmethod
    def get_joint_pose_batch(poses):
        return poses[:, 4:16]

    @staticmethod
    def get_root_rot_batch(poses):
        return poses[:, 0 : AMPLoader.RP_DIM]

    @staticmethod
    def get_joint_vel_batch(poses):
        return poses[:, -AMPLoader.JVEL_DIM :]
