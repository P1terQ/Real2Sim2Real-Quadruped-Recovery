<h1 align="center">Real-to-Sim-to-Real Recovery</h1>

<p align="center">
  <strong>Real-to-Sim-to-Real: Learning Agile and Robust Recovery Skills with Terrain Imagination via Adversarial Imitation</strong><br>
  Tangyu Qian<sup>†</sup>, Huayang Yin<sup>†</sup>, and Zhen Kan<br>
  <sup>†</sup> Equal contribution · IEEE Robotics and Automation Letters (RA-L), 2026
</p>

<p align="center">
  <a href="https://rsr-recovery.github.io/"><strong>Project Page</strong></a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.1109/LRA.2026.3703264"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="#framework"><strong>Framework</strong></a> &nbsp;·&nbsp;
  <a href="pretrained/model_5000.pt"><strong>Pretrained Model</strong></a>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=LW09t8qJNVk"><img src="assets/pipes.gif" width="49%" alt="Unitree Go2 rolls over and stands up on a pile of pipes"></a>
  <a href="https://www.youtube.com/watch?v=Pse3_saaXpw"><img src="assets/stairs.gif" width="49%" alt="Unitree Go2 recovers on a staircase"></a>
  <br>
  Real-world recovery on pipes and stairs. Click either clip to watch the full demonstration.
</p>

## Framework

We collect recovery motions on a real Go2 and augment them in simulation. During training, a privileged encoder learns terrain features from height scans. At deployment, the policy estimates those features from the robot’s recent motion using only proprioception.

[![Figure 2. Real-to-sim demonstration augmentation, policy training with terrain imagination, and sim-to-real transfer](assets/framework.png)](assets/framework.png)

This release includes the Go2 training task, six processed motion clips, the custom PPO and AMP implementation, and pretrained weights for simulation.

## Installation

Use Linux and an NVIDIA GPU. Download [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) separately and set the path to the directory containing `python/setup.py`. Run the commands from the repository root.

```bash
conda create -n rsr python=3.8 -y
conda activate rsr
export ISAAC_GYM_PATH=/path/to/isaacgym
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy==1.23.5" "scipy==1.10.1" "tensorboard==2.12.0" ninja
python -m pip install -e "$ISAAC_GYM_PATH/python"
python -m pip install -e ./rsl_rl -e ./legged_gym
```

## Usage

Run the [pretrained policy](pretrained/model_5000.pt) in the Isaac Gym viewer. Add `--headless` to run without a display.

```bash
RSR_MODES=history python legged_gym/legged_gym/scripts/evaluate_go2.py --num_envs 100 --seed 101
```

Train from scratch with the [Go2 configuration](legged_gym/legged_gym/envs/go2/amp_go2_rsr_kf_config.py).

```bash
python legged_gym/legged_gym/scripts/train_recovery.py --task go2_amp_recovery_rsr_kf --headless
```

Checkpoints and TensorBoard logs are saved under `legged_gym/logs/Go2_amp_recovery_rsr_kf_paper/`.

<details>
<summary>TorchScript policy and export</summary>

The [TorchScript policy](pretrained/go2_kf_5000.pt) takes the current 42-value observation followed by ten previous frames in chronological order and returns 12 actions. See the [observation code](legged_gym/legged_gym/envs/recovery/legged_robot_rec_rsr.py) for scaling and ordering.

To export your own policy, replace `pretrained` with the run directory and `5000` with the checkpoint number.

```bash
python legged_gym/legged_gym/scripts/save_jit.py --load_run pretrained --checkpoint 5000
```

</details>

## Citation

```bibtex
@article{qian2026real2sim2real,
  title   = {Real-to-Sim-to-Real: Learning Agile and Robust Recovery Skills With Terrain Imagination via Adversarial Imitation},
  author  = {Qian, Tangyu and Yin, Huayang and Kan, Zhen},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  volume  = {11},
  number  = {8},
  pages   = {9128--9135},
  doi     = {10.1109/LRA.2026.3703264}
}
```

## License

Original code and demonstration data are released under the [BSD 3-Clause License](LICENSE). See [third-party notices](THIRD_PARTY.md) for the training libraries and robot assets.
