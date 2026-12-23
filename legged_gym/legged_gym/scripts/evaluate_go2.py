"""Evaluate trusted Go2 KF checkpoints with fixed terrain cells and paired initial conditions.

Run this from a shell where both editable release packages and Isaac Gym are available.
Set RSR_RUN to a training log folder. Set RSR_STEPS to comma-separated checkpoint IDs.
Run once per map seed with --seed, --headless and --num_envs (a multiple of 100).
"""

import csv
import os
from pathlib import Path

import isaacgym  # noqa: F401
import legged_gym.envs  # noqa: F401
import torch

from legged_gym.utils import get_args, task_registry, set_seed
from rsl_rl.modules import ActorCriticRSRKF

TERRAINS = ["smooth_slope", "rough_slope", "stairs_down", "stairs_up", "rough"]
TASK = "go2_amp_recovery_rsr_kf"


def create_scene(args):
    cfg, _ = task_registry.get_cfgs(TASK)
    cfg.env.num_envs = args.num_envs
    cfg.terrain.num_rows = 5
    cfg.terrain.num_cols = 20
    cfg.terrain.terrain_proportions = [0.2, 0.2, 0.2, 0.2, 0.0, 0.2]
    cfg.terrain.curriculum = True
    cfg.noise.add_noise = False
    for switch in (
        "randomize_friction",
        "randomize_base_mass",
        "randomize_gains",
        "randomize_motor_strength",
        "randomize_action_delay",
        "push_robots",
    ):
        setattr(cfg.domain_rand, switch, False)
    env, _ = task_registry.make_env(TASK, args=args, env_cfg=cfg)

    cfg.terrain.curriculum = False
    ids = torch.arange(env.num_envs, device=env.device)
    env.terrain_types[:] = ids % 20
    env.terrain_levels[:] = (ids // 20) % 5
    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    assert round(5.0 / env.dt) == 250 and int(env.max_episode_length) >= 250
    return env


def load_network(device):
    _, train_cfg = task_registry.get_cfgs(TASK)
    cfg = train_cfg.policy
    assert cfg.causal_tcn and cfg.actor_hidden_dims == [256, 128, 64]
    return (
        ActorCriticRSRKF(
            229,
            229,
            42,
            10,
            187,
            cfg.privileged_encoder_dims,
            12,
            actor_hidden_dims=cfg.actor_hidden_dims,
            critic_hidden_dims=cfg.critic_hidden_dims,
            activation=cfg.activation,
            causal_tcn=True,
        )
        .to(device)
        .eval()
    )


@torch.no_grad()
def rollout(env, net, seed, privileged):
    set_seed(seed + 10000)
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_idx(ids)
    env.actions.zero_()
    initial = torch.cat((env.root_states.clone(), env.dof_pos.clone()), dim=-1)
    actions = torch.zeros_like(env.actions)
    obs = env.get_observations()
    ever = torch.zeros_like(env.episode_length_buf, dtype=torch.bool)
    stable = torch.ones_like(ever)
    finite = torch.ones_like(ever)
    for i in range(250):
        if i >= 50:
            actions = net.act_inference(obs, env.get_proprioception_history(), privileged=privileged)
        obs, _, _, done, _, _, _ = env.step(actions)
        finite &= torch.isfinite(obs).all(1) & torch.isfinite(actions).all(1) & ~done.bool()
        if i >= 50:
            gravity_z = env.projected_gravity[:, 2]
            height = env._get_base_heights()
            success = (gravity_z < -0.9) & (height > 0.30)
            ever |= success
            if i >= 225:
                stable &= success
    assert finite.all() and (env.episode_length_buf == 250).all()
    assert torch.isfinite(height).all() and torch.isfinite(gravity_z).all()
    metrics = torch.stack([gravity_z, height, success.float(), ever.float(), stable.float()], dim=1)
    return initial, metrics.cpu().tolist()


def main():
    args = get_args()
    args.seed = args.seed if args.seed is not None else 101
    args.num_envs = args.num_envs or 1000
    assert args.num_envs % 100 == 0
    run = Path(os.environ.get("RSR_RUN", Path(__file__).resolve().parents[3] / "pretrained"))
    dest = Path(os.environ.get("RSR_OUT", "results"))
    dest.mkdir(parents=True, exist_ok=True)
    env = create_scene(args)
    net = load_network(env.device)
    initial = None
    for checkpoint in map(int, os.environ.get("RSR_STEPS", "5000").split(",")):
        data = torch.load(run / f"model_{checkpoint}.pt", map_location="cpu")
        net.load_state_dict(data["model_state_dict"], strict=True)
        completed = data.get("completed_updates", data["iter"])
        assert all(torch.isfinite(x).all() for x in net.state_dict().values())
        for mode in os.environ.get("RSR_MODES", "history,scan").split(","):
            assert mode in ("history", "scan")
            start, rows = rollout(env, net, args.seed, mode == "scan")
            if initial is None:
                initial = start.clone()
            torch.testing.assert_close(initial, start, rtol=0, atol=0)
            name = dest / f"eval_{args.seed}_{checkpoint}_{mode}.csv"
            with name.with_suffix(".tmp").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "seed",
                        "checkpoint",
                        "updates",
                        "input",
                        "trial",
                        "terrain",
                        "column",
                        "difficulty",
                        "gravity_z",
                        "base_height_m",
                        "success",
                        "ever",
                        "stable_0.5s",
                    ]
                )
                for i, (g, h, ok, ever, stable) in enumerate(rows):
                    writer.writerow(
                        [
                            args.seed,
                            checkpoint,
                            completed,
                            mode,
                            i,
                            TERRAINS[i % 20 // 4],
                            i % 20,
                            env.cfg.terrain.row_difficulties[i // 20 % 5],
                            g,
                            h,
                            int(ok),
                            int(ever),
                            int(stable),
                        ]
                    )
            name.with_suffix(".tmp").replace(name)
            print(f"{name.stem}  {100 * sum(r[2] for r in rows) / len(rows):.2f}%", flush=True)
            for terrain in TERRAINS:
                subset = [r[2] for i, r in enumerate(rows) if TERRAINS[i % 20 // 4] == terrain]
                print(f"  {terrain:<16} {100 * sum(subset) / len(subset):.2f}%")


if __name__ == "__main__":
    main()
