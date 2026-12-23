import argparse
import os

import torch
import torch.nn as nn

from rsl_rl.modules.actor_critic_rsr_kf import CausalHistoryEncoder


from legged_gym.checkpoints import checkpoint_path


class RSRPolicyExporter(nn.Module):
    def __init__(
        self,
        num_proprioception,
        num_history_timesteps,
        num_privileged_scan,
        num_actions,
        privileged_encoder_dims,
        actor_hidden_dims,
    ):
        super().__init__()
        activation = nn.ELU()
        privileged_encoder_output_dim = privileged_encoder_dims[-1]

        self.num_proprioception = num_proprioception
        encoder = CausalHistoryEncoder
        self.proprioceptive_estimator = encoder(
            activation,
            num_proprioception,
            num_history_timesteps,
            privileged_encoder_output_dim,
        )

        actor_input_dim = num_proprioception + privileged_encoder_output_dim
        actor_layers = [nn.Linear(actor_input_dim, actor_hidden_dims[0]), activation]
        for i in range(len(actor_hidden_dims)):
            if i == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

    def forward(self, observations):
        proprioception = observations[:, : self.num_proprioception]
        history = observations[:, self.num_proprioception :]
        latent = self.proprioceptive_estimator(history)
        return self.actor(torch.cat([proprioception, latent], dim=1))


def export_policy(args):
    device = torch.device("cpu")
    model_path = checkpoint_path(args.load_run, args.checkpoint)

    checkpoint = torch.load(model_path, map_location=device)
    policy = RSRPolicyExporter(
        num_proprioception=args.num_proprioception,
        num_history_timesteps=args.history_len,
        num_privileged_scan=args.num_privileged_scan,
        num_actions=args.num_actions,
        privileged_encoder_dims=args.privileged_encoder_dims,
        actor_hidden_dims=[256, 128, 64],
    ).to(device)

    weights = {
        k: v
        for k, v in checkpoint["model_state_dict"].items()
        if k.startswith(("actor.", "proprioceptive_estimator."))
    }
    policy.load_state_dict(weights, strict=True)
    policy.eval()

    output_dir = args.output_dir or os.path.join(args.load_run, "traced")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, args.output_name)

    example = torch.ones(1, args.num_proprioception * (args.history_len + 1), device=device)
    traced_policy = torch.jit.trace(policy, example)
    traced_policy.save(output_path)
    print(f"saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export an RSR checkpoint as a TorchScript policy.")
    parser.add_argument("--load_run", required=True, help="Directory containing model_*.pt checkpoints.")
    parser.add_argument(
        "--checkpoint", type=int, default=-1, help="Checkpoint number. -1 exports the latest."
    )
    parser.add_argument("--output_dir")
    parser.add_argument("--output_name", default="base_jit.pt")
    parser.add_argument("--num_proprioception", type=int, default=42)
    parser.add_argument("--history_len", type=int, default=10)
    parser.add_argument("--num_privileged_scan", type=int, default=187)
    parser.add_argument("--num_actions", type=int, default=12)
    parser.add_argument("--privileged_encoder_dims", type=int, nargs="+", default=[128, 64, 32])

    export_policy(parser.parse_args())


if __name__ == "__main__":
    main()
