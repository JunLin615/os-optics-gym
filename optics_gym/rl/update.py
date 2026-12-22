"""Verify eight training decisions, take one CPU A2C step and reload the actor."""

import argparse
from copy import deepcopy
from pathlib import Path

from stable_baselines3.common.policies import MultiInputActorCriticPolicy
import torch

from .. import checkpoint
from ..records import digest, require, sha256
from .environment import VERSION, Refinement
from .rollout import SEED, STEPS, TRAIN, checked_batch, parameters

SCHEMA = "gym.a2c-policy.v1"


def load_policy(path, *, expected_sha256):
    """Load for inference using the identity from a trusted update. No pickle loader."""
    record = checkpoint.read(Path(path))
    require(sha256(expected_sha256) and digest(record) == expected_sha256,
            "Unexpected policy identity")
    require(record["schema"] == SCHEMA and record["training"]["environment"]["version"] == VERSION,
            "Expected a CPU refinement policy")
    with torch.random.fork_rng(devices=[]), Refinement(TRAIN[0]) as spaces:
        policy = MultiInputActorCriticPolicy(spaces.observation_space, spaces.action_space,
                                             lambda _: 0., net_arch=[16])
        tensors = {k: torch.tensor(values, dtype=torch.float32)
                   for k, values in record["tensors"].items()}
        policy.load_state_dict(tensors, strict=True)
        policy.set_training_mode(False)
        values = {k: tensor.tolist() for k, tensor in policy.state_dict().items()}
        require(digest(values) == record["trained_sha256"], "Changed policy parameters")
        return policy


@torch.no_grad()
def _probabilities(policy, inputs):
    observations, _ = policy.obs_to_tensor(inputs)
    return policy.get_distribution(observations).distribution.probs.clone()


def _inputs(buffer):
    # SB3 flattens the buffer in place during training. Retain the original ordering here.
    return {name: array.reshape((-1, *array.shape[2:])).copy()
            for name, array in buffer.observations.items()}


def update(training, path, *, create, seed=SEED):
    """Always start from the seed. Existing files can only verify a fresh update."""
    with checked_batch(training, seed=seed) as model:
        require(model.device.type == "cpu" and model.num_timesteps == STEPS * len(TRAIN),
                "Unexpected training batch")
        inputs = _inputs(model.rollout_buffer)
        before = parameters(model)
        initial = _probabilities(model.policy, inputs)
        model.train()
        require(model._n_updates == 1, "Expected one A2C update")
        trained = parameters(model)
        model.policy.set_training_mode(False)
        final = _probabilities(model.policy, inputs)
        shift = float((initial - final).abs().sum(dim=1).mean() / 2)
        require(0 < shift <= 1 and all(trained[k] != before[k]
                                       for k in ("action_net.weight", "value_net.weight")),
                "Expected an actor and critic update")
        receipt = {"schema": SCHEMA, "training_sha256": digest(training),
                   "trainer_sha256": checkpoint._hash(Path(__file__)),
                   "training": deepcopy(training["header"]),
                   "decisions": model.num_timesteps, "updates": model._n_updates,
                   "mean_total_variation": shift, "trained_sha256": digest(trained)}
        artifact = receipt | {"tensors": trained}
        identity = digest(artifact)
        if create:
            checkpoint.save(Path(path), artifact)
        restored = load_policy(path, expected_sha256=identity)
        require(torch.equal(_probabilities(restored, inputs), final), "Reload changed action probabilities")
        return restored, receipt | {"artifact_sha256": identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="Training rollout to replay")
    parser.add_argument("--seed", type=int, default=SEED, help="Expected initial policy seed")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--save", type=Path, help="New policy file")
    output.add_argument("--replay", type=Path, help="Check a prior policy against a fresh update")
    args = parser.parse_args()
    try:
        _, result = update(checkpoint.read(args.training), args.save or args.replay,
                           create=args.save is not None, seed=args.seed)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print("Initial weights", result["training"]["policy"]["initial_sha256"])
    print("Trained weights", result["trained_sha256"])
    print("Updates", result["updates"], "decisions", result["decisions"],
          "mean TV", result["mean_total_variation"])
    print("Policy identity", result["artifact_sha256"])


if __name__ == "__main__":
    main()
