"""Collect one seeded A2C batch and check it offline before an update."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import random

import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback

from .. import checkpoint
from ..imaging.sources import search
from ..imaging.tasks import Spec
from ..records import canonical, digest, integer, require
from .adapter import training_batch
from .environment import CALLS, PERCENT, VERSION, WORK, Weights

TRAIN = (Spec("ramsden", "refine", 0), Spec("huygens", "refine", 1))
STEPS = 4
SEED = 17
SCHEMA = "gym.a2c-rollout.v1"


def parameters(model):
    """Numeric CPU tensors only, with exact float32 values preserved by JSON."""
    return {k: v.detach().cpu().tolist() for k, v in model.policy.state_dict().items()}


def _policy(env, seed):
    require(integer(seed, minimum=0) and seed < 2**32, "Expected a 32-bit policy seed")
    torch.set_num_threads(1)
    return A2C("MultiInputPolicy", env, policy_kwargs={"net_arch": [16]},
               n_steps=STEPS, seed=seed, device="cpu", verbose=0)


def _header(model, seed, weights):
    files = [Path(__file__).with_name(name + ".py") for name in ("adapter", "environment", "rollout")]
    files.append(checkpoint.ROOT / "tools/rl-requirements.txt")
    return {
        "schema": SCHEMA, "split": "train", "tasks": [asdict(t) for t in TRAIN],
        "sources": search("train")["matches"],
        "license": (checkpoint.ROOT / "LICENSE").read_text(encoding="utf-8"),
        "inputs": checkpoint.inputs(),
        "rl_sha256": {f.name: checkpoint._hash(f) for f in files},
        "versions": {p: version(p) for p in ("gymnasium", "stable-baselines3", "torch")},
        "environment": {"version": VERSION, "calls": CALLS, "work": WORK,
                        "percent": list(PERCENT), "weights": asdict(weights)},
        "policy": {"algorithm": "A2C", "class": type(model.policy).__name__, "device": "cpu",
                   "initial_sha256": digest(parameters(model)), "seed": seed,
                   "sampling": "categorical", "steps": model.n_steps, "gamma": model.gamma,
                   "gae_lambda": model.gae_lambda, "net_arch": model.policy.net_arch,
                   "activation": model.policy.activation_fn.__name__,
                   "optimizer": type(model.policy.optimizer).__name__,
                   "defaults": dict(model.policy.optimizer.defaults), "vf_coef": model.vf_coef,
                   "ent_coef": model.ent_coef, "max_grad_norm": model.max_grad_norm,
                   "normalize_advantage": model.normalize_advantage},
    }


def _arrays(values, *indices):
    return {k: a[indices].tolist() for k, a in values.items()}


class _Events(BaseCallback):
    """Separate terminal observations and raw rewards before SB3 timeout correction."""

    def _on_rollout_start(self):
        self.initial = deepcopy(self.training_env.reset_infos)
        self._prior = list(self.initial)
        self.transitions = []

    def _on_step(self):
        batch = []
        for lane, info in enumerate(deepcopy(self.locals["infos"])):
            cut = info.pop("TimeLimit.truncated")
            done = bool(self.locals["dones"][lane])
            after = (_arrays(info.pop("terminal_observation")) if done
                     else _arrays(self.locals["new_obs"], lane))
            reading = self._prior[lane]["reading"]
            parent = {k: reading[k] for k in ("kit_node", "project_sha256")}
            reset = deepcopy(self.training_env.reset_infos[lane]) if done else None
            batch.append({"parent": parent, "after": after, "info": info,
                          "terminated": done and not cut, "truncated": cut,
                          "reward": float(self.locals["rewards"][lane]), "reset": reset})
            self._prior[lane] = reset if done else info
        self.transitions.append(batch)
        return True

    def export(self, buffer):
        """Only input goes into the policy. Targets come from the populated SB3 buffer."""
        for i, batch in enumerate(self.transitions):
            for lane, transition in enumerate(batch):
                transition.update(
                    input=_arrays(buffer.observations, i, lane),
                    episode_start=bool(buffer.episode_starts[i, lane]),
                    action=int(buffer.actions[i, lane, 0]),
                    log_prob=float(buffer.log_probs[i, lane]),
                    value=float(buffer.values[i, lane]),
                    buffer_reward=float(buffer.rewards[i, lane]),
                    advantage=float(buffer.advantages[i, lane]),
                    target_return=float(buffer.returns[i, lane]),
                )
        return {"initial": self.initial, "steps": self.transitions}


def _collect(model, env, seed, weights):
    events = _Events()
    # Initialize the pinned on-policy collector exactly once, without calling learn/train.
    model._setup_learn(STEPS * env.num_envs, callback=events)
    header = _header(model, seed, weights)
    initial = env.env_method("brief")
    complete = model.collect_rollouts(env, events, model.rollout_buffer, STEPS)
    require(complete and model.rollout_buffer.full, "Missing rollout steps")
    return {"header": header, "briefs": initial, **events.export(model.rollout_buffer)}


@contextmanager
def _capture(seed, weights):
    # SB3 initialization seeds Python, NumPy and Torch. Keep effects local to this experiment.
    python, numpy = random.getstate(), np.random.get_state()
    threads = torch.get_num_threads()
    env = training_batch(TRAIN, weights=weights)
    try:
        with torch.random.fork_rng(devices=[]):
            model = _policy(env, seed)
            yield model, _collect(model, env, seed, weights)
    finally:
        env.close()
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_num_threads(threads)


def rollout(*, seed=SEED, weights=Weights()):
    """One on-policy batch with no parameter updates."""
    with _capture(seed, weights) as (_, record):
        return record


@contextmanager
def checked_batch(record, *, seed=SEED, weights=Weights()):
    """Expose the regenerated on-policy buffer only if every supplied field agrees."""
    require(type(record) is dict and type(record.get("header")) is dict, "Expected a rollout")
    header = record["header"]
    require(header.get("schema") == SCHEMA and header.get("split") == "train"
            and canonical(header.get("tasks")) == canonical([asdict(t) for t in TRAIN])
            and canonical(header.get("sources")) == canonical(search("train")["matches"]),
            "Expected the selected training tasks and sources")
    with _capture(seed, weights) as (model, fresh):
        require(canonical(record) == canonical(fresh), "Rollout changed")
        yield model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED, help="A2C initialization and sampling seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="New training file")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    try:
        if args.replay:
            record = checkpoint.read(args.replay)
            with checked_batch(record, seed=args.seed):
                pass
        else:
            record = rollout(seed=args.seed)
            if args.save:
                checkpoint.save(args.save, record)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print("Initial policy", record["header"]["policy"]["initial_sha256"])
    for i, task in enumerate(TRAIN):
        rows = [batch[i] for batch in record["steps"]]
        print(task.source, "actions", [s["action"] for s in rows],
              "submitted", sum(s["terminated"] for s in rows),
              "truncated", sum(s["truncated"] for s in rows))
    print("Training rollout", digest(record))


if __name__ == "__main__":
    main()
