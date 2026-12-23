"""Final-design feedback and a clipped, group-relative loss over sampled action tokens."""

from dataclasses import dataclass
import math

import torch

from ..hybrid.report import outcome, usage
from ..records import digest, require
from . import verify

CLIP = 0.2
WORK_PRICE = 0.1


def reward(record, *, work_price=WORK_PRICE):
    """Read a verified training conversation. Ignore transient scores and discarded lenses."""
    session = record["session"]
    require(session["split"] == "train", "Expected training evidence")
    require(type(work_price) in (int, float) and math.isfinite(work_price) and work_price >= 0,
            "Invalid price")
    messages = record["conversation"]["messages"]
    charges = usage(record)
    limits = session["limits"]
    cost = (work_price * charges["work"] / limits["work"]
            + 0.1 * charges["failed_calls"] / limits["calls"])
    if session["terminal"] != "submission":
        require(session["terminal"] in ("exhaustion", "unrecoverable_error"), "Incomplete attempt")
        return -1.0 - cost

    brief = messages[0]["content"]["brief"]
    reading = messages[-1]["content"]["result"]
    project = session["submitted"]
    require(reading["project_sha256"] == reading["evidence"]["project_sha256"] == digest(project),
            "Mismatched submission")
    result = outcome(brief, project, reading)
    failed = set(result["failed"])
    rms = result["worst_um"]
    if rms is None or "aperture" in failed:
        return -0.5 - cost
    target = brief["goals"]["max_rms_um"]
    assembly = not failed.intersection({"count", "spacer"})
    return float(result["meets"]) + 0.5 * assembly + 0.5 * target / (target + rms) - cost


def advantages(rewards):
    """Population standardization within a single brief, with a dead band for ties."""
    n = len(rewards)
    require(n >= 2 and all(math.isfinite(r) for r in rewards), "Invalid group rewards")
    mean = math.fsum(rewards) / n
    offsets = [r - mean for r in rewards]
    deviation = math.sqrt(math.fsum(x * x for x in offsets) / n)
    if deviation <= 1e-8:
        return [0.] * n
    return [x / deviation for x in offsets]


@dataclass(frozen=True)
class Choice:
    prefix: tuple[int, ...]
    allowed: tuple[int, ...]
    target: int
    old_logp: float


@dataclass(frozen=True)
class Batch:
    group_sha256: str
    policy: str
    paths: tuple[tuple[Choice, ...], ...]
    rewards: tuple[float, ...]
    work_price: float = WORK_PRICE


def _choices(attempt):
    for turn in attempt["decisions"]:
        for choice in turn["choices"]:
            i = choice["position"]
            yield Choice(tuple(turn["prompt"] + turn["tokens"][:i]), tuple(choice["allowed"]),
                         turn["tokens"][i], choice["logp"])


def prepare(saved, plan, directory, expected, *, work_price=WORK_PRICE):
    """Ingest only after exact regeneration. Copy no future actions or tool responses into prefixes."""
    return _batch(verify(saved, plan, directory, expected), work_price=work_price)


def _batch(group, *, work_price=WORK_PRICE):
    """Extract prefixes from the fresh group returned by exact regeneration."""
    attempts = group["attempts"]
    paths = tuple(tuple(_choices(a)) for a in attempts)
    require(all(paths), "Missing policy decisions")
    rewards = tuple(reward(a["record"], work_price=work_price) for a in attempts)
    return Batch(digest(group), group["policy"], paths, rewards, work_price)


def log_probability(model, choice):
    """Differentiate the same next-token distribution used by the G11 menu sampler."""
    x = torch.tensor([choice.prefix])
    logits = model(x, use_cache=False, logits_to_keep=1).logits[0, -1]
    scores = logits[list(choice.allowed)].double()
    return torch.log_softmax(scores, dim=0)[choice.allowed.index(choice.target)]


def surrogate(current, previous, advantage):
    """Negative clipped surrogate for one trajectory. The behavior policy stays fixed."""
    require(current.ndim == 1 and current.numel() and current.shape == previous.shape,
            "Expected matching nonempty choice vectors")
    ratio = torch.exp(current - previous.detach())
    require(torch.isfinite(current).all().item() and torch.isfinite(previous).all().item()
            and torch.isfinite(ratio).all().item() and math.isfinite(advantage), "Nonfinite objective")
    bounded = ratio.clamp(1 - CLIP, 1 + CLIP)
    loss = -torch.minimum(ratio * advantage, bounded * advantage).mean()
    return loss, ratio.detach()


def objective(model, batch):
    """Give each trajectory equal weight, irrespective of the number of sampled choices."""
    weights = advantages(batch.rewards)
    terms, ratios = [], []
    for path, weight in zip(batch.paths, weights, strict=True):
        current = torch.stack([log_probability(model, c) for c in path])
        previous = torch.tensor([c.old_logp for c in path], dtype=torch.float64)
        term, ratio = surrogate(current, previous, weight)
        terms.append(term)
        ratios.append(ratio.tolist())
    loss = torch.stack(terms).mean()
    outside = sum(r < 1 - CLIP or r > 1 + CLIP for row in ratios for r in row)
    return loss, {"loss": loss.detach().item(), "advantages": weights, "ratios": ratios,
                  "outside": outside}
