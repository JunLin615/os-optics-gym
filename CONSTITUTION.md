# Gym constitution

## Mission

Teach agents to make better optical design decisions by working in OS Optics.
A training problem starts with an Arena brief and a native Project. An agent
can inspect measurements, compare structures, change a design, run OS tools,
recover from failures and deliver a reproducible result.

## Ownership

- Arena owns the challenge definitions, OSDES components and weights, eligibility,
  official evaluator and archived results. Gym consumes one immutable Arena
  release at a time. Never fork the judge or duplicate its physics.
- Gym owns environment transitions, training budgets, task variants, trajectories,
  training rewards and replay. Keep the official score, its evidence and any
  training-only feedback separately identifiable.
- Keep the OS Project as the design state and retain links to Kit design nodes
  when present. Preserve task, parent state, action, observation, resource usage,
  model and tool versions, terminal reason and evaluation identity. A final
  design alone does not document the actions that produced it.
- Use published MIT designs with the required notices. Mark derived examples
  and their lineage. Keep independent evaluation families separate from training
  variants. Exclude credentials, private sessions and unpublished competition
  data from training records.
- Support interchangeable agent clients. No dependency on a particular model,
  live provider, account, Harness checkout or Agent release is required for replay.

## Upgrade boundary

The [integration lock](integration.lock.json) remains pending until Arena has
operated the ladder and released a reproducible task and evaluation bundle.
Review candidate upgrades quarterly, after an Arena release. Carry the exact OS
runtime through that bundle. Do not resolve separate Engine, Kit, Lens, Agent
or Harness versions from their latest branches.

Each adoption PR pins the immutable Arena revision, artifact digest, inherited
runtime lock digest and fixture identities. Replay the old and new references,
describe score and observation differences and preserve the previous lock for
rollback. A new release never changes the meaning of an existing trajectory.
Keep upstream requests in this repository until the next integration review.
