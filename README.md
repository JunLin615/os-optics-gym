# OS Optics Gym

A planned training environment for optical design agents in the
[OS Optics](https://github.com/JunLin615/os-optics) ecosystem. Agents will work
on native Projects and learn from the same engineering measurements used by
[OS Optics Arena](https://github.com/JunLin615/os-optics-arena).

**Planning only.** Arena builds and operates the ladder first. This repository
currently holds the charter, handoff criteria and dependency policy. There is
no training runtime, package release or live connection to Arena.

## Start here

- [Constitution](CONSTITUTION.md) defines the boundary between training and judging.
- [Roadmap](ROADMAP.md) lists the work available now and the Arena prerequisite.
- [Arena handoff](docs/arena-handoff.md) maps the planning evidence to Gym decisions
  and lists what an independent reviewer must still verify.
- [Integration lock](integration.lock.json) records the dependency state.
- [Agent instructions](AGENTS.md) describe continuous implementation and review.
- [Contributing](CONTRIBUTING.md) explains how to propose a change.

Run the offline foundation check with Python 3.12.

```sh
python tools/check.py
```

[MIT License](LICENSE)
