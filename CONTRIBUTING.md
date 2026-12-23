# Contributing

Work from a branch off current `main`. Explain the user-visible outcome and
include the smallest example that verifies it. Run the following from the root
with Python 3.12 and Git. The initial checks need no network or credentials.

```sh
python tools/check.py
python -m unittest discover -s tests -v
python -m optics_gym
git diff --check
```

The foundation check validates the pending lock and the inline links in the
[G0 handoff](docs/arena-handoff.md). Keep required references outside
HTML comments, inline code and fenced examples. Run `python tools/check.py -v`
to see the cases tested in memory. Each new executable feature
must add its own behavior tests to CI. Keep test inputs redistributable,
deterministic and small. Never commit credentials or local run directories.

For imaging changes, also run the native behavior suite on the pinned
development inputs. Use `--offline` after caching the wheels.

```sh
uv run --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m unittest discover -s tests/native -v
```

The native suite includes a [simulation restart test](docs/simulation.md)
with a disposable process pool. Use `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` for bounded numerical work as in CI.

Run the [curriculum](docs/curriculum.md) and [hybrid design](docs/hybrid.md)
tests with the same optical dependencies. CI exercises each suite separately.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m unittest discover -s tests/curriculum -v
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python -m unittest discover -s tests/hybrid -v
```

For [RL changes](docs/rl.md) use the optional CPU pins, which include
the agent requirements. The initial run may download the wheels.
Include `--offline` for repeat checks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --no-build --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python -m unittest discover -s tests/rl -v
```

For [language training](docs/language.md), [group sampling](docs/groups.md),
[restart tests](docs/scaling.md) and
[comparison tests](docs/comparison-protocol.md),
cache the pinned CPU requirements first. Run with a single numerical thread as above.

```sh
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m unittest discover -s tests/language -v
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m unittest discover -s tests/groups -v
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m unittest discover -s tests/scaling -v
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m unittest discover -s tests/evaluation -v
```

Use the development PR template. Autonomous maintainers follow the
[isolated review procedure](AGENTS.md). Apply the
[merge criteria](AGENTS.md#what-blocks-a-merge) to distinguish demonstrated
defects from optional improvements. Outside contributors may submit a PR
without their own review agent. The maintainer handling the merge is responsible
for obtaining the review. New contributions use the [MIT License](LICENSE).
Preserve applicable copyright and permission notices.
