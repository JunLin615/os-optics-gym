# Contributing

Work from a branch off current `main`. Explain the user-visible outcome and
include the smallest example that verifies it. Select from these examples from the root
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
benefits from focused behavior tests. Keep test inputs redistributable,
deterministic and small. Never commit credentials or local run directories.

For reproducible imaging checks, the native behavior suite can use the
recorded inputs. Use `--offline` after caching the wheels.

```sh
uv run --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m unittest discover -s tests/native -v
```

The native suite includes a [simulation restart test](docs/simulation.md)
with a disposable process pool. Use `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` for bounded numerical work as in CI.

Run the [curriculum](docs/curriculum.md) and [hybrid design](docs/hybrid.md)
tests with the same optical dependencies.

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

## CI policy and budget

Request a run in Actions by choosing a workflow and the branch to check. For example,
`gh workflow run ci.yml --ref my-branch` checks that ref once the workflow is available on
the default branch. The result is advisory. Use heavy suites for owner-requested inspections
and release qualification. Reuse relevant evidence and run focused examples locally as needed.

Select `full`, `optics`, `rl`, `language`. For example, add `-f suite=optics` to the dispatch command.

Use the full workflow for a reproducible sample. No push, pull request or schedule starts it.

[`tools/ci_suites.py`](tools/ci_suites.py) runs each test module in its own process, one per CPU.
It finds `test*.py` in each suite and its importable subpackages. A path such
as `native/test_radius` selects just that module. Keep modules independent
of each other and of wall time. To reproduce a job,
pass it the suite names, with the environment variables above.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python tools/ci_suites.py groups scaling
```

[Earlier CI measurements and selection rules](https://github.com/JunLin615/os-optics-gym/blob/e43c8c5dd7cf2113816534e93280ed6a40e528c4/CONTRIBUTING.md) are available for reference.

## Pull requests

Choose any useful checks, including none. An authorized Developer can merge their own focused PR
when Git can combine the branches. Resolve actual conflicts. A moving base alone requires no update,
review or rerun. Report known failures honestly. Fix new defects that prevent the requested result
and file useful follow-ups separately. Finish at the confirmed merge without waiting on CI.
External contributions retain maintainer review. Publication needs separate authorization.

Owner-authorized Developers can [decide architecture and technical versions](AGENTS.md#developer-authority)
and [manage issues within their assignment](AGENTS.md#github-issues) without further approval.
Release numbering and publication require separate authorization.

New contributions use the [MIT License](LICENSE). Preserve applicable copyright and permission notices.
