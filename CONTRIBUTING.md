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

`foundation` is the only required check. It passes when the plan succeeded,
every selected job passed and every other job was skipped. Selected work that
fails, is cancelled or goes missing never passes.

| Change | Target | What runs |
| --- | --- | --- |
| Documentation only | 2 minutes | Contract and link checks, the offline tests in `tests/*.py` and the focus episode |
| Ordinary code | Median 5 minutes, P90 10 minutes, 10 runner minutes | The above, one native trace, one RL episode test and every suite that imports the changed code |
| Shared or unknown | May exceed the target | Every suite |
| Landing on `main` | 2 runner minutes | The offline checks, plus the native trace and RL episode test when code changed. Unproven landings run the affected suites |
| Manual run | May exceed the target | Every suite |

These are initial targets for a whole revision. They are not timeouts or merge
checks, and never a reason to lower coverage. There is no scheduled or release
workflow.

[`tools/ci_plan.py`](tools/ci_plan.py) holds the path table. Evaluation, scaling, groups, language,
hybrid, dialogue and RL code select their own suites and all consumers.
Records, checkpoints, imaging, lessons and their seeds, fixtures, dependency
pins, the workflow and the planner select everything. So does a path without
an entry or a comparison base that cannot be read. Deleted files and both
sides of a rename count. A test compares the table with the actual imports. When it
fails, extend the entry it names. Add a new suite to `JOBS`.

A landing repeats only the smoke when the plan proves, through read-only REST
calls, that its tree already passed: the commit is the merge of a pull request
whose head contains the previous `main` commit, has the same tree, and has a
successful `foundation` check. Any other push, or any failed or doubtful read,
runs the suites the change selects, as a pull request would. The full suites
run on the PR, on any shared change and on demand with
`gh workflow run ci.yml --ref main`. Run them there after changing the table,
and before a stage review if no recent change ran everything.

[`tools/ci_suites.py`](tools/ci_suites.py) runs each test module in its own process, one per CPU.
Keep modules independent of each other and of wall time. To reproduce a job,
pass it the suite names, with the environment variables above.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python tools/ci_suites.py groups scaling
```

**Adding or changing CI.** State in the PR what the check catches, when it runs,
its runner minutes and what it replaces. Remove repeated work before adding
jobs. A shared change may exceed the budget. Record the reason and the actual
cost in the PR.

**Measuring.** Use the existing Actions records and add no CI to measure CI. Feedback
runs from the creation of the first applicable workflow to the end of the
last applicable gate, queues included. Report the P50 and nearest-rank P90 of
first-attempt successes. Runner minutes are the sum of all job durations
for one revision. Report documentation, ordinary, shared and landing runs
separately, and the total for each merged PR across all its revisions.

**Reviewing drift.** Look again at a release, or when the ordinary P90 exceeds its target
two weeks in a row. Check the slowest steps, repeated work and
regressions that escaped the selection. Then tune the table or restore the
missing check, and record any exception.

**Local acceptance.** Do not repeat by hand what a green run covered on the
same tree, or wait for jobs the plan did not select. A local pass does not
replace the required check.

## Pull requests

Use the development PR template. Autonomous maintainers follow the
[isolated review procedure](AGENTS.md). Apply the
[merge criteria](AGENTS.md#what-blocks-a-merge) to distinguish demonstrated
defects from optional improvements. Outside contributors may submit a PR
without their own review agent. The maintainer handling the merge is responsible
for obtaining the review. New contributions use the [MIT License](LICENSE).
Preserve applicable copyright and permission notices.
