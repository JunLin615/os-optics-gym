# Development sources

The [recorded requirements](../tools/native-requirements.txt) name exact OS
wheels. Every recorded run, replay and audit uses them, and several modules
hash these files. Leave them unchanged. For everyday work on current sources,
make a separate environment with Python 3.12.

```sh
python -m tools.dev_env --stack native --venv .venv/dev
python -m tools.dev_env --stack agent --venv .venv/dev --source os-optics=../os-optics
python -m tools.dev_env --stack imaging --venv .venv/dev
python -m tools.dev_env --stack rl --sources sources.json --print
```

The stacks are `native`, `imaging`, `agent`, `rl` and `lm`, as in `tools/`. The
tool reads the matching requirements, keeps the third-party versions and
replaces the OS packages.

- Engine and Kit default to their current `main`. Lens defaults to the recorded
  wheel because the tasks depend on a fixed index and specific record revisions.
- `--source NAME=PATH` takes a local checkout with its edits. `NAME=COMMIT` takes
  a commit and `NAME=recorded` keeps the recorded wheel.
- `--sources FILE` reads `commits` and, optionally, `builds` by package. A build
  gives the `commit`, `version`, `sha256` and `path` of a wheel. A package that
  the file does not name is an error.
- Each run replaces the environment and writes what it holds to
  `gym-dev-env.json` there. That file is a valid `--sources` file. Add
  `--source NAME=recorded` for each package it lists under `recorded`.

pip resolves the dependencies. A source that needs another third-party version,
or a Kit whose range excludes the selected Engine, fails with pip's message.
Select a Kit wheel built for that Engine under `builds`.

## Run a task

```sh
.venv/dev/bin/python -m tools.verify_native --development --family green-focus
.venv/dev/bin/python -m tools.dev_run optics_gym.imaging.session --save runs/dev-session.json
```

`verify_native --development` prints the difference from the recording, names
the sources and never replaces the recording. Without the option it still
accepts only the recorded wheel.

Imaging, agent and conversation modules check for the recorded versions and
refuse others. Audited runs hash those modules, so the checks stay.
`tools.dev_run` skips them for one process and marks the sessions it saves. Use
it even where the checks pass, because a commit can state the recorded version
and still differ from that wheel. Use one worker. Data checks still apply.
Explicit Lens sources can be used to inspect development packages. Tasks that
read Lens records or save plans reject a different index. If a sources file
selects another Lens, add `--source os-optics-lens=recorded` when building
the environment for those tasks.

## Keep the two apart

Development results are for comparison only. Saved plans list the OS sources
under `development`, so a recorded run cannot resume or replay on them.
Measurements carry the Engine build identity and fail a recorded replay when
the Engine differs, so `tools.dev_run optics_gym.imaging` reports a changed
setup. Under `tools.dev_run` the requirements digests in a session also cover
the development sources, so it fails a recorded replay even when every reading
agrees. A session made without `tools.dev_run`, on sources that state the
recorded versions, names only the Kit version. Use the recorded requirements for
anything you publish or audit.
