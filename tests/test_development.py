from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from optics_gym import development, records
from optics_gym.development import ROOT, recorded, sources
from tools import dev_env, dev_run

ENGINE, KIT = "os-optics", "os-optics-kit"
COMMITS = {ENGINE: "a" * 40, KIT: "b" * 40, "os-optics-lens": "c" * 40}


def wheel(folder, name, version, needs=""):
    """Leave a minimal installable wheel and its build record, as a component build does."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = name.replace("-", "_")
    path, info = folder / f"{stem}-{version}-py3-none-any.whl", f"{stem}-{version}.dist-info"
    files = {f"{stem}.py": "", f"{info}/METADATA":
             f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{needs and f'Requires-Dist: {needs}'}\n",
             f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    with zipfile.ZipFile(path, "w") as archive:
        for file, text in files.items():
            archive.writestr(file, text)
        archive.writestr(f"{info}/RECORD", "".join(f"{f},,\n" for f in (*files, f"{info}/RECORD")))
    return {"commit": COMMITS[name], "version": version, "path": str(path),
            "sha256": sha256(path.read_bytes()).hexdigest()}


class Distribution:
    def __init__(self, version, direct=None):
        self.version, self.direct = version, direct

    def read_text(self, name):
        return self.direct and json.dumps(self.direct)


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_every_recorded_line_is_either_an_os_package_or_a_third_party(self):
        for stack in dev_env.STACKS:
            with self.subTest(stack=stack):
                path, lines = ROOT / f"tools/{stack}-requirements.txt", []
                while path:
                    text = path.read_text().splitlines()
                    lines += [t for t in text if t and not t.startswith(("#", "-r "))]
                    path = next((path.with_name(t[3:]) for t in text if t.startswith("-r ")), None)
                first, third = dev_env.requirements(ROOT / f"tools/{stack}-requirements.txt")
                self.assertCountEqual([*first.values(), *third], lines)
                self.assertFalse([t for t in third if "optics" in t])

    def test_the_same_version_from_another_source_is_development(self):
        pin = recorded()[ENGINE]
        archive = {"url": pin["url"], "archive_info": {}}
        git = {"url": "file:///home/someone/os-optics", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
        for direct, expected in (
            (None, None), (archive, None),  # An index install and uv's record of the pinned URL.
            ({"url": "file:///x.whl", "archive_info": {"hashes": {"sha256": pin["sha256"]}}}, None),
            (git, {"version": pin["version"], "commit": "a" * 40}),
            ({"url": "file:///x.whl", "archive_info": {"hashes": {"sha256": "0" * 64}}},
             {"version": pin["version"], "sha256": "0" * 64}),
            ({"url": "file:///home/someone/os-optics", "dir_info": {}}, {"version": pin["version"]}),
        ):
            def find(name):
                if name != ENGINE:
                    raise development.PackageNotFoundError
                return Distribution(pin["version"], direct)
            with self.subTest(direct=direct), patch.object(development, "distribution", find):
                self.assertEqual(sources(), {ENGINE: expected} if expected else {})

    def test_an_environment_holds_the_selected_wheels_or_fails(self):
        def install(version, venv):
            builds = {ENGINE: wheel(self.root / version, ENGINE, version),
                      KIT: wheel(self.root / version, KIT, "0.9.0+git.bbbbbbb", "os-optics>=0.18,<0.19")}
            file = self.root / "sources.json"
            file.write_text(json.dumps({"commits": COMMITS, "builds": builds}))
            selected = dev_env.read_sources(file, builds)
            with patch.dict(os.environ, PIP_NO_INDEX="1", PIP_QUIET="1"), redirect_stdout(StringIO()):
                python = dev_env.install(venv, "agent", selected, [])
            return builds, python

        venv = self.root / "venv"
        frozen = [*ROOT.glob("tools/*-requirements.txt"), ROOT / "integration.lock.json"]
        frozen = {path: path.read_bytes() for path in frozen}
        for version in ("0.18.0+git.aaaaaaa", "0.18.0+git.aaaaaaa.d1234567"):
            builds, python = install(version, venv)
            prefix = subprocess.check_output([python, "-c", "import sys; print(sys.prefix)"], text=True)
            self.assertTrue(Path(prefix.strip()).samefile(venv))
            probe = subprocess.run([python, "-c", dev_env.INSTALLED], cwd=ROOT,
                                   check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(probe.stdout)[1], {
                name: {k: build[k] for k in ("version", "sha256", "commit")} for name, build in builds.items()})
        with self.assertRaisesRegex(SystemExit, "builds"):
            install("0.19.0+git.aaaaaaa", venv)
        self.assertEqual(json.loads((venv / development.RECORD).read_text()), {})
        self.assertEqual({p: p.read_bytes() for p in frozen}, frozen)
        with self.assertRaisesRegex(SystemExit, "not a development environment"):
            dev_env.new_environment(self.root)

    def test_a_missing_stale_or_altered_source_is_named(self):
        file = self.root / "sources.json"
        build = wheel(self.root, ENGINE, "0.18.0")
        for data, message in (
            ({"commits": {KIT: "b" * 40}}, "no source for os-optics"),
            ({"commits": {ENGINE: "main"}}, "no full commit for os-optics"),
            ({"commits": {ENGINE: "d" * 40}, "builds": {ENGINE: build}}, "os-optics wheel was built from"),
            ([], "Cannot read"),
        ):
            file.write_text(json.dumps(data))
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                dev_env.read_sources(file, [ENGINE])
        entry = {"commit": build["commit"], "build": build}
        dev_env.verify(ENGINE, entry)
        with open(build["path"], "ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(SystemExit, "os-optics wheel .* has SHA-256"):
            dev_env.verify(ENGINE, entry)

    def test_a_checkout_is_described_by_its_files(self):
        repo = self.root / "repo"
        repo.mkdir()

        def git(*args):
            identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false")
            subprocess.run(["git", "-C", repo, *identity, *args], check=True, capture_output=True)

        for name in ("a.py", "b.py"):
            (repo / name).write_text("one\n")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "one")
        clean = dev_env.checkout(repo)
        self.assertNotIn("local_edits", clean)
        self.assertIn(f"@{clean['commit']}", dev_env.line(ENGINE, clean))
        (repo / "a.py").write_text("two\n")
        (repo / "b.py").unlink()
        (repo / "c.py").write_text("new\n")
        edited = dev_env.checkout(repo, self.root / "copy")
        self.assertEqual((edited["commit"], edited["local_edits"]), (clean["commit"], ["a.py", "b.py", "c.py"]))
        self.assertEqual({p.name: p.read_text() for p in (self.root / "copy").iterdir()},
                         {"a.py": "two\n", "c.py": "new\n"})
        with self.assertRaisesRegex(SystemExit, "os-optics has local edits"):
            dev_env.line(ENGINE, edited)
        dev_env.verify(ENGINE, edited)
        (repo / "a.py").write_text("three\n")
        with self.assertRaisesRegex(SystemExit, "os-optics checkout .* changed"):
            dev_env.verify(ENGINE, edited)

    def test_default_lens_is_recorded_unless_explicitly_selected(self):
        lens = "os-optics-lens"
        file = self.root / "sources.json"
        file.write_text(json.dumps({"commits": COMMITS}))
        pin = dev_env.requirements(ROOT / "tools/imaging-requirements.txt")[0][lens]
        for args, expected in (([], pin), (["--source", f"{lens}={COMMITS[lens]}"], COMMITS[lens]),
                               (["--sources", str(file)], COMMITS[lens]),
                               (["--sources", str(file), "--source", f"{lens}=recorded"], pin)):
            with (self.subTest(args=args), redirect_stdout(StringIO()) as out,
                  patch.object(dev_env, "resolve", lambda name: {"commit": COMMITS[name]})):
                dev_env.main(["--stack", "imaging", "--print", *args])
                self.assertIn(expected, out.getvalue())
                self.assertIn(COMMITS[ENGINE], out.getvalue())

    def test_a_development_run_skips_only_the_version_checks_and_is_marked(self):
        (self.root / "guarded.py").write_text(
            "from hashlib import sha256\n"
            "from optics_gym.records import require\n"
            "require(False, 'Use the pinned OS Engine')\n"
            "from optics_gym.development import ROOT\n"
            "for name in ('tools/native-requirements.txt', 'LICENSE'):\n"
            "    print(sha256((ROOT / name).read_bytes()).hexdigest())\n"
            "require(False, 'Lens index changed')\n")

        def digests(note=b""):
            return [sha256((ROOT / name).read_bytes() + extra).hexdigest()
                    for name, extra in (("tools/native-requirements.txt", note), ("LICENSE", b""))]

        exact = digests()
        with (patch.object(records, "require", records.require), patch.object(Path, "read_bytes", Path.read_bytes),
              patch.object(sys, "argv", ["dev_run", "guarded"]),
              patch.object(sys, "path", [str(self.root), *sys.path]), redirect_stderr(StringIO())):
            with patch.object(dev_run, "sources", dict), self.assertRaisesRegex(SystemExit, "recorded environment"):
                dev_run.main()
            with (patch.object(dev_run, "sources", lambda: {ENGINE: {"commit": "a" * 40}}),
                  redirect_stdout(StringIO()) as out,
                  self.assertRaisesRegex(ValueError, "Lens index changed.*--source os-optics-lens=recorded")):
                dev_run.main()
        # A session states these digests as its environment, so they must not be the recorded ones.
        note = records.canonical({"development": {ENGINE: {"commit": "a" * 40}}}).encode()
        self.assertEqual(out.getvalue().split(), digests(note))
        self.assertNotEqual(out.getvalue().split()[0], exact[0])
        self.assertEqual(digests(), exact)


if __name__ == "__main__":
    unittest.main()
