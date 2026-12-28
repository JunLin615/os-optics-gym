import ast
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import ci_plan, ci_suites
from tools.ci_plan import EVERYTHING, JOBS, ROOT, jobs, plan, problems, select

LANGUAGE = {"language", "groups", "scaling", "evaluation"}


def imports():
    """Map each test suite to the package files it imports, directly or not."""
    files = {}
    for path in [*ROOT.glob("optics_gym/**/*.py"), *ROOT.glob("tools/**/*.py")]:
        parts = path.relative_to(ROOT).with_suffix("").parts
        files[".".join(parts).removesuffix(".__init__")] = path

    def direct(path):
        package = path.relative_to(ROOT).parent.parts
        found = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else ()
                base = ".".join((*base, *filter(None, [node.module])))
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "tests" or name.split(".")[0].startswith("test_"):
                    raise AssertionError(f"Suite imports another test through {name} in {path}")
                while name:  # Importing a module also runs its parent packages.
                    if name in files:
                        found.add(files[name])
                    name = name.rpartition(".")[0]
        return found

    suites = {}
    for suite in EVERYTHING:
        seen, queue = set(), list((ROOT / "tests" / suite).rglob("*.py"))
        while queue:
            for path in direct(queue.pop()) - seen:
                seen.add(path)
                queue.append(path)
        suites[suite] = {path.relative_to(ROOT).as_posix() for path in seen}
    return suites


class SelectionTests(unittest.TestCase):
    def suites(self, *paths):
        scope, suites, _ = select(paths)
        return scope, set(suites)

    def test_docs_alone_run_no_suite_and_never_hide_code(self):
        docs = ["README.md", "docs/reviews/g13.md", "docs/simulation-benchmark.json"]
        self.assertEqual(self.suites(*docs), ("docs", set()))
        self.assertEqual(set(jobs("docs", set()).values()), {""})
        self.assertEqual(self.suites(*docs, "optics_gym/rl/update.py"), ("affected", {"rl"}))

    def test_code_reaches_its_consumers_and_always_keeps_the_smoke(self):
        for path, expected in (
                ("optics_gym/evaluation/report.py", {"evaluation"}),
                ("optics_gym/groups/objective.py", {"groups", "scaling", "evaluation"}),
                ("optics_gym/language/sft.py", LANGUAGE),
                ("optics_gym/hybrid/repair.py", LANGUAGE | {"hybrid"}),
                ("tests/hybrid/test_design.py", {"hybrid"}),
                ("optics_gym/training.py", set())):
            with self.subTest(path=path):
                scope, suites = self.suites(path)
                self.assertEqual((scope, suites), ("affected", expected))
                self.assertEqual(jobs(scope, suites)["rl"], "native/test_radius rl/test_environment")
        # The full suites already contain their smoke.
        self.assertEqual(jobs("affected", {"rl"})["rl"], "rl native/test_radius")
        self.assertEqual(jobs("everything", EVERYTHING)["rl"], "rl")

    def test_shared_and_unknown_paths_run_everything(self):
        for path in ("optics_gym/records.py", "optics_gym/checkpoint.py", "optics_gym/imaging/engine.py",
                     "optics_gym/curriculum/families.py", "fixtures/singlet/initial.json", "LICENSE",
                     "tools/lm-requirements.txt", "integration.lock.json", ".github/workflows/ci.yml",
                     "tools/ci_plan.py", "tests/new/test_x.py", "README.md.py", "new.txt"):
            with self.subTest(path=path):
                self.assertEqual(self.suites("README.md", path), ("everything", EVERYTHING))
        self.assertEqual(self.suites(), ("everything", EVERYTHING))

    def test_table_covers_every_import_and_test_folder(self):
        for suite, paths in imports().items():
            self.assertTrue(paths)
            for path in paths:
                self.assertIn(suite, select([path])[1], path)
        folders = {p.parent.name for p in ROOT.glob("tests/*/test_*.py")}
        self.assertEqual(folders, EVERYTHING)
        self.assertEqual(sorted(s for job in JOBS.values() for s in job), sorted(EVERYTHING))


class ComparisonTests(unittest.TestCase):
    """Use real commits, including the two-parent merge GitHub checks out."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "-q", "-b", "main")
        for name in ("docs/a.md", "optics_gym/groups/objective.py", "optics_gym/rl/update.py"):
            self.write(name, name)
        self.base = self.save()
        self.enterContext(patch.object(ci_plan, "ROOT", self.root))

    def git(self, *args):
        identity = ("-c", "user.name=CI", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false")
        run = subprocess.run(["git", *identity, *args], cwd=self.root, check=True, capture_output=True, text=True)
        return run.stdout.strip()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def save(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def merge(self, change):
        """Move main after the branch point, then test-merge the topic as GitHub does."""
        self.git("checkout", "-q", "-b", "topic")
        change()
        head = self.save()
        self.git("checkout", "-q", "main")
        self.write("optics_gym/records.py", "main moved")
        self.save()
        self.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
        return head

    def test_pull_request_ignores_changes_already_on_main(self):
        head = self.merge(lambda: self.write("docs/a.md", "new"))
        self.assertEqual(plan("pull_request", head=head)[0], "docs")
        # A checkout that does not match the pull request cannot be trusted.
        for wrong in ("", self.base):
            self.assertEqual(plan("pull_request", head=wrong)[0], "everything")

    def test_deletions_and_both_sides_of_a_rename_count(self):
        def move():
            self.git("mv", "optics_gym/groups/objective.py", "docs/objective.py")
            self.git("rm", "-q", "optics_gym/rl/update.py")

        scope, names, _ = plan("pull_request", head=self.merge(move))
        self.assertEqual(scope, "affected")
        self.assertEqual(names, {"optics": "", "rl": "rl native/test_radius",
                                 "language": "scaling groups evaluation"})

    def github(self, sha, **changes):
        """Answer the REST reads for a pull request whose head is this landed tree."""
        data = {
            f"commits/{sha}/pulls": [{"number": 7, "merged_at": "now", "merge_commit_sha": sha,
                                      "head": {"sha": "f" * 40}}],
            f"commits/{'f' * 40}": {"commit": {"tree": {"sha": self.git("rev-parse", "HEAD^{tree}")}}},
            f"compare/{self.base}...{'f' * 40}": {"behind_by": 0},
            f"commits/{'f' * 40}/check-runs": {"check_runs": [
                {"app": {"slug": "github-actions"}, "status": "completed", "conclusion": "success",
                 "details_url": "https://github.com/org/repo/actions/runs/555/job/1"}]},
            "actions/runs/555": {"event": "pull_request", "head_sha": "f" * 40,
                                 "pull_requests": [{"number": 7, "base": {"ref": "main"}}]},
        } | changes
        return lambda path: data.get(path.partition("?")[0])

    def test_all_pages_and_trigger_are_needed_for_landing_evidence(self):
        read = self.github(self.base)
        head = "f" * 40

        def pages(path):
            if path.endswith("&page=1"):
                return {"check_runs": [{}] * 100}
            return read(path)

        self.assertTrue(ci_plan.passed_foundation(head, 7, pages))
        self.assertFalse(ci_plan.passed_foundation(head, 8, pages))
        for change in ({"event": "workflow_dispatch"}, {"head_sha": "0" * 40},
                       {"pull_requests": [{"number": 7, "base": {"ref": "topic"}}]}):
            def other(path):
                return pages(path) | change if path.startswith("actions/") else pages(path)
            self.assertFalse(ci_plan.passed_foundation(head, 7, other))

    def test_landing_keeps_the_smoke_only_for_a_tree_its_pull_request_passed(self):
        self.write("optics_gym/groups/objective.py", "new")
        sha = self.save()
        scope, names, reason = plan("push", self.base, sha, self.github(sha))
        self.assertEqual((scope, names), ("landing", jobs("landing", set())), reason)
        self.assertTrue(names["rl"])
        affected = ("affected", jobs("affected", {"groups", "scaling", "evaluation"}))
        pulls, head, compare = f"commits/{sha}/pulls", f"commits/{'f' * 40}", f"compare/{self.base}...{'f' * 40}"
        failed = {"conclusion": "failure", "status": "completed", "app": {"slug": "github-actions"}}
        for doubt in ({pulls: None}, {pulls: []}, {pulls: [{"merged_at": None, "merge_commit_sha": sha}]},
                      {pulls: [{"merged_at": "now", "merge_commit_sha": "e" * 40, "head": {"sha": "f" * 40}}]},
                      {head: {"commit": {"tree": {"sha": "0" * 40}}}}, {head: None},
                      {compare: {"behind_by": 1}}, {compare: None},
                      {f"{head}/check-runs": {"check_runs": []}},
                      {f"{head}/check-runs": {"check_runs": [failed]}},
                      {f"{head}/check-runs": {"check_runs": [{**failed, "conclusion": "success",
                                                              "app": {"slug": "other"}}]}},
                      {f"{head}/check-runs": {"check_runs": [
                          {**failed, "conclusion": "success", "completed_at": "2026-01-01T00:00:00Z"},
                          {**failed, "completed_at": "2026-01-02T00:00:00Z"}]}}):
            with self.subTest(doubt=doubt):
                self.assertEqual(plan("push", self.base, sha, self.github(sha, **doubt))[:2], affected)
        # Without a token, or for a commit that is not the checkout, nothing is proven.
        self.assertEqual(plan("push", self.base, sha)[:2], affected)
        self.assertEqual(plan("push", self.base, self.base, self.github(self.base))[:2], affected)
        self.write("docs/a.md", "new")
        docs = self.save()
        self.assertEqual(plan("push", sha, docs, lambda path: None)[0], "docs")
        for event, before in (("push", ""), ("push", "0" * 40), ("push", "a" * 40),
                              ("workflow_dispatch", ""), ("", "")):
            with self.subTest(event=event, before=before):
                self.assertEqual(plan(event, before)[:2], ("everything", jobs("everything", EVERYTHING)))


class GateTests(unittest.TestCase):
    def needs(self, *paths, plan="success", **results):
        scope, suites, _ = select(paths)
        names = jobs(scope, suites)
        data = {job: {"result": "success" if tests else "skipped"} for job, tests in names.items()}
        data |= {job: {"result": result} for job, result in results.items()}
        return data | {"plan": {"result": plan, "outputs": {"scope": scope, **names}}}

    def test_only_the_planned_results_pass(self):
        docs, code, shared = "README.md", "optics_gym/groups/objective.py", "optics_gym/records.py"
        for path in (docs, code, shared):
            self.assertEqual(problems(self.needs(path)), [])
            for result in ("failure", "cancelled", "skipped"):
                self.assertTrue(problems(self.needs(path, plan=result)))
        for result in ("failure", "cancelled", "skipped"):
            self.assertTrue(problems(self.needs(code, language=result)))
            self.assertTrue(problems(self.needs(shared, optics=result)))
        self.assertTrue(problems(self.needs(code, optics="success")))  # Ran without being selected.

    def test_lost_plan_or_job_fails(self):
        needs = self.needs("optics_gym/records.py")
        self.assertTrue(problems({}))
        self.assertTrue(problems({k: v for k, v in needs.items() if k != "optics"}))
        skipped = {job: {"result": "skipped"} for job in JOBS}
        for outputs in ({}, {"scope": "affected"}, {"scope": "other"}):
            self.assertTrue(problems(skipped | {"plan": {"result": "success", "outputs": outputs}}))


class RunnerTests(unittest.TestCase):
    def test_nested_test_modules_get_their_own_process_and_package(self):
        with TemporaryDirectory() as directory, patch.object(ci_suites, "ROOT", Path(directory)):
            tests = Path(directory) / "tests"
            suite = tests / "native"
            nested = suite / "child"
            nested.mkdir(parents=True)
            (nested / "__init__.py").write_text("VALUE = True")
            child = nested / "testMore.py"
            child.write_text("from . import VALUE\nimport unittest\nclass T(unittest.TestCase):\n"
                             "    def test(self): self.assertTrue(VALUE)\n")
            parent = suite / child.name
            parent.write_text("raise RuntimeError('wrong module')")
            self.assertEqual(ci_suites.modules(["native"], tests), [child, parent])
            self.assertEqual(ci_suites.modules(["native/child/testMore"], tests), [child])
            result, _ = ci_suites.run(child)
            self.assertEqual(result.returncode, 0, result.stdout)
            (nested / "__init__.py").unlink()
            self.assertEqual(ci_suites.modules(["native"], tests), [parent])

    def test_refuse_a_selection_without_tests(self):
        for names in ([], [""], ["unknown"], ["../native"], ["native/test_missing"],
                      ["native", "native/test_radius"]):
            with self.subTest(names=names), self.assertRaises(SystemExit):
                ci_suites.modules(names)
        found = ci_suites.modules(["rl", "native/test_radius"])
        self.assertEqual(set(found), {*(ROOT / "tests/rl").glob("test_*.py"),
                                      ROOT / "tests/native/test_radius.py"})

    def test_one_failing_or_empty_module_fails_the_run(self):
        case = "import unittest\nclass T(unittest.TestCase):\n    def test(self): self.assertTrue({})\n"
        with TemporaryDirectory() as directory:
            files = {name: Path(directory) / f"test_{name}.py" for name in ("good", "bad", "empty")}
            files["good"].write_text(case.format(True))
            files["bad"].write_text(case.format(False))
            files["empty"].write_text("")
            summary = Path(directory) / "summary"
            for names, status in ((["good"], False), (["good", "bad"], True), (["empty", "good"], True)):
                with (patch.object(ci_suites, "modules", return_value=[files[n] for n in names]),
                      patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(summary)), patch("builtins.print")):
                    self.assertEqual(ci_suites.main(names), status)
            self.assertIn("test_bad: failed", summary.read_text())


if __name__ == "__main__":
    unittest.main()
