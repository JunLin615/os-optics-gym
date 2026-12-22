"""Check the G0 contracts and their failure cases without network access."""

import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
ARENA = "https://github.com/JunLin615/os-optics-arena"
HANDOFF = "docs/arena-handoff.md"

# Skip each comment or code example as a whole, including any markup inside.
# Fences can close with a longer run. A second backtick run on the opening
# line indicates an inline span, whose delimiters must match exactly.
COMMENT_OR_CODE = re.compile(
    r"<!--.*?(?:-->|\Z)"
    r"|^ {0,3}(?P<backticks>`{3,})[^`\n]*\n.*?(?:^ {0,3}(?P=backticks)`*[ \t]*$|\Z)"
    r"|^ {0,3}(?P<tildes>~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=tildes)~*[ \t]*$|\Z)"
    r"|(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)",
    re.MULTILINE | re.DOTALL,
)

# The repository uses inline links. Match the destination separately from
# an optional title, including a parenthesized filename or escaped quotes.
INLINE_LINK = re.compile(
    r"""\]\(\s*(<[^>\n]+>|(?:[^\s()]|\([^\s()]*\))+)"""
    r"""(?:\s+(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\([^)]*\)))?\s*\)"""
)
SOURCES = (
    "ROADMAP.md",
    "CONSTITUTION.md",
    "RULES.md",
    "seasons/2027-S1/season.json",
    "versions.lock.json",
)
PENDING = {
    "schema": "os-optics-gym.integration.v1",
    "repository": ARENA,
    "prerequisite": "A3",
    "status": "pending",
    "release_revision": None,
    "bundle_sha256": None,
    "runtime_lock_sha256": None,
    "fixtures": [],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        require(key not in fields, f"Duplicate lock field {key}")
        fields[key] = value
    return fields


def check_lock(text):
    lock = json.loads(text, object_pairs_hook=unique_fields)
    require(isinstance(lock, dict), "Expected an integration lock object")
    changed = lock.keys() ^ (PENDING.keys() | {"planning_revision"})
    require(not changed, f"Missing or unexpected lock fields: {sorted(changed)}")
    for key, expected in PENDING.items():
        require(
            lock[key] == expected,
            f"Pending integration requires {key} = {json.dumps(expected)}",
        )
    revision = lock["planning_revision"]
    require(
        isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
        "Pin planning_revision to a full lowercase commit ID",
    )
    return revision


def check_links(name, text, revision):
    prose = COMMENT_OR_CODE.sub(" ", text)
    targets = {link.strip("<>").partition("#")[0] for link in INLINE_LINK.findall(prose)}
    targets.discard("")  # Same-page fragments.
    pin = f"{ARENA}/blob/{revision}/"
    for target in sorted(targets):
        if target.startswith(f"{ARENA}/"):
            # A browser can resolve /<revision>/../main/ outside the pin.
            path = unquote(target.removeprefix(f"{ARENA}/").partition("?")[0])
            parts = path.replace("\\", "/").lstrip("/").split("/")
            versioned = parts[0] in {"blob", "raw", "tree"}
            require(
                "." not in parts and ".." not in parts
                and (not versioned or (len(parts) > 1 and parts[1] == revision)),
                f"{name} has planning revision drift: {target}",
            )
        elif not target.startswith("https://"):
            path = ((ROOT / name).parent / target).resolve()
            require(
                path.is_relative_to(ROOT) and path.is_file(),
                f"{name} has a broken local link to {target}",
            )

    if name in ("README.md", "ROADMAP.md"):
        require(HANDOFF in targets, f"{name} must link to {HANDOFF}")
    if name == "ROADMAP.md":
        require(pin + "ROADMAP.md" in targets, "Expected the pinned Arena roadmap link")
    if name == HANDOFF:
        for source in SOURCES:
            require(pin + source in targets, f"{name} needs the pinned Arena {source} link")


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def check_repository():
    revision = check_lock(read("integration.lock.json"))
    require(read("LICENSE").startswith("MIT License\n"), "Expected MIT")
    for name in (
        "README.md", "CONSTITUTION.md", "ROADMAP.md", "AGENTS.md", "CONTRIBUTING.md", HANDOFF
    ):
        check_links(name, read(name), revision)


class ContractTests(unittest.TestCase):
    """Exercise invalid copies in memory, leaving the checkout untouched."""

    def test_pending_fields(self):
        lock = json.loads(read("integration.lock.json"))
        for key, value in {
            "schema": "unknown",
            "repository": ARENA + "-fork",
            "prerequisite": "A2",
            "status": "active",
            "release_revision": lock["planning_revision"],
            "bundle_sha256": "a" * 64,
            "runtime_lock_sha256": "b" * 64,
            "fixtures": ["portrait"],
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_lock(json.dumps({**lock, key: value}))

    def test_incomplete_or_ambiguous_lock(self):
        text = read("integration.lock.json")
        lock = json.loads(text)
        with self.assertRaisesRegex(ValueError, "object"):
            check_lock("[]")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            check_lock(json.dumps({**lock, "extra": True}))
        del lock["release_revision"]
        with self.assertRaisesRegex(ValueError, "release_revision"):
            check_lock(json.dumps(lock))
        with self.assertRaisesRegex(ValueError, "Duplicate lock field status"):
            check_lock('{"status": "active", ' + text.lstrip()[1:])

    def test_unpinned_planning_revision(self):
        lock = json.loads(read("integration.lock.json"))
        for value in (None, "main", "a" * 39, "A" * 40, "g" * 40, "a" * 41):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "planning_revision"):
                    check_lock(json.dumps({**lock, "planning_revision": value}))

    def test_exact_roadmap_link(self):
        revision = check_lock(read("integration.lock.json"))
        plan = f"[G0]({HANDOFF}) [A3]({ARENA}/blob/{revision}/ROADMAP.md"
        check_links("ROADMAP.md", plan + "#a3)", revision)
        check_links("ROADMAP.md", plan + '#a3 "Archive")', revision)
        with self.assertRaisesRegex(ValueError, "pinned Arena roadmap"):
            check_links("ROADMAP.md", plan + ".old)", revision)

    def test_comments_and_examples_do_not_count_as_links(self):
        revision = check_lock(read("integration.lock.json"))
        start = f"[G0]({HANDOFF})\n"
        source = f"[A3]({ARENA}/blob/{revision}/ROADMAP.md)"
        for example in (
            "<!-- {} -->",
            "<!--\n{}\n-->",
            "`{}`",
            "``Example `x` {}``",
            "```{}```",
            "```markdown\n{}\n```",
            "~~~markdown\n{}\n~~~~",
        ):
            with self.subTest(example=example):
                with self.assertRaisesRegex(ValueError, "pinned Arena roadmap"):
                    check_links("ROADMAP.md", start + example.format(source), revision)
                # A broken link shown as an example must not invalidate real links.
                text = start + example.format("[Missing](missing.md)") + "\n" + source
                check_links("ROADMAP.md", text, revision)

    def test_mixed_planning_revisions(self):
        revision = check_lock(read("integration.lock.json"))
        handoff = read(HANDOFF)
        check_links(HANDOFF, handoff + f"\n[Files]({ARENA}/tree/{revision}/seasons)", revision)
        for path in (
            "tree/main/seasons",
            "raw/main/RULES.md",
            "blob/main/RULES.md",
            f"blob/{'a' * 40}/RULES.md",
            f"blob/{revision}/../main/RULES.md",
            f"blob/{revision}/%2e%2e/main/RULES.md",
        ):
            for title in ("", ' "Draft"'):
                extra = f"\n[Stale]({ARENA}/{path}{title})"
                with self.subTest(link=extra), self.assertRaisesRegex(ValueError, "drift"):
                    check_links(HANDOFF, handoff + extra, revision)

    def test_handoff_links(self):
        revision = check_lock(read("integration.lock.json"))
        handoff = read(HANDOFF)
        with self.assertRaisesRegex(ValueError, "RULES.md"):
            check_links(HANDOFF, handoff.replace("/RULES.md", "/other.md"), revision)
        for link in (
            "../missing.md",
            "../missing(1).md",
            '../missing.md "Missing"',
            r'../missing.md "Missing \"file\""',
            "../missing.md 'Missing'",
            "../missing.md (Missing)",
        ):
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, "broken local"):
                check_links(HANDOFF, handoff + f"\n[Missing]({link})", revision)


if __name__ == "__main__":
    try:
        check_repository()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    if not unittest.main(exit=False).result.wasSuccessful():
        raise SystemExit(1)
    print("Gym foundation OK. Offline development is active. Official Arena integration is pending.")
