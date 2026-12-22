"""One isolated Kit workspace per episode, with exact Gym Projects alongside Kit nodes."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from os_optics.local import load_project
from os_optics_kit import tree

from ..records import canonical, digest, require


class History:
    """Kit owns branch pointers and parent links. Gym retains pre-normalization JSON."""

    def __init__(self, initial):
        self._temp = TemporaryDirectory(prefix="gym-tree-")
        self.workspace = Path(self._temp.name)
        self._options = {"workspace": self.workspace, "requirement": None}
        self._documents = {}
        self._parents = {}
        self.branches = {}
        self.active = "b0"
        self.commit(initial)

    def close(self):
        self._temp.cleanup()

    @property
    def current(self):
        return self.branches[self.active]

    def project(self, node=None):
        return deepcopy(self._documents[self.current if node is None else node])

    def identity(self, node):
        return {"kit_node": node, "project_sha256": digest(self._documents[node])}

    def _verify_node(self, node, project, parents):
        info = tree.show(node, **self._options)
        artifact, = info["identity"]["artifacts"]
        require(artifact["role"] == "gym-source" and artifact["sha256"] == digest(project),
                "Kit failed to preserve exact Project bytes")
        require(info["verification"]["ok"] and info["identity"]["parents"] == parents
                and info["identity"]["project"]["hash"] == load_project(project).content_hash(),
                "Kit failed to preserve Project and parent")

    def verify(self):
        """Fail closed if a retained branch or its stored evidence has changed."""
        for branch in self.branches:
            self.tip(branch)
        # Each committed node is retained once, including shared ancestors
        # and alternatives already rolled back in this episode.
        for node, project in self._documents.items():
            self._verify_node(node, project, self._parents[node])

    def commit(self, project):
        parent = self.branches.get(self.active)
        path = self.workspace / "candidate.json"
        path.write_text(canonical(project), encoding="utf-8")
        parents = [] if parent is None else [parent]
        # Kit moves the named ref during commit. Stage on a private ref so a
        # failed verification cannot advance a branch visible to the policy.
        # Distinct edits (e.g. zero a4 on different faces) can normalize to
        # the same OS object. Bind the exact Gym bytes into the Kit identity.
        result = tree.commit(path, branch="proposed", parents=parents,
                             artifacts=[("gym-source", path)], **self._options)
        node = result["node_id"]
        self._verify_node(node, project, parents)
        require(node not in self._documents or digest(self._documents[node]) == digest(project),
                "Ambiguous Kit Project")
        tree.set_ref(self.active, node, expect=parent or "none", **self._options)
        self._documents[node] = deepcopy(project)
        self._parents[node] = parents
        self.branches[self.active] = node
        return {"parent": parent, **self.identity(node)}

    def fork(self):
        branch = f"b{len(self.branches)}"
        tree.set_ref(branch, self.current, expect="none", **self._options)
        self.branches[branch] = self.current
        self.active = branch

    def tip(self, branch):
        require(type(branch) is str and branch in self.branches, "Unknown branch")
        node = self.branches[branch]
        require(tree.resolve(branch, **self._options) == node, "Kit branch changed")
        return node

    def switch(self, branch):
        self.tip(branch)
        self.active = branch

    def rollback(self, target):
        node = self.current
        while node != target:
            parents = self._parents[node]
            if not parents:
                return False
            node, = parents
        tree.set_ref(self.active, node, expect=self.current, **self._options)
        self.branches[self.active] = node
        return True
