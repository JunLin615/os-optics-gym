import json
import unittest
from unittest.mock import patch

from os_optics.local import load_project
from os_optics_kit import tree

from optics_gym.imaging.agent import Agent, request
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import Spec
from optics_gym.records import canonical, digest


RAMSDEN = Spec("ramsden", "refine", 0)
POWER = {"op": "radius", "element": "L1", "surface": "S2", "unit": "mm", "value": -35}


class AgentTests(unittest.TestCase):
    def test_inspect_and_edit_are_detached_and_stale_calls_cannot_change_state(self):
        with Agent(RAMSDEN) as agent:
            start = agent.observe()
            old = request(start, "edit", action=POWER)
            info = agent.call("inspect")
            self.assertIsNone(info["result"]["reading"])
            self.assertEqual(digest(info["result"]["brief"]), start["brief_sha256"])
            for private in ("witness", "ramsden", "transformations", "evaluation"):
                self.assertNotIn(private, canonical(info))
            info["result"]["brief"].clear()
            info["result"]["project"].clear()
            before = agent.observe()
            for raw, code in (("null", "invalid_envelope"), (canonical(old), "stale_parent"),
                              ('{"tool":"edit","tool":"submit"}', "invalid_json"),
                              ("NaN", "invalid_json"), ("{", "invalid_json")):
                response = json.loads(agent.dispatch_json(raw))
                self.assertEqual(response["error"], code)
                self.assertEqual(response["cost"], {"calls": 0, "work": 0})
                self.assertEqual(response["observation"], before)
            changed = request(before, "edit", action=POWER)
            response = json.loads(agent.dispatch_json(canonical(changed)))
            self.assertTrue(response["ok"])
            self.assertEqual(response["result"]["parent"], start["kit_node"])
            self.assertNotEqual(response["result"]["kit_node"], start["kit_node"])
            self.assertTrue(agent.call("submit")["result"]["meets"])
            history = agent.finish()
            self.assertTrue(history["steps"][0]["response"]["result"]["brief"])
            self.assertNotIn("witness", canonical(history))
            self.assertEqual(agent.call("submit")["error"], "closed")

    def test_reject_deep_requests_before_charging_and_export_afterwards(self):
        with Agent(RAMSDEN, calls=2) as agent:
            action = 0
            for _ in range(600):
                action = [action]
            initial = agent.observe()
            cmd = request(initial, "edit", action=action)
            for response in (agent.dispatch(cmd), json.loads(agent.dispatch_json(canonical(cmd)))):
                self.assertEqual(response["error"], "invalid_json")
                self.assertEqual(response["cost"], {"calls": 0, "work": 0})
                self.assertEqual(response["observation"], initial)
            agent.call("edit", action=POWER)
            self.assertTrue(agent.call("submit")["ok"])
            self.assertEqual(json.loads(canonical(agent.finish()))["terminal"], "submission")

    def test_failed_verification_keeps_the_real_kit_branch_at_its_parent(self):
        with Agent(RAMSDEN) as agent:
            root = agent.observe()["kit_node"]
            show = tree.show

            def fail_child(node, **options):
                if node != root:
                    raise OSError("unreadable child")
                return show(node, **options)

            with patch("optics_gym.imaging.history.tree.show", side_effect=fail_child):
                response = agent.call("edit", action=POWER)
            self.assertEqual(response["error"], "tool_failure")
            self.assertEqual(response["cost"], {"calls": 1, "work": 1})
            self.assertEqual(response["observation"]["kit_node"], root)
            self.assertEqual(tree.resolve("b0", workspace=agent._tree.workspace, requirement=None), root)
            self.assertEqual(agent.finish()["terminal"], "unrecoverable_error")
            self.assertIsNone(agent.finish()["submitted"])

    def test_kit_keeps_distinct_edits_with_the_same_native_hash(self):
        with Agent(RAMSDEN) as agent:
            opts = {"workspace": agent._tree.workspace, "requirement": None}
            nodes = []
            for surface in ("S2", "S1"):
                agent.call("switch", branch="b0")
                agent.call("fork")
                response = agent.call("edit", action={"op": "a4", "unit": "mm^-3", "element": "L1",
                                                      "surface": surface, "value": 0})
                self.assertTrue(response["ok"])
                nodes.append(response["result"])
            self.assertNotEqual(nodes[0]["kit_node"], nodes[1]["kit_node"])
            self.assertNotEqual(nodes[0]["project_sha256"], nodes[1]["project_sha256"])
            native = set()
            for item in nodes:
                info = tree.show(item["kit_node"], **opts)
                native.add(info["identity"]["project"]["hash"])
                artifact, = info["identity"]["artifacts"]
                self.assertEqual(artifact["sha256"], item["project_sha256"])
            self.assertEqual(len(native), 1)
            agent.call("switch", branch="b1")
            self.assertTrue(agent.call("submit")["ok"])
            self.assertEqual(digest(agent.finish()["submitted"]), nodes[0]["project_sha256"])

    def test_every_tool_rechecks_kit_tips_before_using_retained_projects(self):
        for tool, args in (("inspect", {}), ("compare", {"branch": "b0"}), ("fork", {}), ("submit", {})):
            with self.subTest(tool=tool), Agent(RAMSDEN) as agent:
                opts = {"workspace": agent._tree.workspace, "requirement": None}
                root = agent.observe()["kit_node"]
                agent.call("measure")
                agent.call("fork")
                agent.call("edit", action=POWER)
                agent.call("measure")
                tree.set_ref("b1", root, **opts)
                response = agent.call(tool, **args)
                self.assertEqual(response["error"], "tool_failure")
                self.assertEqual(response["cost"]["calls"], 1)
                self.assertIsNone(response["result"])
                self.assertEqual(set(agent.observe()["branches"]), {"b0", "b1"})
                self.assertEqual(tree.resolve("b1", **opts), root)
                self.assertEqual(agent.call("submit")["error"], "closed")
                self.assertIsNone(agent.finish()["submitted"])

    def test_damaged_ancestor_or_its_exact_artifact_blocks_submission(self):
        for kind in ("node", "artifact"):
            with self.subTest(kind=kind), Agent(RAMSDEN) as agent:
                root = agent.observe()
                self.assertTrue(agent.call("edit", action=POWER)["ok"])
                self.assertNotIn(root["kit_node"], agent.observe()["branches"].values())
                directory = agent._tree.workspace / ".os-optics"
                if kind == "node":
                    target = directory / "nodes" / (root["kit_node"] + ".json")
                else:
                    key = root["project_sha256"]
                    target = directory / "artifacts" / key[:2] / (key + ".json")
                self.assertTrue(target.is_file())
                target.write_bytes(b"{}")
                result = agent.call("submit")
                self.assertEqual(result["error"], "tool_failure")
                self.assertEqual(result["cost"], {"calls": 1, "work": 0})
                self.assertEqual(agent.finish()["terminal"], "unrecoverable_error")
                self.assertIsNone(agent.finish()["submitted"])

    def test_competing_kit_branches_and_fresh_submission(self):
        with Agent(RAMSDEN) as agent:
            opts = {"workspace": agent._tree.workspace, "requirement": None}
            root = agent.observe()["kit_node"]
            first = agent.call("measure")["result"]
            agent.call("fork")
            a = agent.call("edit", action=POWER)["result"]["kit_node"]
            self.assertEqual(agent.call("compare", branch="b0")["error"], "unmeasured")
            agent.call("measure")
            comparison = agent.call("compare", branch="b0")["result"]
            self.assertEqual(comparison["other"], first)
            self.assertTrue(comparison["current"]["meets"])
            self.assertFalse(first["meets"])
            agent.call("switch", branch="b0")
            agent.call("fork")
            b = agent.call("edit", action=POWER | {"value": -50})["result"]["kit_node"]
            self.assertNotEqual(a, b)
            self.assertEqual(agent.call("rollback", kit_node=a)["error"], "not_ancestor")
            self.assertEqual(agent.observe()["kit_node"], b)
            self.assertTrue(agent.call("rollback", kit_node=root)["ok"])
            self.assertEqual(agent.observe()["branches"], {"b0": root, "b1": a, "b2": root})
            for branch in ("b0", "b1", "b2"):
                self.assertEqual(tree.resolve(branch, **opts), agent.observe()["branches"][branch])
            for node in (a, b):
                info = tree.show(node, **opts)
                self.assertTrue(info["verification"]["ok"])
                self.assertEqual(info["identity"]["parents"], [root])
            agent.call("switch", branch="b1")
            submitted = agent.call("submit")["result"]
            self.assertEqual(submitted["kit_node"], a)
            project = agent.finish()["submitted"]
            self.assertEqual(load_project(project).content_hash(), tree.show(a, **opts)["identity"]["project"]["hash"])
            check_measurement(submitted["evidence"], measure(project))
        self.assertFalse(opts["workspace"].exists())

    def test_failures_and_last_attempt_charge(self):
        with Agent(RAMSDEN, calls=6, work=4) as agent:
            root = agent.observe()["kit_node"]
            for tool, args, code, work in (
                ("switch", {"branch": "../escape"}, "unknown_branch", 0),
                ("unknown", {}, "unknown_tool", 0),
                ("edit", {"action": POWER | {"goals": {}}}, "invalid_edit", 1),
                ("edit", {"action": POWER | {"element": "axis"}}, "invalid_edit", 1),
                ("edit", {"action": POWER, "brief": {}}, "invalid_args", 0),
            ):
                failed = agent.call(tool, **args)
                self.assertEqual(failed["error"], code)
                self.assertEqual(failed["cost"], {"calls": 1, "work": work})
                self.assertEqual(failed["observation"]["kit_node"], root)
            self.assertEqual(agent.call("submit")["observation"]["terminal"], "submission")
            self.assertEqual(agent.finish()["terminal"], "submission")
        with Agent(RAMSDEN, work=1) as agent:
            agent.call("edit", action=POWER | {"unit": "inch"})
            self.assertEqual(agent.finish()["terminal"], "exhaustion")
            self.assertIsNone(agent.finish()["submitted"])
            self.assertEqual(set(agent.finish()["pins_sha256"]), {"agent", "imaging", "native"})

    def test_retrieval_never_hands_out_evaluation_records_or_changes_design(self):
        with Agent(Spec("triplet", "repair", 1)) as agent:
            start = agent.observe()
            response = agent.call("retrieve", focal_mm=[25, 26])
            self.assertEqual(len(response["result"]["matches"]), 2)
            self.assertEqual(agent.call("retrieve", record_id="lens-0bac46cb8be8")["error"], "invalid_retrieval")
            export = agent.call("retrieve", record_id="lens-1876620c3706")["result"]
            self.assertIn("MIT License", export["license"])
            self.assertEqual(export["provenance"]["selected"]["name"], "ramsden")
            self.assertEqual(agent.observe()["kit_node"], start["kit_node"])
            insert = {"op": "insert", "element": "L3", "after": "L2", "gap_mm": 6.51, "thickness_mm": 2.625,
                      "front_mm": 103.27, "back_mm": -23.285, "glass": "N-BK7"}
            agent.call("fork")
            self.assertTrue(agent.call("edit", action=insert)["ok"])
            self.assertTrue(agent.call("measure")["result"]["meets"])
            agent.call("switch", branch="b0")
            self.assertEqual(agent.call("edit", action=insert)["error"], "unavailable_id")
            self.assertEqual(agent.observe()["kit_node"], start["kit_node"])

    def test_reject_bad_config_and_record_tool_failures(self):
        for config in ({"work": 0}, {"calls": True}, {"work": 257}, {"calls": 65}, {"seed": -1}):
            with self.assertRaises(ValueError):
                Agent(RAMSDEN, **config)
        with Agent(RAMSDEN) as agent:
            with self.assertRaises(ValueError):
                agent.finish()
            with patch("optics_gym.imaging.agent.measure", side_effect=OSError("private details")):
                response = agent.call("submit")
            self.assertEqual(response["error"], "tool_failure")
            self.assertEqual(response["cost"], {"calls": 1, "work": 1})
            self.assertEqual(agent.finish()["terminal"], "unrecoverable_error")
            self.assertNotIn("private details", canonical(agent.finish()))
