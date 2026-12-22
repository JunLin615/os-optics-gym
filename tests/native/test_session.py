from copy import deepcopy
import json
import unittest

from optics_gym.imaging.design import edit, lens_model, optical_order, singlet
from optics_gym.imaging.engine import ABS_TOL_UM, check_measurement, measure
from optics_gym.imaging.session import ImagingSession, example, replay
from optics_gym.records import digest


INSERT = {"op": "insert", "element": "L2", "after": "L1", "gap_mm": 6,
          "thickness_mm": 3, "front_mm": 100, "back_mm": 150, "glass": "FUSED-SILICA"}
REMOVE = {"op": "remove", "element": "L2"}


class TopologyTests(unittest.TestCase):
    def test_insert_between_lenses_then_remove_without_renumbering(self):
        pair = edit(singlet(), INSERT | {"gap_mm": 14})
        triplet = edit(pair, INSERT | {"element": "L3"})
        self.assertEqual(optical_order(triplet), ["stop", "L1", "L3", "L2"])
        self.assertEqual(lens_model(pair, "L2"), lens_model(triplet, "L2"))
        self.assertEqual(edit(triplet, REMOVE | {"element": "L3"}), pair)
        self.assertEqual(edit(pair, REMOVE), singlet())
        reduced = edit(pair, REMOVE | {"element": "L1"})
        self.assertEqual(optical_order(reduced), ["stop", "L2"])
        self.assertEqual([m["material_id"] for m in reduced["model_materials"]], ["FUSED-SILICA"])
        self.assertIsNotNone(measure(reduced)["spots"][0]["rms_um"])

    def test_failures_do_not_mutate_the_caller(self):
        p = singlet()
        for action in (INSERT | {"element": "L1"}, INSERT | {"element": "stop"},
                       INSERT | {"after": "axis"}, INSERT | {"after": "stop"},
                       INSERT | {"glass": "unknown"}, INSERT | {"front_mm": 12},
                       INSERT | {"thickness_mm": 15}, INSERT | {"gap_mm": 31},
                       REMOVE, REMOVE | {"element": "stop"}, REMOVE | {"element": "L1"}):
            with self.subTest(action=action), self.assertRaises(ValueError):
                edit(p, action)
            self.assertEqual(p, singlet())

    def test_os_rejects_overlapping_rims_despite_vertex_clearance(self):
        p = edit(singlet(), {"op": "radius", "element": "L1", "surface": "S2",
                             "value": 15, "unit": "mm"})
        insert = INSERT | {"front_mm": -15, "back_mm": 50, "thickness_mm": 4}
        with self.assertRaisesRegex(ValueError, "geometry"):
            edit(p, insert | {"gap_mm": 2})
        self.assertEqual(optical_order(edit(p, insert | {"gap_mm": 3})), ["stop", "L1", "L2"])


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = example()

    def test_replay_reload_and_retrace(self):
        saved = json.loads(json.dumps(self.saved))
        result = replay(saved, expected_sha256=self.saved["sha256"])
        steps = saved["session"]["steps"]
        self.assertEqual([s["remaining"] for s in steps], list(reversed(range(7))))
        self.assertEqual([s["outcome"] for s in steps],
                         ["measured", "invalid_edit", "edited", "edited", "measured", "edited", "measured"])
        self.assertIn("intersect", steps[1]["reason"])
        self.assertEqual(steps[1]["before"], steps[1]["after"])
        self.assertEqual(result.terminal, "submission")
        submitted = saved["session"]["submitted"]
        self.assertEqual(submitted, result.project)
        self.assertEqual(optical_order(submitted), ["stop", "L1", "L2"])
        self.assertEqual(lens_model(submitted, "L1")["media"], ["FUSED-SILICA"])
        self.assertEqual(submitted["observations"], singlet()["observations"])
        actual = measure(submitted)
        check_measurement(steps[-1]["evidence"], actual)
        self.assertGreater(steps[0]["evidence"]["spots"][0]["rms_um"], 150)
        self.assertLess(actual["spots"][0]["rms_um"], 9)
        with self.assertRaises(ValueError):
            result.step({"op": "measure"})

    def test_removed_id_cannot_be_recycled_and_failed_actions_cost_attempts(self):
        session = ImagingSession(5)
        action = deepcopy(INSERT)
        action["element"] = []
        self.assertEqual(session.step(action)["outcome"], "invalid_edit")
        action["element"] = "L2"
        added = session.step(action)
        self.assertEqual(added["outcome"], "edited")
        action.clear()
        session.project.clear()
        added.clear()
        self.assertEqual(session.step(REMOVE)["outcome"], "edited")
        self.assertIn("retired", session.step(INSERT)["reason"])
        self.assertEqual(session.step({"op": "submit", "extra": 1})["outcome"], "invalid_edit")
        self.assertEqual(session.terminal, "exhaustion")
        saved = session.finish()
        self.assertIsNone(saved["session"]["submitted"])
        self.assertEqual(replay(saved).project, singlet())

    def test_underfilled_pupil_is_unavailable_even_after_valid_edit(self):
        start = singlet()
        start["components"][0]["source_model"]["waist_radius_mm"] = 0.04
        session = ImagingSession(4, initial=start)
        self.assertEqual(session.step(INSERT)["outcome"], "edited")
        step = session.step({"op": "submit"})
        self.assertEqual(step["remaining"], 2)
        self.assertEqual(step["outcome"], "unavailable")
        self.assertEqual(step["terminal"], "submission")
        self.assertIsNone(step["evidence"]["spots"][0]["rms_um"])
        replay(session.finish(), initial=start)
        with self.assertRaises(ValueError):
            replay(session.finish())

    def test_incomplete_or_invalid_sessions(self):
        for budget in (True, 0, 101):
            with self.assertRaises(ValueError):
                ImagingSession(budget)
        with self.assertRaises(ValueError):
            ImagingSession(1).finish()
        with self.assertRaises(ValueError):
            replay(self.saved, expected_sha256="0" * 64)

    def test_reject_rehashed_history_and_allow_only_stated_spot_tolerance(self):
        for field, changed in (("remaining", 4), ("before", "0" * 64), ("action", None),
                               ("outcome", "edited"), ("terminal", "submission")):
            saved = deepcopy(self.saved)
            saved["session"]["steps"][1][field] = changed
            saved["sha256"] = digest(saved["session"])
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(saved)
        saved = deepcopy(self.saved)
        saved["session"]["submitted"]["observations"].clear()
        saved["sha256"] = digest(saved["session"])
        with self.assertRaises(ValueError):
            replay(saved)
        saved = deepcopy(self.saved)
        spot = saved["session"]["steps"][0]["evidence"]["spots"][0]
        spot["rms_um"] += ABS_TOL_UM / 2
        saved["sha256"] = digest(saved["session"])
        replay(saved)
        spot["rms_um"] += ABS_TOL_UM
        saved["sha256"] = digest(saved["session"])
        with self.assertRaises(ValueError):
            replay(saved)
