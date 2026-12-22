from decimal import Decimal, localcontext
import json
import unittest

from optics_gym.curriculum.tasks import Lesson, apply, generate, satisfied, spacer_mm, verify
from optics_gym.imaging.baseline import baseline, peak
from optics_gym.imaging.design import lens_model, named, optical_order
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import meets
from optics_gym.records import canonical, digest


class LessonTests(unittest.TestCase):
    def test_curvature_replay_is_independent_of_client_precision(self):
        brief = generate(Lesson("relay", "focus", 1), "train")["brief"]
        curve = {"op": "curvature", "element": "L1", "surface": "S1", "unit": "1/mm", "value": 0.01136}
        expected = apply(brief, brief["initial"], curve)
        with localcontext() as ctx:
            ctx.prec = 12
            self.assertEqual(apply(brief, brief["initial"], curve), expected)

    def test_meeting_both_optical_limits_can_still_leave_the_wrong_spacer(self):
        spec = Lesson("relay", "coupled", 0)
        record = generate(spec, "train")
        brief = verify(json.loads(canonical(record)), spec, "train")
        self.assertEqual(brief["goals"]["spacer_mm"], [7.75, 8.25])
        initial = brief["initial"]
        self.assertEqual(spacer_mm(initial), 10)
        gap, face = record["witness"]["actions"]
        for action, rms in ((gap, 141.991483), (face, 70.8284353)):
            candidate = apply(brief, initial, action)
            reading = measure(candidate)
            self.assertAlmostEqual(peak(reading), rms, delta=1e-5)
            self.assertFalse(satisfied(brief, candidate, reading))
        search = baseline(brief)
        trial = search["trials"][search["chosen"]]
        overlong = apply(brief, initial, trial["action"])
        evidence = measure(overlong)
        check_measurement(trial["evidence"], evidence)
        self.assertAlmostEqual(peak(evidence), 2.55534067, delta=1e-5)
        self.assertTrue(meets(brief, overlong, evidence))  # legacy spot and count checks
        self.assertFalse(satisfied(brief, overlong, evidence))
        restored = apply(brief, apply(brief, initial, gap), face)
        with self.assertRaisesRegex(ValueError, "another Project"):
            satisfied(brief, restored, evidence)
        self.assertEqual(spacer_mm(restored), 8)
        self.assertEqual(digest(restored), record["origin"]["reference_sha256"])
        self.assertEqual(initial["observations"], restored["observations"])
        self.assertTrue(satisfied(brief, restored, measure(restored)))

    def test_spacer_boundaries_use_vertices_and_keep_rear_group_fixed(self):
        record = generate(Lesson("objective", "coupled", 2), "train")
        brief = record["brief"]
        gap, _ = record["witness"]["actions"]
        initial = brief["initial"]
        # Compensate defocus with the single-surface search's measured settings.
        # The same power works optically at and just outside the upper bound.
        for mm, power in ((4.75, 0.0209007), (5.25, 0.0206391), (5.25001, 0.0206391)):
            project = apply(brief, initial, gap | {"value": mm})
            self.assertEqual(spacer_mm(project), Decimal(str(mm)))
            for key in ("stop", "L1", "L3"):
                self.assertEqual(named(project["components"], "instance_id", key),
                                 named(initial["components"], "instance_id", key))
            self.assertEqual(project["observations"], initial["observations"])
            focused = apply(brief, project, {"op": "curvature", "element": "L1", "surface": "S1",
                                             "unit": "1/mm", "value": power})
            reading = measure(focused)
            self.assertLess(peak(reading), 1.4)
            self.assertTrue(meets(brief, focused, reading))
            self.assertEqual(satisfied(brief, focused, reading), mm <= 5.25)
        for invalid in (gap | {"value": 1}, gap | {"after": "stop"}, gap | {"element": "L3"}):
            with self.assertRaises(ValueError):
                apply(brief, initial, invalid)

    def test_repair_reinserts_the_lost_element_and_recovers_power(self):
        for name, split, last in (("relay", "train", "L2"), ("objective", "train", "L3"),
                                  ("telephoto", "validation", "L2")):
            with self.subTest(name=name):
                spec = Lesson(name, "repair", 1)
                record = generate(spec, split)
                brief = verify(record, spec, split)
                initial = brief["initial"]
                insert, face = record["witness"]["actions"]
                self.assertNotIn(last, optical_order(initial))
                self.assertEqual(insert["element"], last)
                self.assertNotIn("front_mm", brief["variables"][-1])
                with self.assertRaisesRegex(ValueError, "Variable"):
                    apply(brief, initial, insert | {"element": "L9"})
                with self.assertRaises(ValueError):
                    apply(brief, initial, insert | {"glass": "unknown"})
                one = apply(brief, initial, face)
                self.assertFalse(satisfied(brief, one, measure(one)))
                both = apply(brief, one, insert)
                self.assertEqual(optical_order(both)[-1], last)
                self.assertEqual(lens_model(both, last)["media"], [insert["glass"]])
                self.assertEqual(initial["observations"], both["observations"])
                reading = measure(both)
                check_measurement(record["witness"]["evidence"], reading)
                self.assertTrue(satisfied(brief, both, reading))
                with self.assertRaises(ValueError):
                    apply(brief, both, insert)

    def test_tight_witness_failure_is_retained_but_never_admitted(self):
        spec = Lesson("relay", "coupled", 3)
        attempt = generate(spec, "train")
        self.assertEqual(attempt["brief"]["goals"]["max_rms_um"], 6)
        self.assertAlmostEqual(peak(attempt["witness"]["evidence"]), 8.10629331, delta=1e-5)
        self.assertEqual(attempt["status"], "unresolved")
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            verify(attempt, spec, "train")
        attempt["status"] = "verified"
        with self.assertRaises(ValueError):
            verify(attempt, spec, "train")
        self.assertEqual(generate(Lesson("objective", "coupled", 3), "train")["status"], "verified")
