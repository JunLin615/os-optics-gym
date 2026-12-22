from copy import deepcopy
from decimal import Decimal
import math
import unittest

from optics_gym.imaging.design import edit, lens_model, named, singlet
from optics_gym.imaging.engine import measure


def lens_action(op, value, **fields):
    return {"op": op, "element": "L1", "value": value, **fields}


def surface_action(op, value, unit, surface="S1"):
    return lens_action(op, value, surface=surface, unit=unit)


class PrescriptionTests(unittest.TestCase):
    def test_each_action_preserves_the_task_and_retraces(self):
        project = singlet()
        initial = deepcopy(project)
        reference = measure(project)
        for action in (
            surface_action("curvature", 0.02, "1/mm"),
            surface_action("conic", -1, "1"),
            surface_action("a4", 1e-5, "mm^-3"),
            surface_action("a6", 2e-7, "mm^-5", "S2"),
            lens_action("thickness", 5, unit="mm"),
            lens_action("gap", 6, after="stop", unit="mm"),
            lens_action("glass", "FUSED-SILICA"),
            {"op": "stop", "element": "stop", "value": 2, "unit": "mm"},
        ):
            with self.subTest(action=action):
                changed = edit(project, action)
                self.assertEqual(changed["components"][0], initial["components"][0])
                self.assertEqual(changed["observations"], initial["observations"])
                self.assertEqual(project, initial)
                current = measure(changed)
                self.assertNotEqual(current["engine_input_hash"], reference["engine_input_hash"])
                self.assertIsNotNone(current["spots"][0]["rms_um"])
                if action["op"] != "stop":
                    self.assertNotEqual(current["spots"][0]["rms_um"], reference["spots"][0]["rms_um"])

    def test_signed_curvature_plane_and_polynomial_index(self):
        project = singlet()
        for limit in (15, 500):
            boundary = edit(project, surface_action("curvature", 1 / limit, "1/mm"))
            self.assertEqual(lens_model(boundary, "L1")["surfaces"][0]["radius_mm"], str(limit))
        curved = edit(project, surface_action("curvature", -0.025, "1/mm", "S2"))
        self.assertEqual(lens_model(curved, "L1")["surfaces"][1]["radius_mm"], "-40")
        plane = edit(curved, surface_action("curvature", 0, "1/mm", "S2"))
        self.assertNotIn("radius_mm", lens_model(plane, "L1")["surfaces"][1])
        self.assertIsNotNone(measure(plane)["spots"][0]["rms_um"])
        shape = edit(project, surface_action("a6", 2e-7, "mm^-5"))
        shape = edit(shape, surface_action("a4", -1e-5, "mm^-3"))
        front = lens_model(shape, "L1")["surfaces"][0]
        self.assertEqual(front["aspheric_coefficients"], ["-0.00001", "0.0000002"])

    def test_glass_substitution_requires_refocusing(self):
        project = singlet()
        silica = edit(project, lens_action("glass", "FUSED-SILICA"))
        self.assertEqual(edit(silica, lens_action("glass", "N-BK7")), project)
        self.assertEqual(lens_model(silica, "L1")["media"], ["FUSED-SILICA"])
        recovered = edit(silica, surface_action("radius", 41, "mm"))
        self.assertGreater(measure(silica)["spots"][0]["rms_um"], 370)
        self.assertLess(measure(recovered)["spots"][0]["rms_um"], 3)
        self.assertEqual(project["observations"], recovered["observations"])

    def test_zero_curvature_resets_aspheric_shape_to_a_plane(self):
        flat = surface_action("curvature", 0, "1/mm")
        expected = edit(singlet(), flat)
        for action in (surface_action("conic", -1, "1"), surface_action("a4", 5e-5, "mm^-3"),
                       surface_action("a6", 5e-7, "mm^-5")):
            with self.subTest(action=action):
                shaped = edit(singlet(), action)
                self.assertEqual(edit(shaped, flat), expected)

    def test_fractional_stop_preserves_minimum_gap(self):
        for z in (0.1 + 0.2, -0.3, math.nextafter(1.0, 2.0)):
            start = edit(singlet(), {"op": "stop", "element": "stop", "value": z, "unit": "mm"})
            action = lens_action("gap", 2, after="stop", unit="mm")
            shifted = edit(start, action)
            lens = named(shifted["components"], "instance_id", "L1")
            gap = Decimal(str(lens["nominal_pose"]["position_mm"][2])) - Decimal(str(z))
            self.assertGreaterEqual(gap, 2)
            self.assertAlmostEqual(float(gap), 2)
            self.assertEqual(edit(shifted, action), shifted)
            with self.assertRaises(ValueError):
                edit(start, action | {"value": math.nextafter(2.0, 0.0)})

    def test_gap_follows_stop_and_is_absolute(self):
        project = edit(singlet(), {"op": "stop", "element": "stop", "value": -1.5, "unit": "mm"})
        gap = lens_action("gap", 6, unit="mm", after="stop")
        shifted = edit(project, gap)
        lens = named(shifted["components"], "instance_id", "L1")
        self.assertEqual(lens["nominal_pose"]["position_mm"][2], 4.5)
        self.assertEqual(edit(shifted, gap), shifted)

    def test_reject_invalid_units_bounds_references_and_geometry(self):
        project = singlet()
        for action in (
            surface_action("curvature", 0.02, "mm"),
            surface_action("curvature", 0.001, "1/mm"),
            surface_action("a4", 1e-5, "mm^-5"),
            surface_action("a6", 1e-4, "mm^-5"),
            surface_action("conic", 4, "1"),
            lens_action("thickness", -1, unit="mm"),
            lens_action("thickness", 0.5, unit="mm"),  # surfaces intersect inside the clear aperture
            lens_action("gap", 1.9, after="stop", unit="mm"),
            lens_action("gap", 4, after="axis", unit="mm"),
            lens_action("glass", "unknown"),
            lens_action("glass", "N-BK7", unit="mm"),
            {"op": "stop", "element": "axis", "value": 0, "unit": "mm"},
            {"op": "stop", "element": "stop", "value": 3, "unit": "mm"},
        ):
            with self.subTest(action=action), self.assertRaises(ValueError):
                edit(project, action)
            self.assertEqual(project, singlet())

    def test_underfilled_pupil_has_no_aperture_spot(self):
        project = singlet()
        project["components"][0]["source_model"]["waist_radius_mm"] = 0.04
        result = measure(project)
        self.assertTrue(result["complete"])
        self.assertEqual(result["spots"][0]["pupil"], "LAUNCH_DISC")
        self.assertIsNone(result["spots"][0]["rms_um"])
