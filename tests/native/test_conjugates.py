from copy import deepcopy
from dataclasses import replace
import json
import math
import unittest

from os_optics.local import EvaluationSession, load_project, trace_system_pupil

from optics_gym.curriculum.families import FAMILIES, check_partition
from optics_gym.curriculum.tasks import Lesson, apply, generate, verify
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import meets
from optics_gym.records import canonical, digest


class ConjugateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = Lesson("relay", "focus", 0)
        cls.task = generate(cls.spec, "train")

    def test_relay_rays_match_independent_finite_point_launch(self):
        project = self.task["witness"]["project"]
        paths = EvaluationSession().evaluate(load_project(project), outputs=["ray_paths"]).ray_paths
        points = self.task["brief"]["object"]["points_mm"]
        self.assertEqual(points["axis"], [0, 0, -170])
        self.assertAlmostEqual(points["edge"][0], -170 * math.tan(math.radians(1.5)))
        # Replace each wavefront probe by its physical object point. Launch
        # through the very same intercepts on the front stop with the Engine.
        exact = deepcopy(project)
        exact["system_aperture"] = {"kind": "ENTRANCE_PUPIL_DIAMETER", "value": 6,
                                    "object_conjugate": "FINITE", "entrance_pupil_z_mm": 0,
                                    "primary_wavelength_nm": 550}
        for part in exact["components"]:
            if part["optical_role"] == "source":
                part["nominal_pose"]["position_mm"] = points[part["instance_id"]]
                part["source_model"].update(waist_position_mm=0., waist_radius_mm=1.)
        self.assertEqual({p.path_id for p in paths.paths}, {"axis#0", "edge#0"})
        for path in paths.paths:
            key = path.path_id.split("#")[0]
            self.assertEqual(len(path.pupil_rays), 96)
            pupil = [(r.points_mm[1][0] / 3, r.points_mm[1][1] / 3) for r in path.pupil_rays]
            control = trace_system_pupil(load_project(exact), source_id=key, pupil_coordinates=pupil)
            for ray, sample in zip(path.pupil_rays, control["rays"], strict=True):
                self.assertEqual(sample["origin_mm"], points[key])
                self.assertLess(math.dist(sample["direction"], ray.directions[0]), 1e-12)
                hit, = sample["observations"]
                self.assertEqual(hit["observation_id"], "image")
                self.assertLess(math.dist((hit["u_mm"], hit["v_mm"]), ray.points_mm[-1][:2]), 1e-9)
        # Collimated sources at the same chief angles miss the fixed detector focus.
        far = deepcopy(project)
        for part in far["components"]:
            if part["optical_role"] == "source":
                part["source_model"].update(waist_position_mm=0., waist_radius_mm=1.)
        self.assertAlmostEqual(peak(measure(far)), 587.838732, delta=1e-5)

    def test_replay_positions_aperture_and_spot_change(self):
        for source, split, seed, expected in [
            ("relay", "train", 0, 8.10629331), ("objective", "train", 1, 4.57171061),
            ("telephoto", "validation", 2, 11.6920604),
        ]:
            with self.subTest(source=source):
                spec = Lesson(source, "focus", seed)
                task = generate(spec, split)
                brief = verify(json.loads(canonical(task)), spec, split)
                self.assertTrue(task["origin"]["license"].startswith("MIT License"))
                self.assertEqual(task["origin"]["root_sha256"], digest(task["origin"]["family"]))
                for private in ("origin", "split", "witness", "seed", "changes", "spec"):
                    self.assertNotIn(private, brief)
                initial = brief["initial"]
                self.assertFalse(meets(brief, initial, measure(initial)))
                action, = task["witness"]["actions"]
                with self.assertRaisesRegex(ValueError, "Variable"):
                    apply(brief, initial, action | {"surface": "S2"})
                submitted = apply(brief, initial, action)
                self.assertEqual(digest(submitted), task["origin"]["reference_sha256"])
                for key in ("components", "observations", "environment"):
                    self.assertEqual(initial[key], submitted[key])
                self.assertEqual(initial["observations"][0]["pose"]["position_mm"][2], brief["image_z_mm"])
                reading = measure(submitted)
                check_measurement(task["witness"]["evidence"], reading)
                self.assertTrue(meets(brief, submitted, reading))
                self.assertAlmostEqual(peak(reading), expected, delta=1e-5)
                self.assertEqual({s["rays_arrived"][-1] for s in reading["spots"]}, {4708})

    def test_ancestry_before_generation_and_held_out_refusal(self):
        check_partition(FAMILIES)
        self.assertEqual({f.split for f in FAMILIES}, {"train", "validation", "final"})
        alias = replace(FAMILIES[0], name="alias", split="validation")
        with self.assertRaisesRegex(ValueError, "across splits"):
            check_partition((*FAMILIES, alias))
        for family in FAMILIES:
            if family.split != "train":
                with self.assertRaises(ValueError):
                    generate(Lesson(family.name, "focus", 77), "train")
            if family.split == "final":
                with self.assertRaisesRegex(ValueError, "reserved"):
                    generate(Lesson(family.name, "focus", 0), "final")
        with self.assertRaises(ValueError):
            generate(Lesson("triplet", "focus", 0), "train")
        forgery = deepcopy(self.task)
        forgery["origin"]["family"]["split"] = "validation"
        forgery["origin"]["root_sha256"] = digest(forgery["origin"]["family"])
        with self.assertRaises(ValueError):
            verify(forgery, self.spec, "train")
        damaged = deepcopy(self.task)
        damaged["witness"]["actions"][0]["value"] += 1
        with self.assertRaises(ValueError):
            verify(damaged, self.spec, "train")
        for invalid in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                Lesson("relay", "focus", invalid)
