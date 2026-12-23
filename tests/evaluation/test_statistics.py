"""Analytic examples for clustered optical comparisons. No final designs are generated."""

import unittest

from optics_gym.evaluation.statistics import paired


def case(source, wavelength, direction, a, b, *, underfilled=False):
    def outcome(value, met):
        if value is None:
            return None
        failed = [] if met else ["aperture"] if underfilled else ["spacer"]
        return {"worst_um": value, "meets": met, "failed": failed}

    return {"spec": {"source": source}, "wavelength_nm": wavelength,
            "runs": {"a": {"outcome": outcome(a, direction > 0)},
                     "b": {"outcome": outcome(b, direction < 0)}}}


class PairedContrasts(unittest.TestCase):
    def test_keep_the_family_and_all_replicas_of_a_wavelength_together(self):
        # X draws 500 twice, both once in either order, or 620 twice.
        # Y is present exactly once in every sample.
        rows = [case("x", 500, 1, 10, None), case("x", 500, 1, 10, 12),
                case("x", 620, -1, 9, 4), case("y", 550, 1, 7, 4)]
        result = paired(rows, "a", "b")
        self.assertEqual(result["draws"], 4)
        self.assertEqual((result["left_only"], result["right_only"]), (3, 1))
        self.assertEqual(result["success"], {"pairs": 4, "delta": .5, "defined_draws": 4,
                                              "percentiles": [-1 / 3, 1.]})
        self.assertEqual(result["worst_um"], {"pairs": 3, "delta": 2., "defined_draws": 4,
                                               "percentiles": [-1 / 3, 13 / 3]})

    def test_only_paired_full_aperture_spots_contribute_to_the_rms_contrast(self):
        rows = [case("x", 500, 1, 14, 1, underfilled=True), case("x", 620, -1, 10, 8)]
        result = paired(rows, "a", "b")
        self.assertEqual(result["success"]["pairs"], 2)
        self.assertEqual(result["worst_um"], {"pairs": 1, "delta": 2., "defined_draws": 3,
                                               "percentiles": [2., 2.]})
        self.assertIsNone(paired(rows[:1], "a", "b")["worst_um"]["percentiles"])
        self.assertIsNone(paired([], "a", "b")["success"]["delta"])

    def test_full_design_nearest_ranks(self):
        # Counts of observations differ between wavelength blocks. The
        # 19th and 711th ordered draws follow from multinomial weights.
        rows = [case("x", 550, 1, 8, None), case("x", 550, 1, 10, 7),
                case("x", 500, 0, 23, 36), case("x", 620, -1, 14, 6),
                case("x", 620, 1, 13, 9), case("x", 620, -1, 9, 11),
                case("y", 550, -1, None, 14), case("y", 500, 0, None, None),
                case("y", 620, -1, 62, 11), case("y", 620, 0, 91, 90)]
        result = paired(rows, "a", "b")
        self.assertEqual(result, paired(rows[::-1], "a", "b"))
        self.assertEqual(result["draws"], 27**2)
        self.assertEqual(result["success"]["percentiles"], [-5 / 11, 2 / 5])
        self.assertEqual(result["worst_um"]["percentiles"], [-23 / 3, 156 / 11])
