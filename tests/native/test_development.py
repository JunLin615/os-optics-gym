import json
import unittest
from unittest.mock import patch

from optics_gym import checkpoint
from optics_gym.project import FOCUS
from tools import verify_native

SOURCES = {"os-optics": {"version": "0.18.0", "commit": "a" * 40}}


class DevelopmentEvidenceTests(unittest.TestCase):
    def test_development_readings_are_marked_and_never_match_the_recording(self):
        with patch.object(verify_native, "sources", return_value=SOURCES):
            with self.assertRaisesRegex(ValueError, "--development"):
                verify_native.simulate(FOCUS)
            reading = verify_native.simulate(FOCUS, SOURCES)
        saved = json.loads(FOCUS.readings.read_bytes())
        self.assertEqual(reading["development"], SOURCES)
        self.assertNotEqual(reading["schema"], saved["schema"])
        self.assertNotIn("requirements_sha256", reading)
        self.assertEqual([s["lens_z_mm"] for s in reading["samples"]], [s["lens_z_mm"] for s in saved["samples"]])

    def test_a_run_on_development_sources_has_other_inputs(self):
        with patch.object(checkpoint, "sources", return_value={}):
            exact = checkpoint.inputs()
        with patch.object(checkpoint, "sources", return_value=SOURCES):
            self.assertEqual(checkpoint.inputs(), exact | {"development": SOURCES})
        self.assertNotIn("development", exact)


if __name__ == "__main__":
    unittest.main()
