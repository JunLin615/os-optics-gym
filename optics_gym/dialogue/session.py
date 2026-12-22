"""Use the G4 tool dispatcher and Kit history on a private G8 selection."""

from copy import deepcopy
from dataclasses import asdict
from decimal import localcontext
from hashlib import sha256

import os_optics_kit as kit
from os_optics.local import load_project, paraxial_analysis

from ..checkpoint import ROOT, prescription_context
from ..curriculum.tasks import fits_spacer, generate, permitted
from ..imaging.agent import Agent, Refused, expect
from ..imaging.design import optical_order
from ..imaging.history import History
from ..records import digest, identifier, integer, require


class LessonAgent(Agent):
    """Keep G4's frozen recipe intact. Initialize its dispatcher with a verified lesson."""

    def __init__(self, spec, split, *, policy, seed=0, calls=16, work=32, first_order=False):
        require(type(first_order) is bool, "Expected a boolean first-order option")
        self._first_order = first_order
        require(integer(calls, minimum=1) and calls <= 64, "Expected 1–64 calls")
        require(integer(work, minimum=1) and work <= 256, "Expected 1–256 work units")
        require(identifier(policy) and integer(seed, minimum=0), "Invalid policy or seed")
        require(kit.__version__ == "0.9.0", "Use the pinned Kit wheel")
        lesson = generate(spec, split)
        require(lesson["status"] == "verified", "Unresolved lesson")
        self._brief = deepcopy(lesson["brief"])
        self._brief_id = digest(self._brief)
        self._remaining = {"calls": calls, "work": work}
        origin = lesson["origin"]
        self._header = {
            "schema": "gym.lesson-session.v1", "spec": asdict(spec), "split": split,
            "policy": policy, "seed": seed, "limits": dict(self._remaining),
            "brief_sha256": self._brief_id, "kit_version": kit.__version__,
            "engine_build": lesson["witness"]["evidence"]["engine_build"],
            "source": {k: origin[k] for k in ("root_sha256", "template_sha256", "license")},
            "pins_sha256": {k: sha256((ROOT / f"tools/{k}-requirements.txt").read_bytes()).hexdigest()
                            for k in ("native", "imaging", "agent")},
        }
        self._tree = History(self._brief["initial"])
        self._used_ids = set(optical_order(self._brief["initial"]))
        self._readings = {}
        self._steps = []
        self._terminal = None
        self._cursor = digest({"brief": self._brief_id, "limits": self._remaining,
                               "root": self._tree.current, "policy": policy, "seed": seed})
        if first_order:
            self._header["extensions"] = ["paraxial-v1"]
            self._cursor = digest({"parent": self._cursor, "extensions": self._header["extensions"]})
        self._closed = False

    @property
    def brief(self):
        return deepcopy(self._brief)

    def dispatch(self, command):
        with localcontext(prescription_context()):
            return super().dispatch(command)

    def _invoke(self, tool, args):
        if tool == "paraxial" and self._first_order:
            expect(not args, "invalid_args")
            self._spend(1)
            project = self._tree.project()
            request = {"components": optical_order(project)[1:],
                       "wavelength_nm": self._brief["field"]["wavelength_nm"]}
            try:
                system = paraxial_analysis(load_project(project), request)["system"]
            except (ArithmeticError, ValueError):
                raise Refused("paraxial_failed") from None
            return {**self._tree.identity(self._tree.current), **request,
                    "input_z_mm": system["input_plane_mm"][2],
                    "output_z_mm": system["output_plane_mm"][2], "abcd": system["abcd"]}
        if tool == "edit" and args.keys() == {"action"} and not permitted(self._brief, args["action"]):
            self._spend(1)
            raise Refused("invalid_edit")
        return super()._invoke(tool, args)

    def _record(self, project, evidence):
        reading = super()._record(project, evidence)
        reading["meets"] = reading["meets"] and fits_spacer(self._brief, project)
        return reading

    def _study(self, tool, args):
        target = {"op": "radius", "element": args.get("element"), "surface": args.get("surface")}
        expect(permitted(self._brief, target), "invalid_args")
        if tool == "optimize" or fits_spacer(self._brief, self._tree.project()):
            return super()._study(tool, args)
        # Tolerance varies only radius. Every sample inherits this failed spacer,
        # including partial samples returned in a study failure.
        try:
            result = super()._study(tool, args)
        except Refused as exc:
            if exc.result:
                _reject_samples(exc.result["study"])
            raise
        _reject_samples(result["study"])
        return result


def _reject_samples(study):
    for sample in study.get("samples", ()):
        sample["meets"] = False
    if "met" in study:
        study["met"] = 0
