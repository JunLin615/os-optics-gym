"""Resource and optical reports over fresh or replayed search dialogues."""

from ..curriculum.tasks import fits_spacer
from ..imaging.baseline import peak
from ..imaging.design import optical_order
from ..records import require


def usage(record):
    """Reconcile the policy work meter. Partial studies pay the ceiling once."""
    remaining = dict(record["session"]["limits"])
    work = dict(edits=0, paraxial=0, aperture=0, kit_trials=0, kit_verify=0,
                kit_geometry=0, failed_reservations=0)
    detail = dict(calls=0, work=0, failed_calls=0, failed_work=0,
                  invalid_trials=0, cache_hits=0)
    for tool in record["conversation"]["messages"][2::2]:
        reply = tool["content"]
        cost = reply["cost"]
        name = tool["name"]
        require(cost["calls"] == 1, "Uncharged decision")
        for key, value in cost.items():
            remaining[key] -= value
            detail[key] += value
        require(remaining == reply["observation"]["remaining"], "Budget changed")
        units = cost["work"]
        if not reply["ok"]:
            detail["failed_calls"] += 1
            detail["failed_work"] += units
        if name in ("measure", "submit"):
            work["aperture"] += units
        elif name == "paraxial":
            work["paraxial"] += units
        elif name == "edit":
            work["edits"] += units
        elif name == "optimize" and units and reply["error"] == "tool_failure":
            # A Kit commit can fail after the study refund. There is no
            # breakdown in this reply. Use the remaining meter debit once.
            require(reply["result"] is None and not reply["ok"]
                    and reply["observation"]["terminal"] == "unrecoverable_error",
                    "Unexpected optimization failure")
            work["failed_reservations"] += units
        elif name == "optimize" and units:
            study = reply["result"]["study"]
            if study.get("charged_ceiling"):
                require(units == study["work_ceiling"], "Incomplete study reservation")
                work["failed_reservations"] += units
            else:
                counts = study["proxy"]["counts"]
                trials = study["proxy"]["trials"]
                verify = counts["verification_evaluations"]
                require(len(trials) == counts["evaluations"]
                        and len(trials) + verify == study["work"]["kit"], "Missing Kit trials")
                work["kit_trials"] += len(trials)
                work["kit_verify"] += verify
                work["kit_geometry"] += study["work"]["geometry"]
                work["aperture"] += study["work"]["imaging"]
                detail["invalid_trials"] += sum(not t["valid"] for t in trials)
                detail["cache_hits"] += counts["cache_hits"]
        require(sum(work.values()) == detail["work"], "Unaccounted search cost")
    return detail | work


def outcome(brief, project, reading):
    """Keep the actual constraints alongside RMS, including sharp mechanical misses."""
    goals = brief["goals"]
    rays = reading["available"] and all(
        len(s["rays_arrived"]) == 2 and s["rays_arrived"][-1] >= goals["min_fine_rays"]
        for s in reading["evidence"]["spots"])
    rms = peak(reading["evidence"]) if reading["available"] else None
    checks = {"spot": rms is not None and rms <= goals["max_rms_um"], "aperture": rays,
              "count": len(optical_order(project)) - 1 == goals["lens_count"],
              "spacer": fits_spacer(brief, project)}
    require(goals["L1_glass"] is None and all(checks.values()) == reading["meets"],
            "Inconsistent lesson or missing constraint")
    return {"meets": reading["meets"], "worst_um": rms, "failed": [k for k, v in checks.items() if not v]}
