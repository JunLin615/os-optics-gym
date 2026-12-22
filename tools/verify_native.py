"""Optional OS Engine compatibility check. See fixtures/focus/README.md."""

from os_optics import __version__
from os_optics.local import load_project, run_optical_project

from optics_gym import Episode


def main():
    if __version__ != "0.18.0":
        raise ValueError("Use the pinned os-optics 0.18.0 wheel")
    episode = Episode()
    for position, expected in [(100, "UNMET"), (105, "MET")]:
        if position != 100:
            episode.move_lens(position)
            episode.submit()
        run = run_optical_project(load_project(episode.project))
        target, = run.result.targets
        if (not run.summary()["execution"]["complete"] or target.target_id != "spot"
                or target.assessment != expected or target.unit != "mm"):
            raise ValueError(f"Unexpected local result at {position} mm: {target}")
        print(f"Lens at {position} mm. Simulated radius {target.value:.8f} mm ({expected}).")


if __name__ == "__main__":
    main()
