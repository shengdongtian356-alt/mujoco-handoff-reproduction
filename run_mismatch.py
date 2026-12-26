"""Plant-only mismatch experiment used by the v14 paper revision."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import integration_v2
from plant_native_v2 import ContactWorld
from task_factory import task

PROFILES = {
    "nominal": {},
    "payload20": {"mass": 1.20},
    "low_friction25": {"friction": .75},
    "slow_actuators": {"steer_tau": 1.50, "effort_tau": 1.50, "wheel_rate": .80},
    "combined": {"mass": 1.15, "friction": .85, "steer_tau": 1.35,
                 "effort_tau": 1.35, "force": .90, "power": .90},
}


def scenario(seed: int) -> dict:
    if seed not in range(95001, 95007):
        raise ValueError("seed must be 95001 through 95006")
    sc = task(seed, "nominal")
    delay = [.20, .30, .40][(seed - 95001) % 3]
    floor = [.030, .035][(seed - 95001) // 3]
    sc["settings"].update(packet_delay=delay, packet_ttl=3., radio_range=50.)
    sc.update(support_floor=floor, release_deadline=32.,
              certificate_budget_s=.1, contact_acceleration_bound=4.)
    return sc


def run_one(seed: int, profile: str, proposal, out: Path):
    sc = scenario(seed)
    factors = PROFILES[profile]
    original = integration_v2.ContactWorld

    def plant_only(nominal_scenario):
        modified = copy.deepcopy(nominal_scenario)
        for parameter, factor in factors.items():
            modified["vehicle"][parameter] *= factor
        return ContactWorld(modified)

    integration_v2.ContactWorld = plant_only
    try:
        folder = out / str(seed) / profile
        result, proposal = integration_v2.run_one(
            copy.deepcopy(sc), folder.as_posix(), "role_minorant", proposal)
    finally:
        integration_v2.ContactWorld = original
    result.update(mismatch_profile=profile, plant_only_factors=factors,
                  controller_model="nominal")
    (Path(__file__).resolve().parent / folder / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return result, proposal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(95001, 95007))
    parser.add_argument("--out", default="runs/mismatch")
    args = parser.parse_args()
    out = Path(args.out)
    if out.is_absolute() or ".." in out.parts:
        parser.error("--out must be a relative path inside this project")
    seeds = [args.seed] if args.seed else list(range(95001, 95007))
    rows = []
    for seed in seeds:
        proposal = None
        for profile in PROFILES:
            result, proposal = run_one(seed, profile, proposal, out)
            rows.append({"seed": seed, "profile": profile, "status": result["status"],
                         "complete": result["success"],
                         "release_time": result["release_time"],
                         "peak_acceleration": result["peak_ground_acceleration"]})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    path = Path(__file__).resolve().parent / out / "aggregate_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
