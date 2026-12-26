"""Run one fresh native closed-loop handoff in this standalone project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from integration_v2 import run_one
from task_factory import task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=85001)
    parser.add_argument("--family", choices=["nominal", "heavy", "obstacle"], default="nominal")
    parser.add_argument("--method", choices=["role_edge", "role_taylor", "role_minorant"],
                        default="role_minorant")
    parser.add_argument("--out", default="runs/demo")
    args = parser.parse_args()
    out = Path(args.out)
    if out.is_absolute() or ".." in out.parts:
        parser.error("--out must be a relative path inside this project")

    scenario = task(args.seed, args.family)
    scenario["settings"].update(packet_delay=.2, packet_ttl=3., radio_range=50.)
    scenario.update(support_floor=.02, release_deadline=32.,
                    certificate_budget_s=.1, contact_acceleration_bound=4.)
    folder = out / str(args.seed) / args.method
    result, _ = run_one(scenario, folder.as_posix(), args.method)
    print(json.dumps({"output": folder.as_posix(), "status": result["status"],
                      "complete": result["success"], "release_time": result["release_time"],
                      "native_steps": result["actual_dynamics_steps"],
                      "microstep_violations": result["native_microstep_violations"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
