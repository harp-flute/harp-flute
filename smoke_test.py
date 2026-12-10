#!/usr/bin/env python3
"""Drive a benchmark route with CARLA's BasicAgent to check a simulator installation."""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ogbench.carla.route_registry import find_route, list_routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    routes = parser.add_mutually_exclusive_group(required=True)
    routes.add_argument("--list-routes", choices=("bench2drive", "fail2drive", "all"))
    routes.add_argument("--route", help="Route name, filename, or ID")
    parser.add_argument("--adapter", type=int, default=0, help="CARLA Vulkan graphics adapter")
    parser.add_argument("--port", type=int, default=0, help="CARLA RPC port (0 selects automatically)")
    parser.add_argument("--display", type=int, default=0, help="Xvfb display number (0 selects automatically)")
    parser.add_argument("--steps", type=int, default=40, help="Maximum number of simulator ticks")
    parser.add_argument("--output", type=Path, default=Path("exp/smoke"))
    args = parser.parse_args()

    if args.list_routes:
        source = None if args.list_routes == "all" else args.list_routes
        for route in list_routes(source=source):
            print(f"{route.source}\t{route.town}\t{route.scenario_name}")
        return

    if not 0 <= args.port <= 65533:
        parser.error("--port must leave room for the simulator's two streaming ports")
    if args.display < 0:
        parser.error("--display must be nonnegative")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not (Path(os.environ.get("CARLA_ROOT", "")) / "CarlaUE4.sh").is_file():
        parser.error("Set CARLA_ROOT to the directory containing CarlaUE4.sh")

    # Bench2Drive resolves its weather table relative to the working directory.
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(Path(__file__).resolve().parent)

    from ogbench.carla.carla_utils import CarlaBench2DriveWrapper, load_carla_config
    from agents.navigation.basic_agent import BasicAgent

    route = find_route(args.route)
    config = load_carla_config()
    config.update(
        gpu_rank=args.adapter,
        port=args.port,
        x_display_num=args.display,
        checkpoint=str(output / f"{route.scenario_name}.json"),
        debug_checkpoint=str(output / f"{route.scenario_name}.txt"),
        traffic_manager_seed=0,
        max_episode_steps=args.steps,
        crash_stuck_steps=10**9,
    )
    env = CarlaBench2DriveWrapper(config, route=route.scenario_name)
    try:
        obs, _ = env.reset(seed=0)
        if not obs["image"].any():
            raise RuntimeError("The front camera returned a blank initial frame")
        ego = env._ego_actor()
        world = ego.get_world()
        world_map = world.get_map()
        driver = BasicAgent(ego, target_speed=20)
        driver.set_global_plan([
            (world_map.get_waypoint(transform.location), option)
            for transform, option in env.evaluator.route_scenario.route
        ])

        for step in range(1, args.steps + 1):
            control = driver.run_step()
            action = np.array([control.throttle - control.brake, control.steer], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            if info.get("error") or not np.isfinite(reward) or not obs["image"].any():
                raise RuntimeError(f"Invalid simulator result on tick {step}: {info.get('error')}")
            if terminated or truncated:
                break
        Image.fromarray(obs["image_viz"]).save(output / f"{route.scenario_name}.jpg")
        print(f"{route.source} {route.scenario_name} ({route.town}): {step} valid camera/control ticks")
    finally:
        env.close()


if __name__ == "__main__":
    main()
