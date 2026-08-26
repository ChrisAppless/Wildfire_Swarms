"""Run a fire episode in an interactive window, watching the front advance."""
import argparse
import time

import matplotlib
matplotlib.use("TkAgg")

from wildfire_swarm.config import SIM_CONFIG, build_sim, load_config
from wildfire_swarm.firesim.render import LiveView


def main():
    """Step the fire in real time, with one scripted water drop on the way."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=SIM_CONFIG)
    args = p.parse_args()

    conf = load_config(args.config)
    sim, drop = conf["simulation"], conf["water_drop"]
    fs, ignition = build_sim(conf)
    view = LiveView(fs, sim_hours=sim["sim_time_hours"], ignition=ignition)

    dropped = False
    for _ in range(sim["sim_time_hours"] * 60 // sim["min_per_step"]):
        start = time.perf_counter()
        if not dropped and fs.t >= drop["hours"] * 60:
            fs.pour_water(drop["row"], drop["col"], radius_m=drop["radius_m"])
            dropped = True
        fs.advance(sim["min_per_step"])
        view.update()
        time.sleep(max(0.0, 1 / sim["tick_per_sec"]
                       - (time.perf_counter() - start)))

    view.finish()


if __name__ == "__main__":
    main()
