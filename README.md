# wildfire-swarm

An RL-controlled drone swarm that limits the spread of wildfires by dropping
water ahead of the fire front. Fire behaviour comes from the
[pyretechnics](https://github.com/pyregence/pyretechnics) simulation on
procedurally generated landscapes.

## Layout

- `src/wildfire_swarm/firesim/` — landscape generation, fire spread, rendering
- `src/wildfire_swarm/env/` — drone dynamics + PettingZoo parallel environment
- `src/wildfire_swarm/policies/` — hand-coded baselines and checkpoint loading
- `src/wildfire_swarm/actor.py` — shared fine/coarse/vector policy network
- `src/wildfire_swarm/marl.py` — BenchMARL task wiring the env to MAPPO
- `src/wildfire_swarm/critic.py` — agent-conditioned centralized value network
- `scripts/` — every entry point (simulation, training, rollout, evaluation)
- `configs/` — the default task, frozen validation/benchmark sets, and sim config
- `runs/` — training output (gitignored)
- `docs/` — assignment description and lecture notes
- `VALIDATION.md` — frozen development-set protocol and recorded baselines

## Usage

```sh
uv sync                                  # install dependencies
uv run python scripts/simulate.py        # live fire run, no drones
uv run python scripts/summary.py         # save the report environment overview
uv run python scripts/train.py           # train MAPPO (BenchMARL) -> runs/
uv run python scripts/watch.py           # watch a policy fly (default: scripted)
uv run python scripts/watch.py --policy runs/<run>/checkpoints/checkpoint_<n>.pt
uv run python scripts/evaluate.py none scripted   # compare policies over seeds
uv run python scripts/evaluate.py none scripted --config configs/validation.yaml \
  --episodes 64 --terms --csv validation_results.csv
```

Every script takes `--config` (default `configs/default.yaml`). Drone actions
are normalized desired x/y velocity and drop intent. Positive drop intent
releases water; otherwise a drone automatically refills while over water.
The shared actor separately encodes a fine local map, a coarse regional map,
and each drone's vector features. Both maps expose fire state, water, wetness,
elevation, spread threat, swarm occupancy, and explicit vegetation/fuel type.
The centralized critic receives the same fuel categories over its full global
map, pooled as ground-type proportions in each critic cell.
