# Westward simulator 0.13.308

The simulator comes from the team's self-drive source at commit `1782c055c8ba7902673f6d0115302c50eeb29402`. The original city, traffic, camera driver, supervision and R850 modules predate this Halo port. The simulator is a reconstruction and includes [map data and attribution](public/data/SOURCES.md). The evaluation snapshot includes the camera runtime, controllers, recorder and dataset builders. The Halo head experiment changes no geometry, control schedule or traffic rules.

The original labeled camera sheets and review evidence are distributed with the dataset. The collection pipeline runs through `episodes.py`, `branch_decisions.py`, `focused_decisions.py`, `contrast_data.py`, `lane_decisions.py` and `flow_decisions.py` under `training/d1`. Creating the historical episodes again requires the original trajectories. The supplied sheets suffice to regenerate the frozen features and targets. See the [recipe](../README.md).
