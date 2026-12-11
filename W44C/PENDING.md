# Pending items

Noted 11 Dec 2026, after replacing sensor 13 with sensor 23.

- [ ] **Retrain the model for sensor 23** (`python W44C/trainingScripts/train_sensor_model.py`; back up `data/models/sensor/` first).
  Until then, AI mode shows sensor 23 with old sensor 13 values from 8 Dec. Raw mode is fine.
- [ ] **Update the trend-average functions** in `flows.json` (Main tab, nodes `T`, `H`, `COO`): change `13` to `23` in the `SENSORS` list.
  Not urgent: the average currently covers 12 sensors instead of 13.

## Optional

- [ ] `static/room3d.html` (the 3D room page) is not tracked in git; add it as an exception in `.gitignore` if it should be.
