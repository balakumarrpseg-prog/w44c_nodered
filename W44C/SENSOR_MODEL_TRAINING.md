# Sensor Prediction Model: Predicting Room Conditions from Key Sensors

## 1. Objective

The room is monitored by a network of low-cost environmental sensors that report
temperature (T, °C), relative humidity (H, %) and CO₂ concentration (Co2, ppm).
Instead of relying on every sensor, a small subset of **key sensors** is used to
estimate the readings of the **other sensors**. The goal is a model that, given the
current readings of the key sensors, predicts T, H and Co2 at the remaining sensor
locations. The predictions feed the same heatmap pipeline as real measurements, so
real and predicted fields can be compared.

- **Mapped sensors:** 13 sensors with known coordinates (`data/SensorInfoRaw.csv`):
  5, 7, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21
- **Key sensors (now):** 7, 16, 17, 21, chosen by the search in section 3
  (originally 5, 7, 9, 11, chosen by position)
- **Predicted sensors:** 5, 9, 11, 14, 15, 18, 19, 20 (sensor 13 has no model, see section 10)

## 2. Data

| Item | Value |
|---|---|
| Source | Sensor log files (`trainingData/*.csv`), one reading per row |
| Columns | `timestamp, device, temp, hum, co2, bat` |
| Period | 28 Oct 2026 – 7 Dec 2026 (about 6 weeks) |
| Size | 387,027 readings in 53 files from 23 devices (21 originally; devices 22 and 23 appeared later and are not mapped) |
| Logging | about one reading per sensor every 3 minutes (sensors are not synchronised) |

**Cleaning.** Device names such as `NWS5` are converted to the sensor number 5.
Readings outside plausible ranges are discarded as sensor glitches (the raw log
contains, for example, temperatures of 2 °C):

| Quantity | Accepted range |
|---|---|
| Temperature | 10 – 35 °C |
| Humidity | 15 – 100 % |
| CO₂ | 350 – 5000 ppm |

**Time alignment.** Sensors report at slightly different moments, so readings are
grouped into **5-minute bins** (mean per sensor per bin). Each bin becomes one
training sample. A sample is usable only if **all four key sensors** have a reading
in that bin, which leaves **7,910 samples** for the current key set. Wider bins
(10 and 15 minutes) were tested on an earlier, smaller data set and gave fewer samples
and fewer sensors with enough data, so 5 minutes was kept.

## 3. Choosing the key sensors

The first key set (5, 7, 9, 11) was chosen by position. To choose it from the data,
every combination of k sensors (k = 2 to 6) out of the 13 mapped sensors was tested
(`trainingScripts/select_key_sensors.py`; 4,082 combinations in total, 715 of them for k = 4).

**Method**
- The readings of the key sensors predict all other sensors with ridge regression
  (inputs: T and H of the key sensors; CO₂ was left out because it carries no shared
  signal, see section 7).
- **Blocked cross-validation:** the time line (28 Oct – 7 Dec) is cut into 5 consecutive
  blocks; each block is predicted by a model trained on the other four.
- **Score:** for every sensor and quantity the error is divided by that sensor's natural
  spread (std), so T and H are comparable (0 = perfect, 1 = no better than the sensor's
  average). The score is the average over **all 13 sensors**, where a key sensor counts
  as 0 because it is measured directly. Lower is better.
- Also reported: the error in real units over the non-key sensors, and the **coverage**,
  the share of time bins in which all key sensors report together.

**Results.** Best combination for each number of key sensors (error over the non-key
sensors):

| Key sensors | Best combination | T error (°C) | H error (%) | Coverage |
|---|---|---|---|---|
| 2 | 15, 21 | 0.136 | 0.631 | 80 % |
| 3 | 16, 20, 21 | 0.106 | 0.503 | 78 % |
| **4** | **7, 16, 17, 21** | **0.084** | **0.426** | 71 % |
| 5 | 5, 9, 16, 18, 21 | 0.074 | 0.369 | 59 % |
| 6 | 5, 7, 9, 16, 18, 21 | 0.062 | 0.347 | 55 % |

There is no sharp optimum: each additional key sensor lowers the error by about 20 %
at first and about 10 % later. Four was kept as a compromise.

For four key sensors the original set (5, 7, 9, 11) ranks **246 of 715**
(T error 0.132 °C, H error 0.679 %, coverage 67 %). The selected set (7, 16, 17, 21)
lowers the error by about **36 % (T) and 37 % (H)**.

**Observations and cautions**
- Sensor 21 (top-left corner, the hardest sensor to predict) is in all of the top 20
  combinations; measuring it directly removes the largest single error. Part of its
  "difficulty" may be a calibration offset of that sensor rather than a feature of the room.
- The top combinations are close together (the differences between ranks 1 and 8 are
  smaller than the spread between validation blocks), so they should be regarded as
  equivalent. The best combination without sensor 21 (7, 9, 16, 20) lowers the error
  relative to the original set by only 9 % (T) and 13 % (H), but has higher coverage (79 %).
- The ranking was chosen on the same data it was scored on, so the real gain may be
  somewhat smaller. It is confirmed with the live comparison (section 9).
- Key sensors are positioned along the walls in the original set (5, 7, 9, 11). The
  selected set (7, 16, 17, 21) covers the left side, the corner and the centre right.

## 4. Model formulation

- **Inputs (12 features):** T, H and Co2 of each of the 4 key sensors.
- **Outputs:** T, H or Co2 of one target sensor.
- **Structure:** one separate model for every (target sensor, quantity) pair,
  i.e. 8 sensors × 3 quantities = **24 models**. Separate models allow each target to
  use all samples in which *it* has a reading, even when other targets are missing.
  Between 6,404 and 7,293 samples were available for training each model.

Two regressors were fitted for each pair:

1. **Ridge regression** (linear, L2 penalty, α = 1.0): simple and robust.
2. **Random forest** (200 trees, minimum 3 samples per leaf): captures non-linear relationships.

The better of the two on the validation set (lowest mean absolute error) is selected
for each pair, then **refitted on all data** before saving, so the stored model has
also seen the most recent days.

## 5. Validation

A **time-based split** is used instead of a random one. The **last 2 days**
(from 5 Dec 17:05) are held out for validation (345 to 490 samples per model) and
everything earlier is used for training. Random splitting would put neighbouring
5-minute samples in both sets and overstate accuracy; the time split measures
performance on days the model has not seen.

Every model is compared with a **baseline**: predicting the target as the plain
average of the same quantity over the four key sensors. The error metric is the
**mean absolute error (MAE)** in the unit of the quantity, i.e. the average size of
the difference between predicted and real value.

## 6. Results

MAE on the held-out 2 days, averaged over the 8 predicted sensors:

| Quantity | Baseline MAE | Model MAE | Spread of true values (std) | Model error vs baseline |
|---|---|---|---|---|
| Temperature | 0.31 °C | **0.041 °C** | 0.75 °C | −87 % |
| Humidity | 1.33 % | **0.35 %** | 4.90 % | −74 % |
| CO₂ | 57.0 ppm | **54.2 ppm** | 69.2 ppm | −5 % |

Selected model type: temperature mostly random forest (7 of 8 sensors); humidity
random forest for 4 and ridge regression for 4 sensors; CO₂ ridge regression for all 8.
Per-sensor results are stored in `data/models/sensor/metrics.csv`. Humidity is
predicted worst for sensor 18 (0.52 %) and best for sensor 14 (0.26 %); temperature
errors are between 0.02 °C (sensor 15) and 0.06 °C (sensor 9).

**Effect of the data and of the key sensors.** The results above cannot be compared
directly with those of the first model (key sensors 5, 7, 9, 11, three weeks of data:
T 0.10 °C, H 0.59 %, CO₂ 52.9 ppm), because the validation days, the predicted sensors
and the amount of training data all differ. The like-for-like gain from the new key set
is the one in section 3 (about 36 % for T and H, same folds, same data). On the earlier
data, adding two more weeks (1,032 to 3,689 samples) lowered the humidity error by about
31 % and left temperature and CO₂ almost unchanged.

**Interpretation**
- **Temperature and humidity** are predicted well: the errors are far below the natural
  spread between sensors.
- **CO₂** is barely better than the baseline. This is not a failure of the model, see
  section 7.

The model MAE is the best of two candidates chosen on the same validation data, so it is
slightly optimistic. An independent check is possible with the prediction log
(`ai_logs/`) compared with the real readings (`compare_sensor_model.py`).

## 7. CO₂ is dominated by sensor noise

The CO₂ prediction error (about 54 ppm) is close to the noise of the sensors themselves:

- The short deviations of CO₂ from a ±15 minute median are **uncorrelated between sensors**
  (average pairwise correlation 0.00, none above 0.3). Real changes in the room would
  appear at several sensors together.
- Every sensor behaves alike: about 18 % of its readings deviate by more than 80 ppm from
  the surrounding median, and 83–87 % of these deviations last a single 5-minute bin.
- Consecutive readings of one sensor differ by about 50 ppm (median), while the sensors
  differ from each other by about 30 ppm at the same moment.
- Even the CO₂ levels themselves are uncorrelated between sensors: the room was uniform,
  with a median of 408 ppm, and each sensor fluctuated independently around it.

So there was no spatial CO₂ signal to predict; a prediction near the background level is
as close to the truth as the sensors can show. This also means the training period
contains no real CO₂ events (people, poor ventilation), so the CO₂ model has not been
tested in such conditions. CO₂ predictions should be treated as low confidence.

## 8. Further experiments (not in the production model)

`trainingScripts/experiment_sensor_model.py` tested, on the earlier key set and data up to 20 Nov, whether
the model improves with time features (time of day, weekend) and trend features (the key
sensors' 15 and 30 minute averages), and with a smoothed (15 or 30 minute average) target.
Errors against the real readings:

| Quantity | Current inputs | + time | + time + trend |
|---|---|---|---|
| Temperature MAE (°C) | 0.104 | 0.097 | **0.091** |
| Humidity MAE (%) | 0.606 | 0.543 | **0.526** |
| CO₂ MAE (ppm) | 52.8 | 52.6 | 52.7 |

Time and trend features lower the T and H errors by about 12–13 % (R² from 0.88 to 0.92
for T and from 0.956 to 0.968 for H); CO₂ does not change. A smoothed target gave no
benefit against the real readings. For CO₂ the error against the smoothed readings looks
better (22–31 ppm), but only because a smoother target is easier to match; the R² against
the real readings stays at about 0.

## 9. Using the model

| Step | Command | Result |
|---|---|---|
| Choose key sensors | `python W44C/trainingScripts/select_key_sensors.py` | ranking and plot in `data/experiments/` |
| Floor map | `python W44C/trainingScripts/plot_sensor_map.py [--key 7,16,17,21]` | `data/sensor_map.png` |
| Train | `python W44C/trainingScripts/train_sensor_model.py [--data FOLDER]` | `data/models/sensor/model.joblib`, `metrics.csv` |
| Predict (live) | `python W44C/predict_sensor_model.py` | JSON with key inputs and predictions |
| Update map data | `python W44C/updateSensorInfoAI.py` | writes `SensorInfoAI.csv`, copies to `SensorInfo.csv`, appends to `ai_logs/` |
| Compare with real data | `python W44C/compare_sensor_model.py [--plot] [--timeseries]` | error per sensor, csv and plots in `data/sensorPrediction/` |

In the update file, key sensors carry their own measured values and all other sensors
carry predictions. The heatmap scripts read `SensorInfo.csv`, so the choice between real
and predicted data is made only by which update script runs. The key sensors are defined
by the `key` column of `data/SensorInfoRaw.csv`; after changing it, the model must be
retrained. To retrain with new data, run the training command with `--data` pointing to
the folder with the new logs; nothing else needs to change.

## 10. Limitations and future work

- **Limited conditions:** the data comes from about 6 weeks with a uniform room and no
  CO₂ events. The model and the key sensor choice are valid for those conditions.
- **Key sensor choice is not yet confirmed:** it was selected and scored on the same data.
  The live comparison against the real sensors is still to be done over a longer period.
- **Stale key sensors:** if a key sensor stops reporting, the latest available reading is
  still used. A freshness check is planned. Coverage of the selected key set is 71 % of
  time bins, so predictions are not always possible.
- **Sensor 13:** it had no readings in the last validation window (apparently offline), so
  no model was trained for it. It will be included again once it reports.
- **No time features yet:** the experiment in section 8 indicates about 12 % lower
  error for T and H; it has not been added to the production model.
- **Layout dependence:** the models are valid only for the current sensor positions and
  room; they must be retrained after any change.
- **CFD:** a CFD model is not yet used in the prediction. The planned integration is to run
  several CFD scenarios, extract the typical spatial patterns, and reconstruct the whole
  field from the key sensor readings (also for positions without sensors), validated
  against the measurements.
