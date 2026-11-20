# Sensor Prediction Model: Predicting Room Conditions from Key Sensors

## 1. Objective

The room is monitored by a network of low-cost environmental sensors that report
temperature (T, °C), relative humidity (H, %) and CO₂ concentration (Co2, ppm).
Instead of relying on every sensor, a small subset of **key sensors** is used to
estimate the readings of the **other sensors**. The goal is a model that, given the
current readings of the key sensors, predicts T, H and Co2 at the remaining sensor
locations. The predictions feed the same heatmap pipeline as real measurements, so
real and predicted fields can be compared.

- **Key sensors:** 5, 7, 9, 11
- **Predicted sensors:** 13, 14, 15, 16, 17, 18, 19, 20, 21

## 2. Data

| Item | Value |
|---|---|
| Source | Sensor log files (`trainingData/*.csv`), one reading per row |
| Columns | `timestamp, device, temp, hum, co2, bat` |
| Period | 28 Oct 2026 – 20 Nov 2026 (about 3 weeks) |
| Size | 225,543 readings from 21 sensors in 33 files |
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
training sample. A sample is usable only if **all four key sensors** have a
reading in that bin, which leaves **3,689 samples**. On the earlier one-week data set,
wider bins (10 and 15 minutes) gave fewer samples and fewer sensors with enough data,
so 5 minutes was kept.

## 3. Model formulation

- **Inputs (12 features):** T, H and Co2 of each of the 4 key sensors.
- **Outputs:** T, H or Co2 of one target sensor.
- **Structure:** one separate model for every (target sensor, quantity) pair,
  i.e. 9 sensors × 3 quantities = **27 models**. Separate models allow each target
  to use all samples in which *it* has a reading, even when other targets are missing.
  Between 2,250 and 3,272 samples were available for training each model.

Two regressors were fitted for each pair:

1. **Ridge regression** (linear, L2 penalty, α = 1.0): simple and robust with few samples.
2. **Random forest** (200 trees, minimum 3 samples per leaf): captures non-linear relationships.

The better of the two on the validation set (lowest mean absolute error) is selected
for each pair, then **refitted on all data** before saving, so the stored model has
also seen the most recent days.

## 4. Validation

A **time-based split** is used instead of a random one. The **last 2 days**
(from 18 Nov 13:55) are held out for validation (267 to 410 samples per model) and
everything earlier is used for training. Random splitting would put neighbouring
5-minute samples in both sets and overstate accuracy; the time split measures
performance on days the model has not seen.

Every model is compared with a **baseline**: predicting the target as the plain
average of the same quantity over the four key sensors. The error metric is the
**mean absolute error (MAE)** in the unit of the quantity, i.e. the average size of
the difference between predicted and real value.

## 5. Results

MAE on the held-out 2 days, averaged over the 9 predicted sensors:

| Quantity | Baseline MAE | Model MAE | Spread of true values (std) | Model error vs baseline |
|---|---|---|---|---|
| Temperature | 0.27 °C | **0.10 °C** | 0.61 °C | −62 % |
| Humidity | 1.06 % | **0.59 %** | 3.63 % | −44 % |
| CO₂ | 56.5 ppm | **52.9 ppm** | 67.5 ppm | −6 % |

Selected model type per quantity: temperature mostly random forest (8 of 9);
humidity mostly ridge regression (6 of 9); CO₂ ridge regression in all 9 cases.
Per-sensor results are stored in `data/models/sensor/metrics.csv`.

**Effect of more training data.** The first model was trained on one week of data
(1,032 samples, 8 sensors). For the same 8 sensors (14–21), adding about two more
weeks changed the validation MAE as follows:

| Quantity | One week | About three weeks |
|---|---|---|
| Temperature | 0.104 °C | 0.098 °C |
| Humidity | 0.912 % | 0.626 % |
| CO₂ | 53.3 ppm | 52.6 ppm |

**Interpretation**
- **Temperature** is predicted well: the error is well below the natural spread
  between sensors, and less than half of the baseline error.
- **Humidity** is predicted well, and more data improved it clearly (about 31 %
  lower error than with one week).
- **CO₂** is barely better than the baseline, and more data did not change this.
  CO₂ at a location depends on local sources and ventilation, which the four key
  sensors do not capture. CO₂ predictions should be treated as low confidence.
- **Sensor 21** is predicted worst (MAE about 0.34 °C and 2.1 % humidity, against
  about 0.1 °C and 0.4–0.6 % for the others). It is in a corner of the room, far
  from the key sensors, and its readings differ most from them.

The model MAE is the best of two candidates chosen on the same validation data, so it
is slightly optimistic. An independent check is possible with the prediction log
(`ai_logs/`) compared with the real readings (`compare_sensor_model.py`).

## 6. Using the model

| Step | Command | Result |
|---|---|---|
| Train | `python W44C/train_sensor_model.py [--data FOLDER]` | `data/models/sensor/model.joblib`, `metrics.csv` |
| Predict (live) | `python W44C/predict_sensor_model.py` | JSON with key inputs and predictions |
| Update map data | `python W44C/updateSensorInfoAI.py` | writes `SensorInfoAI.csv`, copies to `SensorInfo.csv`, appends to `ai_logs/` |
| Compare with real data | `python W44C/compare_sensor_model.py [--plot] [--timeseries]` | error per sensor, csv and plots in `data/sensorPrediction/` |

In the update file, key sensors carry their own measured values and all other
sensors carry predictions. The heatmap scripts read `SensorInfo.csv`, so the choice
between real and predicted data is made only by which update script runs. To retrain
with new data, run the training command with `--data` pointing to the folder with the
new logs; nothing else needs to change.

## 7. Limitations and future work

- **Limited data:** 3,689 aligned samples from about three weeks. More days, and more
  regular reporting from the key sensors, would improve the models further.
- **Stale key sensors:** if a key sensor stops reporting, the latest available
  reading is still used. A freshness check is planned.
- **No time-of-day input:** the model uses only the key sensor readings. Adding
  time of day, or recent trends, is a possible improvement.
- **Layout dependence:** the models are valid only for the current sensor positions
  and room; they must be retrained after any change.
- **Independent test:** the live comparison of logged predictions against real
  readings is still to be done over a longer period.
