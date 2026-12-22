# Heart rate from wrist sensors during movement

Estimates heart rate while the wearer is moving, by combining a light sensor
with a motion sensor. It runs live on Android and hides readings it does not
trust.

There is no real watch. Recorded wrist data from the PPG-DaLiA dataset is
replayed at its original speed, with chest ECG as the correct answer. This is a
wellness demo, not a medical device.

## Results so far

Every number is the average over 15 people, each tested with settings and a
model that never used their data. The second figure is the spread (standard
deviation) between people.

| Error in bpm | All activities | Walking |
|---|---|---|
| Strongest frequency | 19.8 ± 9.1 | 30.5 ± 15.2 |
| + filter | 17.3 ± 8.1 | 27.7 ± 14.6 |
| + movement removal | 14.9 ± 7.0 | 21.8 ± 14.5 |
| + tracking (complete C++ pipeline) | 10.3 ± 5.7 | 19.4 ± 22.1 |
| Fusion model + tracking | **5.1 ± 2.9** | **6.5 ± 6.0** |

- The model beats the C++ pipeline for all 15 people.
- Hiding the least certain 20% of readings lowers the model's error to 3.6 bpm.
- It is weakest on stairs (9.6), table soccer (10.0) and cycling (8.4). One
  person (S5) stays at 14.6 bpm.
- Resting the light when the wearer is still cuts its use by 29% for 0.9 bpm of
  extra error. **A plain timer does about as well** (32% for 1.0 bpm), so on this
  data the motion sensor adds little to that saving.
- Sampling light at 16 Hz instead of 64 Hz adds 0.2 bpm of error.

![Error against sensor-on time](results/figures/sensor_on_time.png)

## Status

| Milestone | State |
|---|---|
| 1 to 5 | Done, tagged `phase-1` to `phase-5` |
| 6. Android app | Built. All 4,521 readings of a full recording match the laptop on an emulator. Not yet checked on the Tab A7 |
| 7. Footprint comparison | Not started |
| 8. Final measurements and write-up | Not started |

## How it fits together

```
Light (64 Hz)  --+
                 +-> align -> filter -> remove movement -> fusion model -> track -> heart rate
Motion (32 Hz) --+                                             |                    + confidence
                 +-> movement level ---------------------------+--> sampling control
```

| Folder | Contents |
|---|---|
| `dsp/` | C++: alignment, filter, movement removal, tracking, sampling control |
| `model/` | Python: data loading, PyTorch training, LiteRT export, tests |
| `app/` | Kotlin app, which runs the same C++ through JNI |
| `notebooks/` | One script per experiment |
| `results/` | CSVs and figures |

## Run it

Needs `uv`, CMake and a C++20 compiler. Download
[PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) (2.7 GB) to
`data/raw/ppg_dalia.zip`, then:

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv -e ".[dev]"
make test
.venv/bin/python -m whr.dataset
.venv/bin/python notebooks/01_baseline.py
.venv/bin/python notebooks/02_movement_removal.py
.venv/bin/python notebooks/03_classical.py
.venv/bin/python -m whr.train
.venv/bin/python notebooks/04_fusion_model.py
.venv/bin/python notebooks/05_sampling_control.py
```

For the app, export the model and recording, then build:

```bash
uv venv --python 3.11 .venv-export && uv pip install --python .venv-export -e ".[export]"
.venv-export/bin/python -m whr.export
cd app && ./gradlew installDebug
```

## Data

PPG-DaLiA, CC BY 4.0. A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven,
"Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural
Networks", Sensors 19(14), 2019. The recordings are not in this repository. The
bundled model was trained on them.
