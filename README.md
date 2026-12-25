# Heart rate from wrist sensors during movement

An Android app that estimates heart rate while the wearer is moving, by combining a light sensor
with a motion sensor. It hides readings it does not trust.

There is no real watch. It replays recorded wrist data (PPG-DaLiA) at its original speed, with chest
ECG as the correct answer. This is a wellness demo, not a medical device.

[**Demo and write-up**](https://mideyy7.github.io/#heartrate) (52 seconds) ·
[**All results**](docs/results.md)

| Average error, 15 people | All activities | Walking |
|---|---|---|
| Strongest frequency in the light signal | 19.8 bpm | 30.5 bpm |
| C++ pipeline, no model | 10.3 bpm | 19.4 bpm |
| **Fusion model + tracking** | **5.1 bpm** | **6.5 bpm** |

On a Galaxy Tab A7, 4,516 of 4,521 heart rates are identical to the laptop's and the other 5 are
1 bpm apart. One update takes 0.54 ms at full speed.

![One walking session](results/figures/walking_session.png)

## Design

```
Light (64 Hz)  --+
                 +-> align -> filter -> remove movement -> fusion model -> track -> heart rate
Motion (32 Hz) --+                                             |                    + confidence
                 +-> movement level ---------------------------+--> sampling control
```

| Decision | Why | What it costs |
|---|---|---|
| **One C++ library for the signal processing.** Python calls it in experiments, and the app calls it through JNI. | The numbers reported here come from the code that ships. There is no second version to drift. | Bindings for both Python and Kotlin. |
| **One sample at a time, with fixed memory.** | A wearable works this way, and it proves nothing looks ahead. | Harder to write than processing a whole recording at once. |
| **An adaptive filter (NLMS) removes movement.** | It learns how this arm affects this signal as it goes, so it needs no training data. | Not enough alone: walking error is still 21.8 bpm after it. |
| **The model reads frequencies, not raw samples,** and slides one small detector along them. | It learns what a heartbeat looks like beside movement, not which heart rates are common. It also stays small: 134 KB. | It sees 8 seconds at a time, too short to separate rates a few bpm apart. |
| **The model gives a probability for every heart rate,** not one number. | The tracker can weigh a second-best answer, and the spread gives the confidence. | Needs a tracker to turn it into one reading. |
| **The tracker uses past readings only.** | The app is live. Looking ahead would lower the error in tests but could never ship. | The estimate can lag a fast change. |
| **Hide uncertain readings.** | A wrong heart rate is worse than none. Hiding the least certain 20% lowers the error to 3.6 bpm. | Gaps: the app hides 36% of the replayed recording. |
| **Rest the light when the wearer is still,** decided by the motion sensor alone. | The light uses power. This cuts its use by 29% for 0.9 bpm of extra error. | **A plain timer does about as well** (32% for 1.0 bpm), so motion adds little here. |
| **Test on people the model has never seen.** 15 models, each leaving one person out. | Mixing people would let the model learn the person, not the signal. | 15 times the training. |
| **8-bit weights, model kept loaded.** | 3 times smaller with no extra error. Loading it only when needed used 5 times the CPU time and saved no memory. | 5 of 4,521 readings differ from the laptop by 1 bpm. |
| **Sensors sit behind a `SensorSource` interface.** | A real watch can replace the recording without touching the pipeline. | Not yet tried with one. |
| **A foreground service, and no internet permission.** | It keeps running with the screen off, and the app cannot send readings anywhere. | A permanent notification while it runs. |

**Still hard:** table soccer (10.0 bpm), stairs (9.6) and cycling (8.4). One person stays at 14.6.

## Run it

**Tests.** Needs `uv`, CMake and a C++20 compiler:

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv -e ".[dev]"
make test
```

**Experiments.** Download [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) (2.7 GB) to
`data/raw/ppg_dalia.zip`, then:

```bash
.venv/bin/python -m whr.dataset
.venv/bin/python notebooks/01_baseline.py
.venv/bin/python notebooks/02_movement_removal.py
.venv/bin/python notebooks/03_classical.py
.venv/bin/python -m whr.train
.venv/bin/python notebooks/04_fusion_model.py
.venv/bin/python notebooks/03b_failures.py
.venv/bin/python notebooks/05_sampling_control.py
.venv/bin/python notebooks/08_walking_session.py
.venv/bin/python notebooks/figures.py
```

**App.** Run the experiments first: the recording it replays is not in this repository.

```bash
uv venv --python 3.11 .venv-export && uv pip install --python .venv-export -e ".[export]"
.venv-export/bin/python -m whr.export
.venv-export/bin/python -m whr.quantize
cd app && ./gradlew installDebug
```

**Check a device against the laptop,** then compare the four model versions:

```bash
adb shell am start -n com.mideyy7.wristheart/.ui.MainActivity --ef speed 0
.venv-export/bin/python notebooks/06_compare_device.py <serial> <device name>
(cd app && ./gradlew installFootprint)
.venv/bin/python notebooks/07_footprint.py <serial> <device name>
```

## Layout

| Folder | Contents |
|---|---|
| `dsp/` | C++: alignment, filter, movement removal, tracking, sampling control |
| `model/` | Python: data loading, PyTorch training, LiteRT export, tests |
| `app/` | Kotlin app |
| `notebooks/` | One script per experiment |
| `results/` | CSVs and figures |

## Data

PPG-DaLiA, CC BY 4.0. A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven, "Deep PPG:
Large-Scale Heart Rate Estimation with Convolutional Neural Networks", Sensors 19(14), 2019. The
recordings are not in this repository. The bundled model was trained on them.
