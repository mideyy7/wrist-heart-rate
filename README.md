# Heart rate from wrist sensors during movement

Estimates heart rate while the wearer is moving, by combining a light sensor
with a motion sensor. It runs live on Android and hides readings it does not
trust.

There is no real watch. Recorded wrist data from the PPG-DaLiA dataset is
replayed at its original speed, with chest ECG as the correct answer. This is a
wellness demo, not a medical device.

[**Watch the demo and read the write-up**](https://mideyy7.github.io/#heartrate) (52 seconds)

## Results

Every error is the average over 15 people, each tested with settings and a
model that never used their data. The second figure is the spread (standard
deviation) between people.

| Error in bpm | All activities | Walking |
|---|---|---|
| Strongest frequency | 19.8 ± 9.1 | 30.5 ± 15.2 |
| + filter | 17.3 ± 8.1 | 27.7 ± 14.6 |
| + movement removal | 14.9 ± 7.0 | 21.8 ± 14.5 |
| + tracking (complete C++ pipeline) | 10.3 ± 5.7 | 19.4 ± 22.1 |
| Fusion model + tracking | **5.1 ± 2.9** | **6.5 ± 6.0** |

![One walking session](results/figures/walking_session.png)

### What works

- The model beats the C++ pipeline for all 15 people.
- It rarely mistakes steps for the heart. When heart rate and step rate are
  within 10 bpm of each other, its error is 5.7 bpm, against 14.2 for the C++
  pipeline.
- Confidence predicts error. Hiding the least certain 20% of readings lowers
  the model's error to 3.6 bpm.
- Sampling light at 16 Hz instead of 64 Hz adds 0.2 bpm of error.

### What does not

- Table soccer (10.0), stairs (9.6) and cycling (8.4) are still hard. When the
  wearer is sitting, the model is no better than the C++ pipeline (2.4 against
  2.1).
- One person, S5, stays at 14.6 bpm. With only 15 people, that spread matters
  as much as the average.
- Resting the light when the wearer is still cuts its use by 29% for 0.9 bpm of
  extra error, but **a plain timer does about as well** (32% for 1.0 bpm). On
  this data the motion sensor adds little to that saving.
- The confidence limit was set to hide 20% of readings with the light always
  on. With the light resting, the app hides 36% of the replayed recording.

![Error against sensor-on time](results/figures/sensor_on_time.png)

More figures: [stage by stage](results/figures/stages.png),
[by activity](results/figures/activities.png),
[confidence](results/figures/confidence.png).

## On a device

<img src="results/figures/app_live.png" alt="The live screen" width="280">

The app replays the person with the median model error, using the model that
never saw them. I ran the whole 2.5 hour recording on a Galaxy Tab A7:

![The results screen on the tablet](results/figures/app_results.png)

- **It matches the laptop.** 4,516 of the 4,521 heart rates are identical and
  the other 5 are 1 bpm apart. Every choice to show or hide a reading is the
  same. The five come from 8-bit arithmetic: the 32-bit model gives 4,521
  identical heart rates on the tablet.
- **It keeps running with the screen off**, in a foreground service, with a new
  reading every 2 seconds.
- **It has no internet permission.**

I also compared four versions of the model on the tablet. Each replayed the
recording as fast as possible, three times. These are the medians.

| Model | File | Peak app memory | Load time | Time per update | CPU time per hour of data | Extra error |
|---|---|---|---|---|---|---|
| 32-bit, kept loaded | 407 KB | 95 MB | 20 ms, once | 0.73 ms | 0.90 s | - |
| 32-bit, loaded when needed | 407 KB | 103 MB | 2.0 ms each | 3.09 ms | 3.59 s | 0 |
| **8-bit, kept loaded** | **134 KB** | **92 MB** | **16 ms, once** | **0.54 ms** | **0.70 s** | **none** |
| 8-bit, loaded when needed | 134 KB | 97 MB | 2.3 ms each | 3.16 ms | 3.57 s | none |

The app uses the 8-bit model and keeps it loaded. Loading it for each update
costs about 5 times the CPU time and saves no memory. The app itself takes about
63 MB before the model loads. "8-bit" means the weights; values passed between
layers stay 32-bit.

These times are with the processor busy. When readings arrive slowly the tablet
runs its processor slower: at 30 times the original speed, one update took 1.6 ms.
The same measurements on an [emulator](results/07_footprint_emulator.csv) pick
the same version.

## How it was tested

- **People are never mixed.** Each person is tested by a model trained on 12
  others. Two more decide when training stops and which tracker settings to use.
- **Classical settings** are chosen for each person from the other 14. Picking
  them with hindsight would have reported 9.5 bpm instead of 10.3.
- **The same C++** runs in the experiments, the tests and the app. The filter,
  movement removal and tracker are also checked against separate Python versions.
- **Light samples are really dropped** when testing sampling control, before
  they reach the pipeline.
- One fold (S5) was trained early to measure speed, and the network was then
  made smaller for speed. No design change followed the other folds.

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
.venv/bin/python notebooks/03b_failures.py
.venv/bin/python notebooks/05_sampling_control.py
.venv/bin/python notebooks/08_walking_session.py
.venv/bin/python notebooks/figures.py
```

For the app, export the model and recording, then build:

```bash
uv venv --python 3.11 .venv-export && uv pip install --python .venv-export -e ".[export]"
.venv-export/bin/python -m whr.export
.venv-export/bin/python -m whr.quantize
cd app && ./gradlew installDebug
```

To check a device against the laptop, replay the whole recording quickly, then
compare. The last two lines measure the four model versions.

```bash
adb shell am start -n com.mideyy7.wristheart/.ui.MainActivity --ef speed 0
.venv-export/bin/python notebooks/06_compare_device.py <serial> <device name>
(cd app && ./gradlew installFootprint)
.venv/bin/python notebooks/07_footprint.py <serial> <device name>
```

## Data

PPG-DaLiA, CC BY 4.0. A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven,
"Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural
Networks", Sensors 19(14), 2019. The recordings are not in this repository. The
bundled model was trained on them.
