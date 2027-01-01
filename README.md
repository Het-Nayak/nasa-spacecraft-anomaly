# Spacecraft Anomaly Detection with LSTMs

Detecting expert-labelled anomalies in real NASA telemetry from the **SMAP** satellite and the **Curiosity rover (MSL)**. An LSTM learns how each sensor normally behaves, and unusual prediction errors are flagged as anomalies.

**Result:** the LSTM catches 80 of 105 labelled anomalies with 14 false alarms (F1 0.80). A rolling-mean baseline with the same threshold reaches F1 0.62.

![Channel S-1: the LSTM flags the labelled anomaly](docs/S-1_caught.png)

## Why it matters
Spacecraft send back thousands of telemetry channels. Fixed alarm limits miss anomalies that stay inside the normal range but behave wrongly, such as a signal that stops oscillating. The same problem appears in aircraft health monitoring, wind turbines and factory sensors.

## Approach
1. **Data:** 81 channels with 105 anomalies labelled by NASA JPL experts (69 SMAP, 36 MSL). Inputs are the sensor value plus one-hot command flags. Channel P-2 has two rows in the label file; it is trained once and scored against both, as in NASA's file.
2. **Model:** one 2-layer LSTM (80 units, dropout 0.3) per channel. It reads the last 250 timesteps and is trained to predict the next 10 values. Early stopping uses the last 20% of the training windows.
3. **Errors:** absolute 1-step-ahead error, smoothed with an exponentially weighted average.
4. **Threshold:** the non-parametric dynamic threshold of Hundman et al. (2018). Each batch of 70 errors is judged against the last 2,100.
5. **Pruning:** a flagged range is kept only if its peak error clearly stands out from the normal errors.
6. **Baselines:** a rolling mean and "same as the last value", with the same threshold and scoring. They show whether the LSTM earns its complexity.
7. **Scoring:** a labelled anomaly is caught if any flag overlaps it. A flag that overlaps no label is a false positive.

## Results
All 81 channels, trained in 29 minutes on a Colab T4 GPU:

| Method | Caught | False alarms | Missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **LSTM** | 80 | 14 | 25 | 85.1% | 76.2% | **0.804** |
| Rolling-mean baseline | 56 | 20 | 49 | 73.7% | 53.3% | 0.619 |
| Last-value baseline | 46 | 5 | 59 | 90.2% | 43.8% | 0.590 |
| *Telemanom, as reported in its README* | | | | *87.5%* | *80.0%* | *not reported (F0.5 = 0.71)* |

By spacecraft, the LSTM scores F1 0.814 on SMAP (57 of 69 caught, 14 false alarms) and 0.780 on MSL (23 of 36 caught, no false alarms).

The LSTM's lead in F1 is +0.185 over the rolling mean (95% interval +0.101 to +0.270) and +0.214 over the last value (+0.117 to +0.314), from resampling channels. Both intervals exclude 0. Precision and recall are slightly below the figures Telemanom reports.

### Error analysis
- **Misses are mostly silent.** 17 of the 25 misses are on 14 channels where the LSTM caught nothing, and on 13 of those it raised no flag at all.
- **Example, channel E-9 (below):** the LSTM overshoots the normal peaks, so its everyday error is already about as large as the error during the anomaly, and nothing stands out.
- **False alarms cluster.** All 14 are on SMAP. Five of them, on channels E-1, E-3, E-10, E-11 and E-12, start within 25 timesteps of each other (1747 to 1772). That may be a shared event that isn't labelled, but I haven't confirmed it.

![Channel E-9: a missed anomaly](docs/E-9_missed.png)

## What went wrong in v1
The first version scored F1 0.487 (recall 0.362) and did not beat a rolling mean (0.497). Comparing it with NASA's source code turned up mistakes in the threshold step:
- The threshold score squared the number of flagged points instead of the number of flagged sequences, which pushed the threshold too high and hid real anomalies.
- Errors were smoothed over about 5% of the whole series instead of 5% of a 2,100-error window.
- One threshold was used for the whole series, so a long anomaly raised its own threshold.
- The first errors had no history behind them and caused false alarms at the start of several channels.

Running the corrected detection step on v1's saved predictions, with no retraining, raised the LSTM's F1 from 0.487 to 0.796. Retraining for v2 took it to 0.804, so almost all of the gain came from the detection step, not the network.

v2 re-implements the published method. `tests/compare_with_telemanom.py` runs it next to NASA's own code on 200 random series: 199 give identical ranges, and one differs by a single timestep.

## Honest limits
- v2 was built after seeing v1's test results. Its settings come from NASA's published config and were not tuned on the test labels, but this is not a fully blind test.
- Overlap scoring is lenient: flags are widened by 100 steps on each side, and any overlap counts.
- Telemanom switches off its warm-up rule for channel C-2, where an anomaly is known to sit. This version doesn't, so that anomaly can't be caught.
- The results above are from one training run per channel, and its initial weights were not seeded, so retraining gives slightly different numbers. `colab_seeds.ipynb` measures how much.

## Run it
**Google Colab (recommended):** open `colab_run.ipynb`, choose a T4 GPU runtime, and run the cells in order. It downloads the data for you.

**Locally:** download *NASA Anomaly Detection Dataset SMAP & MSL* (patrickfleith) from Kaggle and put its `train/` and `test/` folders in `data/`. Then:
```bash
pip install -r requirements.txt
curl -o data/labeled_anomalies.csv https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
python run.py --channels P-1 S-1 E-1   # quick test
python run.py --resume                 # all channels
python plot_channel.py P-1
```

**Without NASA data:**
```bash
python tests/make_synthetic.py && python run.py --data-dir data_synthetic --out-dir results_synthetic --epochs 15
```

## Structure
```
src/config.py     all settings
src/data.py       loading, sliding windows
src/model.py      LSTM
src/detect.py     smoothing, dynamic threshold, pruning
src/baseline.py   the two baselines
src/evaluate.py   scoring, summary, confidence interval
run.py            train every channel, then score
rescore.py        score saved predictions again without retraining
seeds.py          compare runs that differ only in their random seed
plot_channel.py   figure for one channel
tests/            synthetic data, comparison with NASA's code
colab_run.ipynb   end-to-end Colab notebook
colab_seeds.ipynb repeat the run with several random seeds
```

## Reference
Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom, T. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD 2018. Code: [khundman/telemanom](https://github.com/khundman/telemanom)
