# Spacecraft Anomaly Detection with LSTMs

Detecting expert-labelled anomalies in real NASA telemetry from the **SMAP** satellite and the **Curiosity rover (MSL)**. An LSTM learns how each sensor normally behaves, and unusual prediction errors are flagged as anomalies.

<!-- after the Colab run, save one success and one miss from cell 10 into docs/ and link them here -->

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
Fill in from the `summary.csv` of the v2 run.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| LSTM | | | |
| Rolling-mean baseline | | | |
| Last-value baseline | | | |
| *Telemanom, as reported in its README* | *87.5%* | *80.0%* | *not reported (F0.5 = 0.71)* |

`run.py` also prints a 95% interval for the F1 difference between the LSTM and each baseline, from resampling channels. If it contains 0, the data can't tell the two apart.

**Error analysis:** add 2-3 sentences on what was missed and why.

## What went wrong in v1
The first version scored F1 0.487 (recall 0.362) and did not beat a rolling mean (0.497). Comparing it with NASA's source code turned up mistakes in the threshold step:
- The threshold score squared the number of flagged points instead of the number of flagged sequences, which pushed the threshold too high and hid real anomalies.
- Errors were smoothed over about 5% of the whole series instead of 5% of a 2,100-error window.
- One threshold was used for the whole series, so a long anomaly raised its own threshold.
- The first errors had no history behind them and caused false alarms at the start of several channels.

v2 re-implements the published method. `tests/compare_with_telemanom.py` runs it next to NASA's own code on 200 random series: 199 give identical ranges, and one differs by a single timestep.

## Honest limits
- v2 was built after seeing v1's test results. Its settings come from NASA's published config and were not tuned on the test labels, but this is not a fully blind test.
- Overlap scoring is lenient: flags are widened by 100 steps on each side, and any overlap counts.
- Telemanom switches off its warm-up rule for channel C-2, where an anomaly is known to sit. This version doesn't, so that anomaly can't be caught.
- One model and one random seed per channel. Retraining gives slightly different numbers.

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
plot_channel.py   figure for one channel
tests/            synthetic data, comparison with NASA's code
colab_run.ipynb   end-to-end Colab notebook
```

## Reference
Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom, T. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD 2018. Code: [khundman/telemanom](https://github.com/khundman/telemanom)
