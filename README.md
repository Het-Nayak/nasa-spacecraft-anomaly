# Spacecraft Anomaly Detection with LSTMs

Detecting expert-labelled anomalies in real NASA telemetry from the **SMAP** satellite and the **Curiosity rover (MSL)**. An LSTM learns how each sensor normally behaves, and large prediction errors are flagged as anomalies.

![example channel](docs/example_channel.png)
<!-- after the Colab run, save results/plots/<a good channel>.png as docs/example_channel.png -->

## Why it matters
Spacecraft send back thousands of telemetry channels. Fixed alarm limits miss anomalies that stay inside the normal range but behave wrongly (for example, a signal that stops oscillating). The same problem appears in aircraft health monitoring, wind turbines and factory sensors.

## Approach
1. **Data:** 82 channels (55 SMAP, 27 MSL). Each channel has a training series and a test series with anomaly ranges labelled by NASA JPL engineers. Inputs are the sensor value plus one-hot command flags.
2. **Model:** one 2-layer LSTM (80 units, dropout 0.3) per channel. It reads the last 250 timesteps and predicts the next sensor value, with early stopping on a later-in-time validation split.
3. **Errors:** absolute prediction error, smoothed with an exponentially weighted moving average (EWMA).
4. **Threshold:** a non-parametric dynamic threshold (Hundman et al., 2018). The search picks the cut-off that most reduces the mean and spread of the remaining errors, while penalising many flagged points.
5. **Pruning:** a flagged range is kept only if its peak error stands clearly above the next one and above the largest error in normal stretches. This cuts false alarms.
6. **Baseline:** a rolling-mean forecast with the same threshold and scoring. This shows whether the LSTM earns its complexity.
7. **Scoring:** at the sequence level, as in the paper. A labelled anomaly is caught if any flag overlaps it, and a flag that overlaps no label is a false positive.

## Results
Fill in from `results/summary.csv` after the run.

| Spacecraft | Method | Precision | Recall | F1 |
|---|---|---|---|---|
| SMAP | LSTM | | | |
| SMAP | Rolling-mean baseline | | | |
| MSL | LSTM | | | |
| MSL | Rolling-mean baseline | | | |
| Total | LSTM | | | |

**Error analysis:** add 2-3 sentences on which kinds of anomaly were missed (point or contextual) and why.

## Differences from NASA's Telemanom
Read these before comparing numbers with the paper:
- The threshold is chosen once per test series, not over sliding batches.
- The model predicts 1 step ahead (Telemanom predicts 10).
- Like Telemanom, each flag is padded by 100 timesteps because EWMA smoothing lags the raw error. This makes overlap-based scoring more lenient than exact timing.

## Run it
**Google Colab (recommended):** open `colab_run.ipynb`, choose a T4 GPU runtime, and run the cells in order.

**Locally:**
```bash
pip install -r requirements.txt
curl -O https://s3-us-west-2.amazonaws.com/telemanom/data.zip && unzip data.zip
curl -o data/labeled_anomalies.csv https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
python run.py --channels P-1 S-1 E-1   # quick test
python run.py --resume                 # all channels
python plot_channel.py P-1
python rescore.py --prune-p 0.10       # retune the threshold without retraining
```
If the S3 link is down, the same data is on Kaggle: *NASA Anomaly Detection Dataset SMAP & MSL* (patrickfleith).

**Pipeline test without NASA data:**
```bash
python tests/make_synthetic.py && python run.py --data-dir data_synthetic --out-dir results_synthetic
```

## Structure
```
src/config.py     all settings
src/data.py       loading, sliding windows
src/model.py      LSTM
src/detect.py     error smoothing, dynamic threshold, pruning
src/evaluate.py   sequence-level precision / recall
src/baseline.py   rolling-mean baseline
run.py            train + evaluate all channels
rescore.py        re-threshold saved predictions
plot_channel.py   figure per channel
colab_run.ipynb   end-to-end Colab notebook (with interactive Plotly view)
```

## Reference
Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom, T. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD 2018. Code: [khundman/telemanom](https://github.com/khundman/telemanom)
