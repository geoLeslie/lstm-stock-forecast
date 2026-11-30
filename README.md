# Predicting Apple (AAPL) Stock Price with an LSTM

Author: Geoffrey Leslie (2802534084)

A small deep-learning project that trains an LSTM to forecast the next day's Apple closing price from the previous 60 trading days, and compares it against a naive baseline. The full code runs end to end in Google Colab with no setup.

## 1. Introduction

Recurrent Neural Networks (RNNs) and their gated variant, Long Short-Term Memory (LSTM), are built for sequential data, where the order of the observations carries meaning. A plain feedforward network treats every input independently and keeps no memory of what came before, so it cannot model how today depends on yesterday. An RNN feeds its hidden state from one time step into the next, giving it a form of memory; an LSTM adds a cell state and three gates (forget, input, output) that let it keep or drop information over longer spans and avoid the vanishing-gradient problem that limits plain RNNs.

This project applies an LSTM to a familiar sequential problem, daily stock prices, to practice the full pipeline: shaping a time series into supervised windows, scaling without leakage, training the model, and evaluating it against a sensible baseline.

## 2. Case Description

The task is next-day forecasting of Apple's closing price. Given the closing prices of the last 60 trading days, the model predicts the closing price of the next day. This is a many-to-one sequence problem: a sequence of 60 values in, one value out.

Stock prices are close to a random walk, so this is deliberately a hard target. The aim is not to build a profitable trading system but to demonstrate that the LSTM pipeline works on real sequential data and to measure it honestly against a naive "tomorrow = today" baseline.

## 3. Data Description

- **Source:** Plotly public sample dataset, `finance-charts-apple.csv` (https://github.com/plotly/datasets).
- **Content:** daily Apple (AAPL) prices with columns Date, Open, High, Low, Close, Volume.
- **Period:** 2015-02-17 to 2017-02-16, 506 trading days.
- **Target column:** Close.

**Preprocessing**

1. Split by date, no shuffling: the first 80% of days are training, the last 20% are the test set, so the model is only ever evaluated on days that come after everything it trained on.
2. Min-Max scaling to the range 0 to 1, with the scaler fitted on the training portion only, so no information from the test period leaks into training.
3. Sliding windows: each sample is 60 consecutive days of scaled Close values, paired with the next day's scaled Close as the target. This yields 344 training windows and 102 test windows.

## 4. Performance Analysis

Models are scored on the held-out test period, in real US dollars (predictions are inverse-scaled before scoring).

| Model | MAE (USD) | RMSE (USD) |
| --- | --- | --- |
| Naive ("tomorrow = today") | 0.80 | 1.24 |
| LSTM (60-day window) | 1.38 | 1.79 |

![Apple daily closing price](images/price_history.png)

*Figure 1. The full price series. The upward drift and the day-to-day wandering are what make this a hard, near-random-walk target.*

![Actual vs naive baseline on the test period](images/baseline_vs_actual.png)

*Figure 2. On the test period, the naive "tomorrow = today" line sits almost on top of the actual prices, which is why it is such a strong baseline to beat.*

**LSTM prediction plot.** The notebook's last cell draws the LSTM prediction against the actual price on the test period. After you run the notebook in Colab (Runtime > Run all), right-click that plot and save it as `images/lstm_prediction.png` in this repo, then add this line under Figure 2 to show it here:

`![LSTM prediction vs actual](images/lstm_prediction.png)`

**Reading the result.** The LSTM tracks the real price curve closely (that last plot), with an average error under $2 on a stock trading near $100. It does **not** beat the naive baseline, and that is the expected outcome: daily stock prices behave almost like a random walk, so the previous day's price is already a very strong predictor (Figure 2) and a simple model rarely improves on it. The exercise still demonstrates the point of an LSTM: the cell state carries information across the 60-day window, something a feedforward network treating each day independently could not do. Beating the naive baseline on prices would need extra signals (volume, other tickers, news) rather than price history alone.

*(Numbers are from a 50-epoch run with seed 42; a re-run may differ slightly.)*

## 5. Coding

- **Notebook:** `LSTM_Apple_Stock_Colab.ipynb` : the full implementation (load, preprocess, build, train, evaluate, plot). Open it in Google Colab and choose Runtime > Run all.
- **Data:** `AAPL.csv` : the dataset, included for convenience. The notebook downloads the same data from the public URL, so you do not need to upload this file.

**Environment:** Python 3, with `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`. All are pre-installed on Google Colab, so no `pip install` is needed there.

**Model summary:** one `LSTM(50)` layer followed by a `Dense(1)` output, Adam optimizer, mean squared error loss, 50 epochs, batch size 16.

### Run in Google Colab

1. Open https://colab.research.google.com/
2. File > Upload notebook, select `LSTM_Apple_Stock_Colab.ipynb`.
3. Runtime > Run all. It finishes on the free CPU runtime in about a minute.
