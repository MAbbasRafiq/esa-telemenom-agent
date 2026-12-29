# How Telemanom detects anomalies

Telemanom is the anomaly detector used by this system. It was published by NASA JPL
(Hundman et al., 2018) and adapted for the ESA Anomaly Detection Benchmark as
Telemanom-ESA. This system uses the lab's Telemanom-ESA model trained on 84 months of
ESA Mission1 data. It learns what normal telemetry looks like and flags periods where
the telemetry differs from what it expected.

## Step 1: forecasting

The model is a neural network with two LSTM layers of 134 units each. It reads the last
250 rows of telemetry (the look-back window; one row every 30 seconds, so about
2 hours 5 minutes) from 87 input columns: 76 telemetry channels and 11 telecommands.
From that window it forecasts the next value of each of the 58 target channels.

## Step 2: prediction error

For every new row and every target channel, the error is the absolute difference between
the forecast and the value that actually arrived. A small error means the channel behaves
as the model expected; a large error means it does not.

## Step 3: smoothing the errors

Raw errors are noisy, so they are smoothed with an exponentially weighted moving average
(EWMA). Its span is batch size x smoothing window size x smoothing percentage =
70 x 30 x 0.05 = 105 rows. The smoothing percentage (0.05) only sets this span; it is not
a share of errors that gets kept or thrown away.

## Step 4: dynamic threshold

There is no fixed limit per channel. Telemanom looks at the most recent 2,100 smoothed
errors (smoothing window size 30 x batch size 70) and moves forward 70 rows at a time.
In each window it tries candidate thresholds of the form mean + z x standard deviation,
for z from 2.5 up to 12 in steps of 0.5. It picks the threshold whose removal of the
points above it lowers the mean and spread of the remaining errors the most, while
penalising thresholds that would flag many points or many separate sequences. The same is
done on inverted errors, so unusually low values are caught as well as high ones.
Each window may only flag its newest 70 rows; the very first window starts flagging after
the first 500 errors.

## Step 5: error buffer and pruning

Each flagged point is widened by the error buffer of 100 rows (about 50 minutes) on each
side, so neighbouring flags merge into one sequence. This is why a shaded anomaly on the
dashboard usually starts before the visible spike. Then weak sequences are pruned: sequences are ranked by their largest smoothed error, and the ranking is walked from the top while each step down is at least p = 13%. Sequences after the last such step are reclassified as normal. This removes borderline detections.

## Step 6: anomaly score

Every remaining sequence gets a score: how far its largest smoothed error goes past the
threshold, divided by the mean plus the standard deviation of the window's errors. Higher
means more unusual. The dashboard calls this the peak Telemanom score; it is stored for
information but does not set severity, because on Mission1 it did not separate real
anomalies from false alarms.

## Strengths and limits

- It needs no labels: it learns only from normal data, which suits SUPARCO data without labels.
- It explains where, not why: it shows which channels differ from the forecast, never the
  physical cause.
- On the full Mission1 channel set the ESA-ADB paper reports low event-wise precision for
  Telemanom: expect several short false alarms per day. Telemanom also tends to fire
  slightly early, partly because of the error buffer.
