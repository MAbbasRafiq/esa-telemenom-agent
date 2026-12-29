# Operator guide: reading the live monitor

This guide explains the Live monitor screen for operators who are not machine-learning
specialists.

## What the system does

Telemetry arrives continuously. For the ESA prototype it is a replay of the ESA Mission1
test file (2007 to 2014), played faster than real time. The model forecasts each target
channel and raises an alarm when a channel differs from its forecast for long enough.
Alarms close together become one event. Nobody needs to press anything: the monitor starts
with the server and keeps running.

## Mission time

All times on screen and in the assistant are mission time: the satellite's clock in the
data, not the computer's clock. "Today" means the current mission day. At the default
speed one mission-day plays in about 30 seconds.

## Status bar

- All systems nominal (green): no event in progress.
- Minor deviation (amber): a low-severity event is in progress.
- Anomaly in progress (red): a medium or high severity event is in progress.

Pause, speed and jump-to-date control the replay. A jump replays the mission-day before the
new position silently first (warm-up), because the detector needs history.

## Subsystem tiles

One tile per subsystem with monitored channels. Red: a medium or high event involving it is
happening now. Amber: a low event is happening now, or a medium or high one ended in the last
6 hours. Green: otherwise. The tile also counts events in the last 24 mission hours.

## The plot

Lines are channels, in standard deviations from their normal level (0 means normal, plus or
minus 2 is ordinary variation, 8 or more is far outside normal). This lets channels with
different units share one axis. Shaded bands are detected events: grey low, orange medium,
red high. Faint bands are events on channels that are not plotted. Click a band to open the
event.

## Severity

- High: 10 or more channels deviated together.
- Medium: 3 to 9 channels, or any event lasting 3 hours or more.
- Low: 1 or 2 channels for under 3 hours.

This rule was calibrated on a two-week replay against ESA's labels: real anomalies appeared
on 27 to 46 channels, while false alarms touched 1 to 6. Most events on a normal day are low
severity; the "Medium & high" filter hides them.

## Alerts and daily digest

A notification (and a sound, if enabled) appears when a new event opens; by default only
for medium and high severity. Shortly after each mission midnight (45 minutes, once the day's last anomaly has ended), a daily digest
summarises that day: number of anomalies by severity, the longest one and the subsystem most involved.

## What to do with an event

The monitor says that telemetry differed from what the model expected, and where. It does
not know why. Check the channels involved, compare with planned operations and telecommands,
and ask the assistant for details ("Tell me about event #183").
