# FitAI — AI-Powered Personal Exercise Assistant

A real-time exercise form analyzer built with MediaPipe pose detection. FitAI
tracks a user's body through a webcam, counts repetitions, scores form
quality, and flags injury-risk movement patterns as they happen. It currently
supports three exercises: **Dumbbell Curl**, **Deadlift**, and **Lateral
Raise**.

## Features

- Full set/rep target management with an adjustable rest timer
- Per-rep form score from 0–100 (70% range-of-motion + 30% tempo)
- Partial-rep detection — reps that don't clear the ROM threshold are
  discarded from the count
- Posture/stability ("cheating rep") monitoring with time-based debouncing
  (a single noisy frame won't trigger a false warning) — flags a red
  "Injury Risk" badge and a "RISKY" status in the sidebar
- Exercise-specific fault detection:
  - **Curl:** elbow drift, torso lean, momentum/swing ("body English")
  - **Deadlift:** back rounding, hip-hinge tracking
  - **Lateral Raise:** left/right asymmetry analysis, torso sway
- Rest screen with circular countdown, pause, and skip
- End-of-session summary screen with JSON history logging
- Modern, readable on-screen UI with a modular rendering layer

## Technology

- Python 3.10+
- [MediaPipe Tasks API](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (`pose_landmarker_lite`)
- OpenCV 4.8+ (rendering and camera capture)
- NumPy (vector/angle math)

## Installation

```bash
pip install -r requirements.txt
```

The MediaPipe pose model (~6 MB) is downloaded automatically the first time
the app runs.

## Running

```bash
python main.py
```

## Controls

### Menu
- `↑/↓`, `W/S`, or `K/J`: select exercise
- `1/2/3`: jump directly to an exercise
- `+/-`: number of sets
- `[/]`: number of reps
- `,/.`: rest duration (±5s)
- `Enter` / `Space`: start
- `Q`: quit

### Workout
- `M`: back to menu
- `P`: pause / resume
- `Space`: skip rest
- `Q`: quit

### Summary
- `S`: save again (sessions are auto-saved on completion)
- `M`: back to menu
- `Q`: quit

## Architecture

```
FitAI/
├── main.py                     # Event loop, app state machine
├── requirements.txt
├── pose_landmarker_lite.task   # Auto-downloaded on first run
└── fitai/                      # Python package
    ├── __init__.py
    ├── config.py                # Exercise parameters, colors, settings
    ├── pose_utils.py            # Pure geometry: angle calc, landmark helpers
    ├── state.py                 # EMAFilter, phase detector, rep counter, form scorer
    ├── analyzer.py               # Exercise-specific form analysis (real-time feedback)
    ├── session.py                # WorkoutSession, RestTimer, SessionRecorder (JSON)
    └── ui.py                     # OpenCV drawing functions
```

### Flow

1. **MENU** — pick an exercise and configure sets/reps/rest
2. **WORKOUT** — each frame: pose detection → joint angle → EMA smoothing →
   phase detection → rep counting → exercise-specific analysis → status +
   feedback message. Reaching the rep target moves to rest; the last set
   moves to **SUMMARY** and auto-saves.
3. **SUMMARY** — review session metrics, return to menu

### Core algorithms

- **EMA filter** (α≈0.18–0.25): smooths the raw angle signal to suppress jitter
- **Phase detector**: hysteresis (asymmetric up/down thresholds) + debounce
  (minimum consecutive frames) for noise-resistant phase transitions
- **Rep counter**: tracks full up/down cycles plus per-rep min/max angle and
  concentric/eccentric duration
- **Form scorer**: range-of-motion score (70%) × tempo-deviation score (30%)

## Session recording format

Each completed workout is saved as JSON in `sessions/`:

```json
{
  "timestamp": "2026-04-23T18:32:17",
  "exercise": "curl",
  "target_sets": 3,
  "target_reps": 10,
  "total_reps": 29,
  "overall_score": 87.5,
  "sets": [
    {
      "set_no": 1,
      "completed": 10,
      "avg_score": 88.0,
      "reps": [{"no": 1, "rom": 125.5, "concentric": 1.4, "score": 91.0}]
    }
  ]
}
```
