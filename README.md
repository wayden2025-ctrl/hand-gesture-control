# Hand Gesture Control for macOS

Control your Mac with hand gestures and a webcam. Change the volume, pause a video, switch desktops or take a screenshot without touching the keyboard.

It uses Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) to find 21 points on each hand, draws them live as dots and lines, and turns certain poses and movements into real key presses. Everything runs on your Mac: no video is saved or uploaded.

## Gestures

| Gesture | What it does |
| --- | --- |
| ☝️ Point up and hold | Volume up until you stop |
| 👇 Point down and hold | Volume down until you stop |
| ✊ Make a fist | Presses Space (play/pause) |
| ✋ Show a flat hand, then swipe left or right | Moves to the desktop or full-screen app on that side |
| 🖼️ Make an L with the thumb and index finger of both hands, like a photo frame | Takes a full-screen screenshot |

For swipes, wait for **READY - swipe!** to appear, then move your hand. A hand turned side-on with the fingers in one line also works.

Pinches, thumbs up/down, peace signs and up/down swipes are detected and shown on screen, but don't do anything yet.

## Requirements

- A Mac with a webcam (it uses macOS key events, so it won't run on Windows or Linux)
- Python 3.10 or newer (built and tested with 3.11 on Apple silicon)

## Install

```bash
git clone https://github.com/wayden2025-ctrl/hand-gesture-control.git
cd hand-gesture-control
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The gesture model is included, so there is nothing else to download.

## Run

```bash
.venv/bin/python hand_tracker.py
```

macOS needs two permissions for the app you run it from, such as Terminal. Both are in **System Settings → Privacy & Security**:

1. **Camera**, so it can see your hand.
2. **Accessibility**, so it can press keys. Without it, only volume works, and more slowly.

Restart the script after changing either one.

### Keys

Click the video window first.

| Key | Action |
| --- | --- |
| `a` | Turn gesture actions on or off |
| `c` | Switch camera |
| `q` or `Esc` | Quit |

To start with a specific camera, add its number: `.venv/bin/python hand_tracker.py 0`

## How it works

1. A background thread reads the webcam and keeps only the newest frame, which avoids lag.
2. MediaPipe's Gesture Recognizer returns 21 landmarks per hand and a gesture name.
3. Extra checks on those landmarks find what MediaPipe doesn't: pointing down, pinches, L shapes and swipes.
4. A gesture must appear in 2 frames in a row before it counts. Swipes also survive short gaps when a fast hand blurs, and ignore your hand moving back.
5. The matching key press is sent to macOS.

## Customize

The settings are constants near the top of `hand_tracker.py`:

| Setting | Effect |
| --- | --- |
| `GESTURE_HOLD_FRAMES` | Raise it if gestures trigger by accident |
| `SWIPE_MIN_DX` | How far a swipe must travel, as a fraction of the frame width |
| `VOLUME_REPEAT_S` | Time between volume steps |
| `FIST_COOLDOWN_S` | Minimum time between Space presses |

To give another gesture an action, add it to `on_event()`.

## Troubleshooting

- **It opens the wrong camera:** press `c`. A nearby iPhone can show up as a camera through Continuity Camera.
- **The fist does nothing:** check the Accessibility permission, and make sure the video is the window in front.
- **Swipes don't switch desktops:** you need a second desktop or full-screen app, and the "Move left/right a space" shortcuts turned on in Keyboard settings.
- **It uses a lot of battery:** it analyzes every camera frame, so quit it when you're done.

## Credits

Hand tracking and the bundled `gesture_recognizer.task` model are from [Google MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0). Video display uses [OpenCV](https://opencv.org).

## License

The code is released under the [MIT License](LICENSE). The bundled MediaPipe model keeps its own Apache 2.0 license.
