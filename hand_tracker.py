"""
Hand gesture control for macOS.

Shows your webcam with the 21 hand points + skeleton lines, and detects:
  - built-in gestures (fist, open palm, thumbs up/down, peace, pointing, I-love-you)
  - which fingers are up
  - pinch (thumb tip touching index tip)
  - swipes (fast hand movement left / right / up / down)

Actions (see the "actions" section below):
  point up    = volume up while held
  point down  = volume down while held
  fist        = Space (play/pause the video)
  flat hand swipe left/right = go to the desktop / full-screen app on that side
  both hands make an L (photo frame) = full-screen screenshot

Keys:  q or Esc = quit, a = actions on/off, c = switch camera
"""

import collections
import ctypes
import math
import os
import subprocess
import sys
import threading
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    GestureRecognizer,
    GestureRecognizerOptions,
    HandLandmarksConnections,
    RunningMode,
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gesture_recognizer.task")
CAMERA_INDEX = 1   # 0 was the iPhone (Continuity Camera); 1 should be the built-in FaceTime camera
MAX_CAMERAS = 3
MAX_HANDS = 2

# Tuning
PINCH_ON = 0.25          # pinch when thumb-index distance < this * hand size
PINCH_OFF = 0.35         # release when distance > this (gap stops flicker)
SWIPE_WINDOW_S = 0.45    # look at the last 0.45 s of movement
SWIPE_MIN_DX = 0.18      # a left/right swipe must cross 18% of the frame width in that window
SWIPE_MIN_DY = 0.20      # an up/down swipe must cross 20% of the frame height
LOST_KEEP_S = 0.5        # if the hand vanishes (blur) for less than this, keep its path
READY_HOLD_S = 1.5       # after the ready pose, a swipe counts for this long
SWIPE_COOLDOWN_S = 0.6       # wait this long before the next swipe
SWIPE_RETURN_BLOCK_S = 1.2   # ignore the hand moving back the opposite way for this long
OPPOSITE = {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "DOWN", "DOWN": "UP"}
GESTURE_HOLD_FRAMES = 2  # a gesture must be seen this many frames in a row to count

CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]
FINGERTIPS = [4, 8, 12, 16, 20]
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


# ---------------------------------------------------------------- actions ---
# Pointing_Up   -> volume up, repeating while you hold it
# Pointing_Down -> volume down, repeating while you hold it
# Closed_Fist   -> press Space once (play/pause the video)
# Flat hand swiped left / right -> Ctrl+Left / Ctrl+Right (desktop or full-screen app on that side)
# Both hands make an L (thumb + index) like a photo frame -> full-screen screenshot (Cmd+Shift+3)
VOLUME_REPEAT_S = 0.12   # one volume step every 0.12 s while pointing
FIST_COOLDOWN_S = 1.0    # at most one Space press per second
REPEAT_GESTURES = {"Pointing_Up": +1, "Pointing_Down": -1}


def has_accessibility() -> bool:
    """True if macOS lets this app send key presses (Accessibility permission)."""
    try:
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return False


ACCESSIBILITY = has_accessibility()


def _media_key(key: int) -> None:
    """Press a Mac media key (volume up/down, play/pause): instant, shows the volume HUD."""
    from Quartz import CGEventPost, kCGHIDEventTap  # load Quartz before AppKit so CGEvent types match
    from AppKit import NSEvent
    for state in (0xA, 0xB):  # key down, key up
        ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            14, (0, 0), state << 8, 0, 0, None, 8, (key << 16) | (state << 8), -1)
        CGEventPost(kCGHIDEventTap, ev.CGEvent())


class _SlowVolume:
    """Fallback without Accessibility: osascript, one call at a time in a background thread."""

    def __init__(self):
        self.pending = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, steps: int):
        with self.lock:
            self.pending += steps

    def _run(self):
        while True:
            with self.lock:
                steps, self.pending = self.pending, 0
            if steps:
                subprocess.run(["osascript", "-e",
                                f"set volume output volume ((output volume of (get volume settings)) + ({steps * 6}))"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                time.sleep(0.02)


_slow_volume = None


def change_volume(direction: int) -> None:
    """One volume step up (+1) or down (-1)."""
    global _slow_volume
    if ACCESSIBILITY:
        _media_key(0 if direction > 0 else 1)  # NX_KEYTYPE_SOUND_UP / SOUND_DOWN
    else:
        if _slow_volume is None:
            _slow_volume = _SlowVolume()
        _slow_volume.add(direction)


def press_space() -> None:
    """Press and release the Space key (needs Accessibility permission)."""
    from Quartz import CGEventCreateKeyboardEvent, CGEventPost, kCGHIDEventTap
    SPACE = 49
    CGEventPost(kCGHIDEventTap, CGEventCreateKeyboardEvent(None, SPACE, True))
    CGEventPost(kCGHIDEventTap, CGEventCreateKeyboardEvent(None, SPACE, False))


def press_key_with_control(keycode: int) -> None:
    """Press an arrow key while holding Control (Ctrl+Left / Ctrl+Right switch desktops)."""
    from Quartz import (CGEventCreateKeyboardEvent, CGEventPost, CGEventSetFlags, kCGHIDEventTap,
                        kCGEventFlagMaskControl, kCGEventFlagMaskSecondaryFn,
                        kCGEventFlagMaskNumericPad)
    flags = kCGEventFlagMaskControl | kCGEventFlagMaskSecondaryFn | kCGEventFlagMaskNumericPad
    for down in (True, False):
        ev = CGEventCreateKeyboardEvent(None, keycode, down)
        CGEventSetFlags(ev, flags)
        CGEventPost(kCGHIDEventTap, ev)


LEFT_ARROW, RIGHT_ARROW = 123, 124
KEY_3 = 20


def hand_center(lm):
    return ((lm[0].x + lm[9].x) / 2, (lm[0].y + lm[9].y) / 2)


def take_screenshot() -> None:
    """Cmd+Shift+3: the Mac's own full-screen screenshot (saved where your screenshots
    normally go, usually the Desktop)."""
    from Quartz import (CGEventCreateKeyboardEvent, CGEventPost, CGEventSetFlags, kCGHIDEventTap,
                        kCGEventFlagMaskCommand, kCGEventFlagMaskShift)
    for down in (True, False):
        ev = CGEventCreateKeyboardEvent(None, KEY_3, down)
        CGEventSetFlags(ev, kCGEventFlagMaskCommand | kCGEventFlagMaskShift)
        CGEventPost(kCGHIDEventTap, ev)


# Two-hand "frame" (both hands making an L with thumb + index) -> screenshot
FRAME_HOLD_S = 0.4       # hold the frame this long
FRAME_COOLDOWN_S = 3.0   # at most one screenshot every 3 s
FRAME_MIN_APART = 0.15   # the two hands must be at least this far apart (fraction of frame)


def is_l_shape(lm, aspect: float) -> bool:
    """Thumb and index straight and at roughly a right angle; middle + ring curled."""
    wrist = lm[0]
    hand_size = dist(wrist, lm[9]) or 1e-6
    index_straight = dist(lm[8], wrist) > dist(lm[6], wrist) * 1.1
    thumb_out = dist(lm[4], lm[5]) > 0.6 * hand_size
    others_curled = all(dist(lm[t], wrist) < dist(lm[p], wrist) * 1.1 for t, p in [(12, 10), (16, 14)])
    vi = ((lm[8].x - lm[5].x) * aspect, lm[8].y - lm[5].y)   # index direction
    vt = ((lm[4].x - lm[2].x) * aspect, lm[4].y - lm[2].y)   # thumb direction
    n = math.hypot(*vi) * math.hypot(*vt) or 1e-6
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (vi[0] * vt[0] + vi[1] * vt[1]) / n))))
    return index_straight and thumb_out and others_curled and 50 <= angle <= 135


def on_event(event: str, hand_label: str, actions_on: bool = False) -> str | None:
    """Called once each time a new gesture starts. Returns a label if an action ran."""
    print(f"[{time.strftime('%H:%M:%S')}] {hand_label:5s} -> {event}")
    if not actions_on:
        return None
    try:
        if event == "Closed_Fist":
            if not ACCESSIBILITY:
                print("  (Space not sent: turn on Accessibility for your terminal app, then restart)")
                return "SPACE blocked - needs Accessibility"
            press_space()
            return "SPACE (play/pause)"
        if event in ("FLAT SWIPE LEFT", "FLAT SWIPE RIGHT"):
            if not ACCESSIBILITY:
                return "blocked - needs Accessibility"
            left = event.endswith("LEFT")
            press_key_with_control(LEFT_ARROW if left else RIGHT_ARROW)
            return "desktop on the " + ("left" if left else "right")
    except Exception as e:  # an action must never close the tracker
        print(f"  action failed: {e}")
    return None


def is_pointing_down(lm) -> bool:
    """Index finger straight and pointing down, other fingers curled."""
    wrist = lm[0]
    hand_size = dist(wrist, lm[9]) or 1e-6
    index_straight = dist(lm[8], wrist) > dist(lm[6], wrist) * 1.1
    others_curled = all(dist(lm[t], wrist) < dist(lm[p], wrist) * 1.1
                        for t, p in [(12, 10), (16, 14), (20, 18)])
    tip_below = lm[8].y - lm[5].y > 0.5 * hand_size
    return index_straight and others_curled and tip_below


class LatestFrameCamera:
    """Reads the camera in a background thread and keeps only the newest frame,
    so the tracker never works on old, queued-up frames (that caused the lag)."""

    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.frame_id = 0
        self.cond = threading.Condition()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.frame_id = frame, self.frame_id + 1
                self.cond.notify_all()

    def read(self, last_id: int):
        """Wait for a frame newer than last_id; returns (frame, id) or (None, last_id)."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id, timeout=2.0)
            if self.frame_id == last_id:
                return None, last_id
            return self.frame, self.frame_id

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def open_camera(index: int):
    """Open a camera by number, or return None if it doesn't exist / gives no frames."""
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10):  # some cameras need a few tries before the first frame
        ok, _frame = cap.read()
        if ok:
            return LatestFrameCamera(cap)
        time.sleep(0.05)
    cap.release()
    return None


def dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(lm, hand_label: str) -> list[bool]:
    """Which fingers are extended. Works for a hand held upright facing the camera."""
    wrist = lm[0]
    up = []
    # Thumb: tip farther from the pinky base than the thumb's knuckle is.
    up.append(dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.1)
    # Other fingers: tip farther from the wrist than the middle joint.
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        up.append(dist(lm[tip], wrist) > dist(lm[pip], wrist) * 1.1)
    return up


class HandState:
    """Per-hand memory for pinch, swipe and gesture debouncing."""

    def __init__(self):
        self.pinching = False
        self.gesture_candidate = None
        self.gesture_count = 0
        self.current_gesture = None

    def update_gesture(self, name: str):
        """Return the gesture name when it becomes stable, else None."""
        if name == self.gesture_candidate:
            self.gesture_count += 1
        else:
            self.gesture_candidate, self.gesture_count = name, 1
        if self.gesture_count == GESTURE_HOLD_FRAMES and name != self.current_gesture:
            self.current_gesture = name
            return name if name != "None" else None
        return None



def is_ready_pose(lm) -> bool:
    """Ready to swipe: open flat hand facing the camera, OR the hand turned side-on
    with the fingers stacked in one line (straight up, like a karate chop)."""
    up = fingers_up(lm, "")
    if all(up[1:]):
        return True  # flat palm
    wrist = lm[0]
    hand_len = dist(wrist, lm[12]) or 1e-6
    straight = dist(lm[12], wrist) > dist(lm[10], wrist) * 1.05 and \
               dist(lm[8], wrist) > dist(lm[6], wrist) * 1.05
    tips_x = [lm[t].x for t in (8, 12, 16, 20)]
    in_a_line = max(tips_x) - min(tips_x) < 0.30 * hand_len
    upright = lm[12].y < wrist.y - 0.5 * hand_len
    return straight and in_a_line and upright


class SwipeTracker:
    """Follows one hand's palm. Survives short tracking drop-outs during fast moves."""

    def __init__(self):
        self.points = collections.deque()  # (t, x, y)
        self.last_seen = -math.inf
        self.ready_count = 0
        self.ready_until = -math.inf
        self.last_swipe = -math.inf
        self.last_dir = None
        self.flash = None  # (text, until) for the on-screen arrow

    def last_pos(self):
        return self.points[-1][1:] if self.points else None

    def is_ready(self, now):
        return now <= self.ready_until

    def update(self, now, pos, ready_pose):
        if pos is None:
            if now - self.last_seen > LOST_KEEP_S:
                self.points.clear()
                self.ready_count = 0
            return None
        self.last_seen = now
        self.ready_count = self.ready_count + 1 if ready_pose else 0
        if self.ready_count >= 2:
            self.ready_until = now + READY_HOLD_S

        self.points.append((now, *pos))
        while self.points and now - self.points[0][0] > SWIPE_WINDOW_S:
            self.points.popleft()
        if len(self.points) < 2 or now - self.last_swipe < SWIPE_COOLDOWN_S:
            return None

        # biggest move inside the window (from the furthest-back point on either side)
        x, y = pos
        best = max(self.points, key=lambda p: abs(x - p[1]))
        dx, dy = x - best[1], y - best[2]
        if abs(dx) >= SWIPE_MIN_DX and abs(dx) > 1.3 * abs(dy):
            direction = "RIGHT" if dx > 0 else "LEFT"
        else:
            best = max(self.points, key=lambda p: abs(y - p[2]))
            dx, dy = x - best[1], y - best[2]
            if abs(dy) >= SWIPE_MIN_DY and abs(dy) > 1.3 * abs(dx):
                direction = "DOWN" if dy > 0 else "UP"
            else:
                return None

        self.points.clear()
        if direction == OPPOSITE.get(self.last_dir) and now - self.last_swipe < SWIPE_RETURN_BLOCK_S:
            return None  # the hand coming back after a swipe
        armed = self.is_ready(now)
        self.last_swipe, self.last_dir = now, direction
        if armed and direction in ("LEFT", "RIGHT"):
            self.ready_until = -math.inf
            self.flash = ("<<<<<  LEFT" if direction == "LEFT" else "RIGHT  >>>>>", now + 0.6)
            return "FLAT SWIPE " + direction
        return "SWIPE " + direction


def draw_hand(frame, lm, color):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 3)
        cv2.line(frame, pts[a], pts[b], color, 1)
    for i, p in enumerate(pts):
        r = 7 if i in FINGERTIPS else 4
        cv2.circle(frame, p, r, color, -1)
        cv2.circle(frame, p, r, (255, 255, 255), 1)
    return pts


def put(frame, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Model not found at {MODEL_PATH}")

    recognizer = GestureRecognizer.create_from_options(
        GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            # lower than the 0.5 defaults so a blurry, fast-moving hand isn't dropped
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )

    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else CAMERA_INDEX
    cap = open_camera(cam_index)
    if cap is None:  # that camera isn't there (e.g. iPhone not nearby): try the others
        for other in range(MAX_CAMERAS):
            if other != cam_index:
                cap = open_camera(other)
                if cap is not None:
                    cam_index = other
                    break
    if cap is None:
        raise SystemExit(
            "Could not open the camera. On a Mac, allow your terminal app under\n"
            "System Settings > Privacy & Security > Camera, then run again."
        )
    print(f"Using camera {cam_index}. Press c in the window to switch cameras.")

    states = {"Left": HandState(), "Right": HandState()}
    swipe = SwipeTracker()
    frame_start = None          # when the two-hand frame was first seen
    last_shot = -math.inf
    shot_flash_until = -math.inf
    event_log = collections.deque(maxlen=6)
    start = time.monotonic()
    last_ts = -1
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    colors = {"Left": (255, 160, 0), "Right": (0, 200, 255)}  # BGR
    actions_on = True
    last_fist = -math.inf
    last_volume = -math.inf

    print("Hand tracker running. Press q or Esc in the video window to quit.")
    if ACCESSIBILITY:
        print("Accessibility: ON (fast volume keys + Space work)")
    else:
        print("Accessibility: OFF -> fist/Space won't work and volume is slower.\n"
              "  Turn on your terminal app in System Settings > Privacy & Security > Accessibility, then restart.")
    frame_id = 0
    while True:
        frame, frame_id = cap.read(frame_id)
        if frame is None:
            print("Camera frame not received.")
            break
        frame = cv2.flip(frame, 1)  # mirror, so it moves like a mirror
        now = time.monotonic()
        ts = int((now - start) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = recognizer.recognize_for_video(mp_image, ts)

        seen = set()
        volume_indicator = None
        hands = []  # (label, landmarks, pixel points)
        for i, lm in enumerate(result.hand_landmarks):
            label = result.handedness[i][0].category_name if result.handedness and result.handedness[i] else "Right"
            if label in seen:  # two hands with the same label: keep them apart
                label = "Left" if label == "Right" else "Right"
            seen.add(label)
            st = states[label]
            color = colors[label]
            pts = draw_hand(frame, lm, color)
            hands.append((label, lm, pts))

            # Built-in gesture
            g = result.gestures[i][0] if result.gestures and result.gestures[i] else None
            g_name = g.category_name if g else "None"
            g_score = g.score if g else 0.0
            aspect = frame.shape[1] / frame.shape[0]
            if is_l_shape(lm, aspect):  # an L for the screenshot frame, not pointing
                g_name, g_score = "L_Shape", 1.0
            elif is_pointing_down(lm):  # not one of MediaPipe's built-in gestures
                g_name, g_score = "Pointing_Down", 1.0
            new_g = st.update_gesture(g_name)
            if new_g:
                done = None
                if new_g == "Closed_Fist" and now - last_fist < FIST_COOLDOWN_S:
                    print(f"[{time.strftime('%H:%M:%S')}] {label:5s} -> Closed_Fist (cooldown, ignored)")
                else:
                    done = on_event(new_g, label, actions_on)
                    if new_g == "Closed_Fist":
                        last_fist = now
                event_log.appendleft(f"{label}: {new_g}" + (f"  => {done}" if done else ""))

            # Held gestures: keep changing the volume until the hand changes
            if actions_on and st.current_gesture in REPEAT_GESTURES:
                delta = REPEAT_GESTURES[st.current_gesture]
                if now - last_volume >= VOLUME_REPEAT_S:
                    change_volume(delta)
                    last_volume = now
                volume_indicator = "VOLUME UP" if delta > 0 else "VOLUME DOWN"

            # Pinch
            hand_size = dist(lm[0], lm[9]) or 1e-6
            pinch_ratio = dist(lm[4], lm[8]) / hand_size
            if not st.pinching and pinch_ratio < PINCH_ON:
                st.pinching = True
                on_event("PINCH", label)
                event_log.appendleft(f"{label}: PINCH")
            elif st.pinching and pinch_ratio > PINCH_OFF:
                st.pinching = False
                on_event("PINCH RELEASE", label)
            if st.pinching:
                mid = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
                cv2.circle(frame, mid, 14, (0, 255, 0), 3)

            # Info box near the wrist
            up = fingers_up(lm, label)
            wx, wy = pts[0]
            put(frame, f"{label} hand", (wx - 60, wy + 25), 0.6, color)
            put(frame, f"{g_name} ({g_score:.2f})", (wx - 60, wy + 48), 0.55)
            put(frame, "up: " + " ".join(n[0].upper() if u else "." for n, u in zip(FINGER_NAMES, up))
                + f"  [{sum(up)}]", (wx - 60, wy + 70), 0.55)
            put(frame, f"pinch {pinch_ratio:.2f}", (wx - 60, wy + 92), 0.55,
                (0, 255, 0) if st.pinching else (255, 255, 255))

        # Screenshot frame: two hands, both making an L, held apart for a moment
        ls = [h for h in hands if is_l_shape(h[1], frame.shape[1] / frame.shape[0])]
        framing = len(ls) == 2 and dist(ls[0][1][5], ls[1][1][5]) >= FRAME_MIN_APART
        if framing and now - last_shot >= FRAME_COOLDOWN_S:
            if frame_start is None:
                frame_start = now
            held = now - frame_start
            # draw the rectangle between the two hands
            xs = [p[i][0] for _, _, p in ls for i in (4, 8)]
            ys = [p[i][1] for _, _, p in ls for i in (4, 8)]
            cv2.rectangle(frame, (min(xs), min(ys)), (max(xs), max(ys)), (0, 255, 255), 3)
            put(frame, f"FRAME  {min(held / FRAME_HOLD_S, 1):.0%}", (min(xs), min(ys) - 12), 0.8, (0, 255, 255))
            if held >= FRAME_HOLD_S:
                frame_start = None
                last_shot = now
                done = None
                if actions_on:
                    if ACCESSIBILITY:
                        try:
                            take_screenshot()
                            done = "screenshot saved"
                        except Exception as e:
                            print(f"  action failed: {e}")
                    else:
                        done = "blocked - needs Accessibility"
                print(f"[{time.strftime('%H:%M:%S')}] Both  -> FRAME" + (f"  => {done}" if done else ""))
                event_log.appendleft("Both: FRAME" + (f"  => {done}" if done else ""))
                shot_flash_until = now + 0.5
        else:
            frame_start = None
        if now < shot_flash_until:
            h_, w_ = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w_ - 1, h_ - 1), (255, 255, 255), 25)
            put(frame, "SCREENSHOT!", (w_ // 2 - 150, h_ // 2 + 60), 1.6, (255, 255, 255))

        # Swipes: follow the hand closest to where the tracked hand last was
        palm = hand_center
        if hands:
            last = swipe.last_pos()
            label, lm, pts = min(hands, key=lambda h: math.dist(palm(h[1]), last)) if last else hands[0]
            ready = is_ready_pose(lm)
            ev = swipe.update(now, palm(lm), ready)
            if swipe.is_ready(now):
                put(frame, "READY - swipe!", (pts[0][0] - 60, pts[0][1] + 118), 0.6, (0, 255, 0))
            if len(swipe.points) > 1:
                h_, w_ = frame.shape[:2]
                trail = [(int(px * w_), int(py * h_)) for _, px, py in swipe.points]
                for p1, p2 in zip(trail, trail[1:]):
                    cv2.line(frame, p1, p2, (0, 255, 0) if swipe.is_ready(now) else (180, 180, 180), 4)
            if ev:
                done = on_event(ev, label, actions_on)
                event_log.appendleft(f"{label}: {ev}" + (f"  => {done}" if done else ""))
        else:
            swipe.update(now, None, False)
        if swipe.flash and now < swipe.flash[1]:
            h_, w_ = frame.shape[:2]
            put(frame, swipe.flash[0], (w_ // 2 - 170, h_ // 2), 1.6, (0, 255, 0))

        # Forget hands that left the frame
        for label, st in states.items():
            if label not in seen:
                st.current_gesture = st.gesture_candidate = None
                st.pinching = False

        # HUD
        fps_n += 1
        if now - fps_t >= 0.5:
            fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        put(frame, f"FPS {fps:.0f}   hands: {len(result.hand_landmarks)}   cam {cam_index}"
            f"   actions {'ON' if actions_on else 'OFF'}  (a = actions on/off, c = camera, q = quit)",
            (12, 28), 0.6, (0, 255, 0) if actions_on else (0, 0, 255))
        if volume_indicator:
            h, w = frame.shape[:2]
            put(frame, volume_indicator, (w // 2 - 120, h - 40), 1.2, (0, 255, 0))
        for j, e in enumerate(event_log):
            put(frame, e, (12, 62 + j * 26), 0.65, (0, 255, 255) if j == 0 else (200, 200, 200))

        cv2.imshow("Hand Tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            actions_on = not actions_on
            print(f"Actions {'ON' if actions_on else 'OFF'}")
        if key == ord("c"):  # switch to the next camera
            cap.release()
            for step in range(1, MAX_CAMERAS + 1):
                nxt = (cam_index + step) % MAX_CAMERAS
                new_cap = open_camera(nxt)
                if new_cap is not None:
                    cap, cam_index = new_cap, nxt
                    break
            print(f"Switched to camera {cam_index}")
            swipe.points.clear()

    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()


if __name__ == "__main__":
    main()
