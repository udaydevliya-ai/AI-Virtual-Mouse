"""
AI_MOUSE.py - AI Virtual Mouse for MacBook (Apple Silicon M1/M2/M3) + macOS
=========================================================================

Control your Mac's mouse with hand gestures in front of the built-in webcam.

Libraries:
  - OpenCV      : webcam capture + drawing the preview window
  - MediaPipe   : 21 hand landmarks, using the modern *Tasks API*
                  (mediapipe.tasks.python.vision.HandLandmarker).
                  The old `mp.solutions.hands` API is deprecated and has been
                  REMOVED from recent MediaPipe releases, so it is not used here.
  - NumPy       : coordinate mapping
  - PyAutoGUI   : moves / clicks / scrolls the real mouse

GESTURES  (hold your palm facing the camera, fingers pointing up)
------------------------------------------------------------------
  ☝️  Index finger up only              -> MOVE the cursor
  🤏  Index pose + quick thumb pinch      -> LEFT CLICK
  🤏  Index pose + pinch and HOLD, move   -> DRAG & DROP (release pinch = drop)
  ✌️  Index + middle up, move hand up/dn  -> SCROLL up / down
  🤘  Index + pinky up                    -> RIGHT CLICK
  🤟  Index + middle + ring up            -> DOUBLE CLICK
  ✋  All four fingers up / ✊ fist        -> PAUSE (nothing happens)

  ESC (with the camera window focused)  -> quit

The first run downloads the small MediaPipe hand model (~7.5 MB) into the
same folder as this file (hand_landmarker.task). After that it works offline.
"""

# =====================================================================
# 1. IMPORTS (with friendly error messages if something is missing)
# =====================================================================
import math
import os
import platform
import ssl
import sys
import time
import urllib.request

try:
    import cv2
except ImportError:
    sys.exit("❌ OpenCV is not installed. Run:  pip install opencv-python")

try:
    import numpy as np
except ImportError:
    sys.exit("❌ NumPy is not installed. Run:  pip install numpy")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
except ImportError as error:
    sys.exit(
        "❌ MediaPipe (with the Tasks API) could not be imported.\n"
        f"   Details: {error}\n"
        "   Fix:  pip install --upgrade mediapipe"
    )

try:
    import pyautogui
except ImportError:
    sys.exit("❌ PyAutoGUI is not installed. Run:  pip install pyautogui")


# =====================================================================
# 2. SETTINGS  - change these to tune the behaviour
# =====================================================================
CAMERA_INDEX = 0            # 0 = built-in FaceTime camera. Try 1 if it fails.
CAMERA_WIDTH = 640          # smaller = faster
CAMERA_HEIGHT = 480

FRAME_MARGIN = 110          # purple box inside the camera image. Moving your
                            # finger inside this box covers the whole screen.
                            # Bigger margin = less hand movement needed.

# Cursor smoothing (adaptive): slow hand -> strong smoothing (precise),
# fast hand -> light smoothing (responsive).
SMOOTH_MIN = 0.12           # 0..1, smoothing when the hand moves slowly
SMOOTH_MAX = 0.55           # 0..1, smoothing when the hand moves fast
SMOOTH_SPEED_PX = 60        # screen pixels/frame that count as "fast"
DEAD_ZONE_PX = 1.5          # ignore tiny jitter smaller than this

# Pinch detection is measured relative to your hand size, so it works
# whether your hand is near or far from the camera.
PINCH_ON = 0.28             # thumb-index distance / palm size -> "pinched"
PINCH_OFF = 0.40            # must open wider than this to "release" (prevents flicker)

DRAG_HOLD_TIME = 0.45       # hold the pinch this long (seconds) to start dragging
CLICK_COOLDOWN = 0.30       # minimum seconds between two left clicks
ACTION_COOLDOWN = 0.80      # minimum seconds between right/double clicks
STABLE_FRAMES = 4           # a gesture must be seen this many frames in a row

SCROLL_STEP_PX = 12         # hand movement (camera pixels) for one scroll tick
SCROLL_AMOUNT = 2           # scroll "lines" per tick (macOS: small numbers)
INVERT_SCROLL = False       # set True if scrolling feels reversed

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

WINDOW_NAME = "AI Virtual Mouse  (ESC = quit)"

# PyAutoGUI settings
pyautogui.PAUSE = 0          # no artificial delay after each action
pyautogui.FAILSAFE = True    # slam the REAL mouse into a screen corner = emergency stop

# The 21 MediaPipe hand landmark indices we use
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

# Lines between landmarks, used to draw the hand skeleton (21 points)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (1, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
]

# Gesture names
G_NONE = "No hand"
G_MOVE = "Move"
G_SCROLL = "Scroll"
G_RIGHT = "Right click"
G_DOUBLE = "Double click"
G_PAUSE = "Paused"
G_UNKNOWN = "Unknown"


# =====================================================================
# 3. macOS PERMISSION HELPERS
# =====================================================================
IS_MAC = platform.system() == "Darwin"


def print_camera_help():
    """Explain how to allow camera access on macOS."""
    print(
        "\n📷 Could not read from the webcam.\n"
        "   On macOS:\n"
        "   1. Open  System Settings → Privacy & Security → Camera\n"
        "   2. Turn ON the app you run Python from (Visual Studio Code / Terminal)\n"
        "   3. QUIT that app completely (Cmd+Q) and open it again\n"
        "   4. Close other apps using the camera (FaceTime, Zoom, Photo Booth...)\n"
        "   5. If you have an external camera, try CAMERA_INDEX = 1\n"
    )


def print_accessibility_help():
    """Explain how to allow mouse control on macOS."""
    print(
        "\n🖱️  Accessibility permission is missing - the cursor will NOT move/click.\n"
        "   On macOS:\n"
        "   1. Open  System Settings → Privacy & Security → Accessibility\n"
        "   2. Click '+', add Visual Studio Code (or Terminal) and turn it ON\n"
        "   3. QUIT that app completely (Cmd+Q) and open it again\n"
    )


def has_accessibility_permission():
    """
    Ask macOS whether this process may control the mouse.
    Returns True / False, or None if we cannot tell (e.g. not on a Mac).
    Uses the official AXIsProcessTrusted() function via ctypes - no extra installs.
    """
    if not IS_MAC:
        return None
    try:
        import ctypes
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return None


# =====================================================================
# 4. MODEL DOWNLOAD + HAND LANDMARKER SETUP
# =====================================================================
def get_model_path():
    """Return the path to hand_landmarker.task, downloading it the first time."""
    folder = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(folder, MODEL_FILENAME)

    if os.path.isfile(model_path) and os.path.getsize(model_path) > 1_000_000:
        return model_path

    print("⬇️  Downloading MediaPipe hand model (first run only)...")
    temp_path = model_path + ".part"

    # python.org installers on macOS sometimes lack SSL certificates.
    # If 'certifi' is available we use its certificates.
    context = None
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()

    try:
        with urllib.request.urlopen(MODEL_URL, context=context, timeout=60) as response, \
                open(temp_path, "wb") as out_file:
            out_file.write(response.read())
        os.replace(temp_path, model_path)
        print(f"✅ Model saved to {model_path}")
        return model_path
    except Exception as error:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        sys.exit(
            f"❌ Could not download the model: {error}\n\n"
            "   Fix option A (SSL error on Mac): run this once in Terminal\n"
            "       open '/Applications/Python 3.11/Install Certificates.command'\n"
            "   Fix option B: download it manually into the project folder:\n"
            f"       curl -L -o \"{model_path}\" \"{MODEL_URL}\"\n"
        )


def create_hand_landmarker(model_path):
    """Create a MediaPipe HandLandmarker in VIDEO mode (best for webcam frames)."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    try:
        return vision.HandLandmarker.create_from_options(options)
    except Exception as error:
        sys.exit(
            f"❌ Could not start MediaPipe HandLandmarker: {error}\n"
            f"   Try deleting {model_path} so it downloads again."
        )


# =====================================================================
# 5. WEBCAM
# =====================================================================
def open_camera():
    """Open the webcam. On macOS we use the native AVFoundation backend."""
    backend = cv2.CAP_AVFOUNDATION if IS_MAC else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)   # fallback: let OpenCV choose
    if not cap.isOpened():
        print_camera_help()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    # The first frames can fail while macOS shows the permission pop-up
    # or while the camera warms up, so we retry for ~3 seconds.
    start = time.time()
    while time.time() - start < 3.0:
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        time.sleep(0.1)

    cap.release()
    print_camera_help()
    return None


# =====================================================================
# 6. SMALL MATH HELPERS
# =====================================================================
def distance(p1, p2):
    """Straight-line distance between two (x, y) points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def palm_size(points):
    """Wrist -> middle-finger knuckle distance. Used to normalise other distances."""
    return max(distance(points[WRIST], points[MIDDLE_MCP]), 1.0)


def fingers_up(points):
    """
    Return [index, middle, ring, pinky] as True/False (finger extended or folded).
    A finger is 'up' when its tip is clearly farther from the wrist than its
    middle joint. This works even if your hand is slightly tilted.
    """
    wrist = points[WRIST]
    pairs = [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
             (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]
    return [distance(points[tip], wrist) > distance(points[pip], wrist) * 1.10
            for tip, pip in pairs]


def classify_pose(up, pinched):
    """Turn finger states into one gesture name."""
    index, middle, ring, pinky = up

    # Pinching while the other three fingers are folded = MOVE pose
    # (the pinch itself is handled as click/drag inside MOVE).
    if pinched and not middle and not ring and not pinky:
        return G_MOVE
    if index and not middle and not ring and not pinky:
        return G_MOVE
    if index and middle and not ring and not pinky:
        return G_SCROLL
    if index and pinky and not middle and not ring:
        return G_RIGHT
    if index and middle and ring and not pinky:
        return G_DOUBLE
    if all(up) or not any(up):
        return G_PAUSE
    return G_UNKNOWN


# =====================================================================
# 7. CURSOR SMOOTHER
# =====================================================================
class CursorSmoother:
    """Adaptive exponential smoothing: steady when slow, quick when fast."""

    def __init__(self, start_x, start_y):
        self.x = float(start_x)
        self.y = float(start_y)

    def reset(self, x, y):
        self.x, self.y = float(x), float(y)

    def update(self, target_x, target_y):
        dx = target_x - self.x
        dy = target_y - self.y
        dist = math.hypot(dx, dy)
        if dist < DEAD_ZONE_PX:              # ignore micro-jitter
            return self.x, self.y
        speed = min(dist / SMOOTH_SPEED_PX, 1.0)
        alpha = SMOOTH_MIN + (SMOOTH_MAX - SMOOTH_MIN) * speed
        self.x += dx * alpha
        self.y += dy * alpha
        return self.x, self.y


# =====================================================================
# 8. GESTURE CONTROLLER - turns hand landmarks into mouse actions
# =====================================================================
class GestureController:
    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()
        cur = pyautogui.position()
        self.smoother = CursorSmoother(cur.x, cur.y)

        self.raw_gesture = G_NONE        # what we see this frame
        self.stable_gesture = G_NONE     # confirmed after STABLE_FRAMES
        self.same_count = 0
        self.status = G_NONE             # text shown on screen

        self.pinched = False
        self.pinch_start = 0.0
        self.dragging = False
        self.last_click = 0.0
        self.last_action = 0.0
        self.action_fired = False        # one-shot gestures fire once per pose
        self.scroll_prev_y = None
        self.scroll_accum = 0.0
        self.was_moving = False

    # ---------- mouse helpers ----------
    def _move_cursor(self, finger_x, finger_y, frame_w, frame_h):
        """Map finger position (inside the purple box) to screen and move smoothly."""
        target_x = np.interp(finger_x, (FRAME_MARGIN, frame_w - FRAME_MARGIN), (0, self.screen_w))
        target_y = np.interp(finger_y, (FRAME_MARGIN, frame_h - FRAME_MARGIN), (0, self.screen_h))
        if not self.was_moving:
            # Re-sync with the real cursor in case you used the trackpad meanwhile
            cur = pyautogui.position()
            self.smoother.reset(cur.x, cur.y)
            self.was_moving = True
        x, y = self.smoother.update(target_x, target_y)
        # Stay 2 px away from the edges so PyAutoGUI's corner fail-safe isn't triggered
        x = min(max(x, 2), self.screen_w - 3)
        y = min(max(y, 2), self.screen_h - 3)
        pyautogui.moveTo(x, y)

    def release_drag(self):
        """Always safe to call - lets go of the mouse button if we were dragging."""
        if self.dragging:
            pyautogui.mouseUp()
            self.dragging = False
        self.pinched = False

    # ---------- main entry, called once per frame ----------
    def update(self, points, frame_w, frame_h):
        """points = list of 21 (x, y) pixel positions, or None if no hand."""
        now = time.time()

        if points is None:
            self.release_drag()
            self.raw_gesture = self.stable_gesture = self.status = G_NONE
            self.same_count = 0
            self.scroll_prev_y = None
            self.was_moving = False
            return

        # Pinch with hysteresis (needs to open wider to release than to close)
        pinch_ratio = distance(points[THUMB_TIP], points[INDEX_TIP]) / palm_size(points)
        pinch_now = pinch_ratio < (PINCH_OFF if self.pinched else PINCH_ON)

        gesture = classify_pose(fingers_up(points), pinch_now)

        # Debounce: only trust a gesture after it is stable for several frames.
        # This prevents accidental clicks while your fingers change position.
        if gesture == self.raw_gesture:
            self.same_count += 1
        else:
            self.raw_gesture = gesture
            self.same_count = 1
        if self.same_count >= STABLE_FRAMES and self.stable_gesture != gesture:
            self.stable_gesture = gesture
            self.action_fired = False          # new pose -> one-shot action allowed

        g = self.stable_gesture

        # Leaving MOVE while dragging -> drop the item (safety)
        if g != G_MOVE and (self.dragging or self.pinched):
            self.release_drag()
        if g != G_MOVE:
            self.was_moving = False
        if g != G_SCROLL:
            self.scroll_prev_y = None
            self.scroll_accum = 0.0

        if g == G_MOVE:
            self._handle_move(points, pinch_now, now, frame_w, frame_h)
        elif g == G_SCROLL:
            self._handle_scroll(points)
        elif g == G_RIGHT:
            self._handle_one_shot("right", now)
        elif g == G_DOUBLE:
            self._handle_one_shot("double", now)
        else:
            self.status = g

    def _handle_move(self, points, pinch_now, now, frame_w, frame_h):
        ix, iy = points[INDEX_TIP]

        if pinch_now and not self.pinched:
            # Pinch just started: remember the time, freeze the cursor so the
            # click lands exactly where you were pointing.
            self.pinched = True
            self.pinch_start = now
            self.status = "Pinch..."
            return

        if pinch_now and self.pinched:
            if not self.dragging and now - self.pinch_start >= DRAG_HOLD_TIME:
                pyautogui.mouseDown()          # start DRAG
                self.dragging = True
            if self.dragging:
                self._move_cursor(ix, iy, frame_w, frame_h)
                self.status = "Dragging"
            else:
                self.status = "Pinch..."
            return

        if not pinch_now and self.pinched:
            # Pinch released
            self.pinched = False
            if self.dragging:
                pyautogui.mouseUp()            # DROP
                self.dragging = False
                self.status = "Dropped"
            elif now - self.last_click >= CLICK_COOLDOWN:
                pyautogui.click()              # LEFT CLICK
                self.last_click = now
                self.status = "Left click"
            return

        # Normal pointing
        self._move_cursor(ix, iy, frame_w, frame_h)
        self.status = G_MOVE

    def _handle_scroll(self, points):
        # Use the midpoint of index + middle fingertips
        y = (points[INDEX_TIP][1] + points[MIDDLE_TIP][1]) / 2.0
        if self.scroll_prev_y is None:
            self.scroll_prev_y = y
            self.status = G_SCROLL
            return
        delta = self.scroll_prev_y - y                # hand up = positive
        self.scroll_prev_y = y
        # A sudden big jump usually means fingers are changing pose
        # (or tracking glitched), not a real scroll - ignore it.
        if abs(delta) > palm_size(points) * 0.3:
            return
        self.scroll_accum += delta

        direction = -1 if INVERT_SCROLL else 1
        while abs(self.scroll_accum) >= SCROLL_STEP_PX:
            step = 1 if self.scroll_accum > 0 else -1
            pyautogui.scroll(step * SCROLL_AMOUNT * direction)
            self.scroll_accum -= step * SCROLL_STEP_PX
            self.status = "Scroll up" if step * direction > 0 else "Scroll down"
        if abs(self.scroll_accum) < 1:
            self.status = G_SCROLL

    def _handle_one_shot(self, kind, now):
        """Right click / double click: fire once per pose, with a cooldown."""
        if not self.action_fired and now - self.last_action >= ACTION_COOLDOWN:
            if kind == "right":
                pyautogui.rightClick()
                self.status = "Right click!"
            else:
                pyautogui.doubleClick()
                self.status = "Double click!"
            self.last_action = now
            self.action_fired = True
        elif self.action_fired:
            self.status = (G_RIGHT if kind == "right" else G_DOUBLE) + " (done)"


# =====================================================================
# 9. DRAWING
# =====================================================================
def draw_hand(frame, points):
    """Draw the 21 landmarks and the skeleton lines."""
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for i, p in enumerate(points):
        color = (0, 255, 0) if i in (THUMB_TIP, INDEX_TIP) else (0, 0, 255)
        cv2.circle(frame, p, 5, color, cv2.FILLED)


def draw_overlay(frame, fps, status, dragging):
    """FPS, gesture status, active area box and a small help legend."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (FRAME_MARGIN, FRAME_MARGIN),
                  (w - FRAME_MARGIN, h - FRAME_MARGIN), (255, 0, 255), 2)

    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), cv2.FILLED)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    color = (0, 0, 255) if dragging else (0, 255, 255)
    cv2.putText(frame, f"Gesture: {status}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    help_lines = [
        "1 finger: move | pinch: click | hold pinch: drag",
        "2 fingers: scroll | index+pinky: right | 3 fingers: double",
        "open palm / fist: pause | ESC: quit",
    ]
    for i, line in enumerate(help_lines):
        y = h - 50 + i * 18
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


# =====================================================================
# 10. MAIN PROGRAM
# =====================================================================
def main():
    print("=" * 60)
    print(" AI Virtual Mouse")
    print(f" Python {platform.python_version()} | {platform.system()} {platform.machine()}")
    print(f" OpenCV {cv2.__version__} | MediaPipe {mp.__version__} | "
          f"NumPy {np.__version__} | PyAutoGUI {pyautogui.__version__}")
    print("=" * 60)

    if IS_MAC and platform.machine() != "arm64":
        print("⚠️  Python is running under Rosetta (x86_64). It works, but a native\n"
              "   arm64 Python is faster on Apple Silicon.")

    # --- permissions check ---
    if has_accessibility_permission() is False:
        print_accessibility_help()
        print("   Continuing anyway: you will see the camera window, but the mouse won't move.\n")

    # --- model + camera ---
    landmarker = create_hand_landmarker(get_model_path())
    cap = open_camera()
    if cap is None:
        landmarker.close()
        sys.exit(1)

    controller = GestureController()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CAMERA_WIDTH, CAMERA_HEIGHT)

    prev_time = time.time()
    fps = 0.0
    last_timestamp_ms = -1
    failed_reads = 0

    print("✅ Running. Show your hand to the camera. Press ESC in the video window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads > 30:
                    print("❌ Webcam stopped sending frames.")
                    print_camera_help()
                    break
                time.sleep(0.03)
                continue
            failed_reads = 0

            frame = cv2.flip(frame, 1)                 # mirror view = natural movement
            frame_h, frame_w = frame.shape[:2]

            # MediaPipe needs RGB images and strictly increasing timestamps (ms)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            points = None
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]        # 21 normalised landmarks
                points = [(int(lm.x * frame_w), int(lm.y * frame_h)) for lm in hand]
                draw_hand(frame, points)

            controller.update(points, frame_w, frame_h)

            # FPS (smoothed so the number doesn't jump around)
            now = time.time()
            instant_fps = 1.0 / max(now - prev_time, 1e-6)
            fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1
            prev_time = now

            draw_overlay(frame, fps, controller.status, controller.dragging)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:                              # ESC
                print("👋 ESC pressed - exiting.")
                break
            # Also exit if the window's red close button was clicked
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    except pyautogui.FailSafeException:
        print("🛑 PyAutoGUI fail-safe: mouse was pushed into a screen corner. Stopping.")
    except KeyboardInterrupt:
        print("👋 Stopped with Ctrl+C.")
    finally:
        # Clean up everything, even after an error
        try:
            controller.release_drag()
        except Exception:
            pass
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        for _ in range(5):                             # macOS needs a few loops to close windows
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
    