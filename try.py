"""
hand_zoom.py
Real-time hand gesture zoom using MediaPipe hands and OpenCV.

Gesture: distance between thumb tip (landmark 4) and index fingertip (landmark 8).
Short distance -> zoom out (1.0), long distance -> zoom in (max_zoom).
"""

import cv2
import mediapipe as mp
import numpy as np
import time

# Optional: send keyboard events to other apps (uncomment to use)
# import pyautogui

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Parameters (tune these)
CAM_ID = 0
FRAME_W = 1280
FRAME_H = 720
MAX_ZOOM = 3.0        # maximum digital zoom
MIN_ZOOM = 1.0        # minimum digital zoom
SMOOTHING = 0.85      # smoothing factor for zoom changes (0-1). Closer to 1 => smoother

# Distance calibration (in normalized landmark space). We'll map observed distances to zoom.
# These are initial guess values, script will self-calibrate using running min/max if needed.
OBS_MIN_DIST = 0.02   # when fingers very close
OBS_MAX_DIST = 0.35   # when fingers far apart

def interp(x, in_min, in_max, out_min, out_max):
    """Linear interpolation/clamp"""
    if x <= in_min:
        return out_min
    if x >= in_max:
        return out_max
    return out_min + (float(x - in_min) / (in_max - in_min)) * (out_max - out_min)

def crop_and_zoom(frame, center, zoom_factor, out_w, out_h):
    """Crop around center by computed window size and resize back to out_w/out_h"""
    h, w = frame.shape[:2]
    # compute half-width & half-height of crop window
    half_w = int((w / (2 * zoom_factor)))
    half_h = int((h / (2 * zoom_factor)))

    cx = int(center[0])
    cy = int(center[1])

    # ensure crop inside frame
    x1 = max(0, cx - half_w)
    y1 = max(0, cy - half_h)
    x2 = min(w, cx + half_w)
    y2 = min(h, cy + half_h)

    # If crop is too close to border, pad to keep aspect ratio by expanding the other side
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return frame  # fallback

    zoomed = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return zoomed

def main():
    cap = cv2.VideoCapture(CAM_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    # Running calibration values
    obs_min = OBS_MIN_DIST
    obs_max = OBS_MAX_DIST

    zoom_smoothed = 1.0
    prev_time = time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            zoom_target = 1.0
            hand_center_px = (w//2, h//2)  # default center

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                # Extract landmarks we need
                lm = hand_landmarks.landmark
                # Normalized coordinates -> to pixel
                idx_x, idx_y = int(lm[8].x * w), int(lm[8].y * h)   # index tip
                thm_x, thm_y = int(lm[4].x * w), int(lm[4].y * h)   # thumb tip

                # pixel center for cropping (use wrist or average of landmarks)
                cx = int(np.mean([l.x for l in lm]) * w)
                cy = int(np.mean([l.y for l in lm]) * h)
                hand_center_px = (cx, cy)

                # compute normalized distance between the two fingertips (Euclidean on normalized coords)
                dx = lm[8].x - lm[4].x
                dy = lm[8].y - lm[4].y
                norm_dist = (dx*dx + dy*dy) ** 0.5

                # dynamic calibration: optionally expand observed min/max slowly
                # This helps if user hand distance range differs
                obs_min = min(obs_min, norm_dist)
                obs_max = max(obs_max, norm_dist)

                # Map distance to zoom factor (MIN_ZOOM..MAX_ZOOM)
                zoom_target = interp(norm_dist, obs_min, obs_max, MIN_ZOOM, MAX_ZOOM)

                # Draw landmarks and line between thumb & index
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                cv2.circle(frame, (idx_x, idx_y), 6, (0,255,0), -1)
                cv2.circle(frame, (thm_x, thm_y), 6, (0,255,0), -1)
                cv2.line(frame, (idx_x, idx_y), (thm_x, thm_y), (0,255,0), 2)

                # Show measured distance on-screen
                cv2.putText(frame, f"dist:{norm_dist:.3f}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                # Optional: use gesture (e.g., if thumb & index very close -> reset zoom)
                # if norm_dist < 0.03:
                #     zoom_target = MIN_ZOOM

            # Smooth zoom to avoid jitter
            zoom_smoothed = zoom_smoothed * SMOOTHING + zoom_target * (1 - SMOOTHING)

            # Apply digital zoom by cropping centered at hand center
            output_frame = crop_and_zoom(frame, hand_center_px, zoom_smoothed, w, h)

            # overlay UI
            cv2.putText(output_frame, f"Zoom: {zoom_smoothed:.2f}x", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

            # Draw a simple zoom bar
            bar_x = w - 40
            bar_h = int((zoom_smoothed - MIN_ZOOM) / (MAX_ZOOM - MIN_ZOOM + 1e-6) * (h - 100))
            cv2.rectangle(output_frame, (bar_x, 50), (bar_x+15, h-50), (80,80,80), -1)
            cv2.rectangle(output_frame, (bar_x, h-50-bar_h), (bar_x+15, h-50), (0,200,255), -1)

            cv2.imshow("Hand-Zoom", output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

            # Optional: map zoom to system key events (e.g., zoom browser) - BE CAREFUL
            # If you want to send keystrokes, uncomment pyautogui import and below logic.
            # This is naive: send ctrl + '+' or ctrl + '-' based on change
            # zoom_change = zoom_smoothed - zoom_target
            # if abs(zoom_change) > 0.05:
            #     if zoom_smoothed > zoom_target:
            #         pyautogui.hotkey('ctrl', '+')
            #     else:
            #         pyautogui.hotkey('ctrl', '-')

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
