import cv2

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    print("Using mediapipe (official).")
except Exception:
    try:
        import mediapipe_silicon as mp
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
    except Exception:
        raise ImportError("Could not import mediapipe.")

def fingers_up(hand_landmarks, handedness_str):
    tips_ids = [4, 8, 12, 16, 20]
    lm = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    fingers = []

    if handedness_str == "Right":
        fingers.append(1 if lm[tips_ids[0]][0] < lm[2][0] else 0)
    else:
        fingers.append(1 if lm[tips_ids[0]][0] > lm[2][0] else 0)

    for id in range(1, 5):
        tip_y = lm[tips_ids[id]][1]
        pip_y = lm[tips_ids[id] - 2][1]
        fingers.append(1 if tip_y < pip_y else 0)

    return fingers

def detect_gesture(fingers):
    # fingers = [thumb, index, middle, ring, pinky]
    if fingers == [0,0,0,0,0]:
        return "Fist"
    if fingers == [1,1,1,1,1]:
        return "Open Palm"
    if fingers == [0,1,1,0,0]:
        return "Victory (V)"
    if fingers == [1,0,0,0,0]:
        return "Thumbs Up"
    return "Unknown"

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        return

    with mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Can't receive frame. Exiting...")
                break

            frame = cv2.flip(frame, 1)  # mirror image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            gesture_text = ""

            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    handedness = results.multi_handedness[idx].classification[0].label
                    f_up = fingers_up(hand_landmarks, handedness)
                    gesture_text = detect_gesture(f_up)

                    cv2.putText(frame, f"Fingers: {f_up}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            cv2.putText(frame, f"Gesture: {gesture_text}", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
            cv2.imshow("Hand Sign Detection", frame)

            # Quit with 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()