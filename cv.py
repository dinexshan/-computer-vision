
import cv2
import mediapipe as mp


hands_module = mp.solutions.hands
drawing_tools = mp.solutions.drawing_utils

# IDs for the tips of each finger (Thumb, Index, Middle, Ring, Pinky)
FINGER_TIPS = [4, 8, 12, 16, 20]


def count_fingers(hand_data, hand_side):
  
    landmarks = hand_data.landmark
    fingers_extended = []

    if hand_side == "Right":
        is_thumb_up = landmarks[FINGER_TIPS[0]].x < landmarks[FINGER_TIPS[0] - 1].x
    else:
        is_thumb_up = landmarks[FINGER_TIPS[0]].x > landmarks[FINGER_TIPS[0] - 1].x
    fingers_extended.append(is_thumb_up)

    for tip_id in FINGER_TIPS[1:]:
        is_finger_up = landmarks[tip_id].y < landmarks[tip_id - 2].y
        fingers_extended.append(is_finger_up)

    return sum(fingers_extended)


def main():
    camera = cv2.VideoCapture(0)

    with hands_module.Hands(min_detection_confidence=0.7,
                            min_tracking_confidence=0.6,
                            max_num_hands=2) as hands_detector:

        while True:
            success, frame = camera.read()
            if not success:
                break


            frame = cv2.flip(frame, 1)

     
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands_detector.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks, hand_label in zip(results.multi_hand_landmarks, results.multi_handedness):


                    drawing_tools.draw_landmarks(frame, hand_landmarks, hands_module.HAND_CONNECTIONS)

                    side = hand_label.classification[0].label

                    total_fingers = count_fingers(hand_landmarks, side)

                    h, w, _ = frame.shape
                    x_min = min([lm.x for lm in hand_landmarks.landmark]) * w
                    y_min = min([lm.y for lm in hand_landmarks.landmark]) * h

                    cv2.putText(frame, f"{side} Hand - {total_fingers} Fingers",
                                (int(x_min), int(y_min) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)      
                cv2.imshow("Finger Counter", frame)

           
            if cv2.waitKey(1) & 0xFF == 27:
                break

   
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
