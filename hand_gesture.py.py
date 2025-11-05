import cv2
import mediapipe as mp
import serial
import time

arduino = serial.Serial(port='COM4', baudrate=9600, timeout=1)
time.sleep(2) 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)  
mp_drawing = mp.solutions.drawing_utils

def detect_fingers(hand_landmarks):
    finger_tips = [8, 12, 16, 20]  
    thumb_tip = 4
    finger_states = [0, 0, 0, 0, 0]

    if hand_landmarks.landmark[thumb_tip].x < hand_landmarks.landmark[thumb_tip - 1].x:
        finger_states[0] = 1

    for idx, tip in enumerate(finger_tips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            finger_states[idx + 1] = 1

    return finger_states

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_image)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_states = detect_fingers(hand_landmarks)

            arduino.write(bytes(finger_states))

            cv2.putText(image, f'Fingers: {finger_states}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Tracking", image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
arduino.close()
cv2.destroyAllWindows()
