from ultralytics import YOLO
import cv2
import math
import speech_recognition as sr
import re
import pygame
import keyboard

# Initialize sound system
pygame.mixer.init()

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height


model = YOLO("Competition/best v4.pt")

# Object classes
classNames = ["711", "Rubbish bin", "Stairs", "Mcdonald"]

# Speech recognizer
w = sr.Recognizer()
RecognizedText = "NULL"

# Play the required sound file
def LoadVoice(SoundFilePath):
    pygame.mixer.music.load(SoundFilePath)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

# Determine the direction of the detected object
def determine_direction(x1, x2, frame_width):
    # Calculate the center of the bounding box
    center_x = (x1 + x2) / 2
    # Divide the frame into 5 vertical parts
    segment_width = frame_width / 5
    if center_x <= segment_width:
        return "10 o'clock"
    elif center_x <= 2 * segment_width:
        return "11 o'clock"
    elif center_x <= 3 * segment_width:
        return "12 o'clock"
    elif center_x <= 4 * segment_width:
        return "1 o'clock"
    else:
        return "2 o'clock"

# Output message based on different scenarios
def VoiceOutput(cls, frame_width, x1, x2):
    global RecognizedText
    if (re.search("垃圾桶", RecognizedText) is not None) and (classNames[cls] == "Rubbish bin"):
        LoadVoice("Competition/voice/前方有垃圾桶.mp3")
        RecognizedText = "NULL"
    elif (re.search("麥當勞", RecognizedText) is not None) and (classNames[cls] == "Mcdonald"):
        LoadVoice("Competition/voice/前方有麥當勞.mp3")
        RecognizedText = "NULL"
    elif (re.search("7仔", RecognizedText) is not None) and (classNames[cls] == "711"):
        LoadVoice("Competition/voice/前方有7仔.mp3")
        RecognizedText = "NULL"

    if classNames[cls] == "Stairs":
        LoadVoice("Competition/voice/前方有樓梯 小心啲.mp3")

    # Determine and print the direction
    direction = determine_direction(x1, x2, frame_width)
    print(f"Object direction: {direction}")

# Main loop
while True:
    # Speech recognition when "a" is pressed
    while keyboard.is_pressed("a"):
        with sr.Microphone() as source:
            audio = w.listen(source)
        try:
            RecognizedText = w.recognize_google(audio, language="yue")
            print(f"Recognized Text: {RecognizedText}")
        except sr.UnknownValueError:
            print("Unknown Error")

    success, img = cap.read()
    if not success:
        print("Failed to capture frame")
        break

    results = model(img, conf=0.5)

    # Process detection results
    for r in results:
        boxes = r.boxes

        for box in boxes:
            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Draw the bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # Confidence score
            confidence = math.ceil((box.conf[0] * 100)) / 100
            print(f"Confidence: {confidence}")

            # Class name
            cls = int(box.cls[0])
            print(f"Class name: {classNames[cls]}")

            # Display class name on the frame
            org = (x1, y1)
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            cv2.putText(img, classNames[cls], org, font, fontScale, color, thickness)

            # Handle voice output and direction detection
            VoiceOutput(cls, img.shape[1], x1, x2)

    # Show the video feed
    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()