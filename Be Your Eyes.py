from ultralytics import YOLO
import cv2
import math 
import speech_recognition as sr
import re
import pygame
import keyboard

pygame.mixer.init()

# start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

FrameWidth = 640

# model
model = YOLO("Competition/best v4.pt")

# object classes
classNames = ["711","Rubbish bin", "Stairs", "Mcdonald"]

#Speech recognizer
w = sr.Recognizer()
RecognizedText = "NULL"

#Play the required sound file
def LoadVoice(SoundFilePath):
    pygame.mixer.music.load(SoundFilePath)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

def VoiceOutputDirection(Direction):
    if Direction == 10:
        LoadVoice("Competition/voice/你嘅十點鐘方向有.mp3")
    elif Direction == 11:
        LoadVoice("Competition/voice/你嘅十一點鐘方向有.mp3")
    elif Direction == 12:
        LoadVoice("Competition/voice/你嘅十二點鐘方向有.mp3")
    elif Direction == 1:
        LoadVoice("Competition/voice/你嘅一點鐘方向有.mp3")
    else:
        LoadVoice("Competition/voice/你嘅兩點鐘方向有.mp3")

#Output message base on different sceniero
def VoiceOutputObject(RecognizedText, classNames, Direction):
    if (re.search("麥當勞", RecognizedText) != None) and (classNames[cls] == "Mcdonald"):
        VoiceOutputDirection(Direction)
        LoadVoice("Competition/voice/麥當勞.mp3")
        RecognizedText = "NULL"
        return RecognizedText
    elif (re.search("垃圾桶", RecognizedText) != None) and (classNames[cls] == "Rubbish bin"):
        VoiceOutputDirection(Direction)
        LoadVoice("Competition/voice/垃圾桶.mp3")
        RecognizedText = "NULL"
        return RecognizedText
    elif (re.search("7仔", RecognizedText) != None) or (re.search("七仔", RecognizedText) != None) and (classNames[cls] == "711"):
        VoiceOutputDirection(Direction)
        LoadVoice("Competition/voice/7仔.mp3")
        RecognizedText = "NULL"
        return RecognizedText
        
    if classNames[cls] == "Stairs":
        VoiceOutputDirection(Direction)
        LoadVoice("Competition/voice/樓梯 小心啲.mp3")

def DirectionDetermination(x1, x2, FrameWidth):
    center = (x1+x2)/2
    
    SegmentWidth = FrameWidth / 5
    if center <= SegmentWidth:
        return 10
    elif center <= 2 * SegmentWidth:
        return 11
    elif center <= 3 * SegmentWidth:
        return 12
    elif center <= 4 * SegmentWidth:
        return 1
    else:
        return 2


while True:
    print(RecognizedText)
    while keyboard.is_pressed("a"):
        with sr.Microphone() as source:
            audio = w.listen(source)
        try:
            RecognizedText = w.recognize_google(audio, language="yue")
            print("Recognized Text:",RecognizedText)
        except sr.UnknownValueError:
            print("Unknown Error")

    success, img = cap.read()
    results = model(img, conf=0.5)
    # coordinates
    for r in results:
        
        boxes = r.boxes

        for box in boxes:
            # bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2) # convert to int values

            # put box in cam
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # confidence
            confidence = math.ceil((box.conf[0]*100))/100
            print("Confidence --->",confidence)

            # class name
            cls = int(box.cls[0])
            print("Class name -->", classNames[cls])

            # object details
            org = [x1, y1]
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2

            cv2.putText(img, classNames[cls], org, font, fontScale, color, thickness)

            Direction = DirectionDetermination(x1,x2, FrameWidth)
            RecognizedText = str(VoiceOutputObject(RecognizedText, classNames, Direction))

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()