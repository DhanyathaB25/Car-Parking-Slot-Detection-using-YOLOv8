import cv2
import cvzone
import pickle
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Load parking slots
with open('CarParkPos', 'rb') as f:
    posList = pickle.load(f)

width, height = 107, 48

cap = cv2.VideoCapture("carPark.mp4")

CAR_CLASSES = ["car", "truck", "bus", "motorcycle"]

def is_overlap(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)

while True:
    if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    success, img = cap.read()
    if not success:
        break

    results = model(img, stream=True)

    car_boxes = []

    # Step 1: Detect all cars
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            if label in CAR_CLASSES and conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                car_boxes.append((x1,y1,x2,y2))
                cvzone.cornerRect(img,(x1,y1,x2-x1,y2-y1),l=15)

    free_spaces = 0

    # Step 2: Check each parking slot
    for pos in posList:
        x, y = pos
        slot_box = (x, y, x+width, y+height)

        occupied = False
        for car in car_boxes:
            if is_overlap(slot_box, car):
                occupied = True
                break

        if occupied:
            color = (0,0,255)
        else:
            color = (0,255,0)
            free_spaces += 1

        cv2.rectangle(img, (x,y), (x+width,y+height), color, 2)

    cvzone.putTextRect(img,
                       f'Free Spaces: {free_spaces}/{len(posList)}',
                       (40,60),
                       scale=3,
                       thickness=3)

    cv2.imshow("Smart Parking AI", img)
    cv2.waitKey(10)
