# 🚗 Car Parking Slot Detection using YOLOv8

A real-time Smart Parking Slot Detection system that uses **YOLOv8 deep learning model** to automatically detect vehicles and determine free and occupied parking spaces from video streams.

---

## 📌 Features
- Real-time vehicle detection using YOLOv8  
- Slot-wise parking occupancy detection  
- Automatic Free / Occupied classification  
- Live free-space counter  
- Works in day/night and crowded parking environments  
- Supports cars, buses, trucks, and motorcycles  

---

## 🧠 How It Works
1. YOLOv8 detects vehicles in each video frame  
2. Predefined parking slot coordinates are loaded  
3. Each slot is checked for vehicle overlap  
4. Slots are marked as:
   - 🟢 Green – Free  
   - 🔴 Red – Occupied  
5. Live parking availability is displayed  

---

## 🛠 Technologies Used
- Python  
- OpenCV  
- Ultralytics YOLOv8  
- CvZone  
- Pickle  

---

## 🚀 Installation
```bash
pip install ultralytics opencv-python cvzone
