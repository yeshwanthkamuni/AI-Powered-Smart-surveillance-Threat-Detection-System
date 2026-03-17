import sys

print("STEP 1: Import Numpy")
try:
    import numpy as np
    print("NUMPY OK:", np.__version__)
except Exception as e:
    print("NUMPY ERROR:", e)

print("STEP 2: Import OpenCV")
try:
    import cv2
    print("CV2 OK:", cv2.__version__)
except Exception as e:
    print("CV2 ERROR:", e)

print("STEP 3: Import Torch")
try:
    import torch
    print("TORCH OK:", torch.__version__)
except Exception as e:
    print("TORCH ERROR:", e)

print("STEP 4: Import Ultralytics YOLO")
try:
    from ultralytics import YOLO
    print("YOLO OK")
except Exception as e:
    print("YOLO ERROR:", e)

print("STEP 5: Import EasyOCR")
try:
    import easyocr
    print("EASYOCR OK")
except Exception as e:
    print("EASYOCR ERROR:", e)

print("ALL DONE.")
