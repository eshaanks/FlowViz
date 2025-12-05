import cv2

def to_gray(frame):
    """Convert color image (BGR) to grayscale."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def normalize_gray(gray):
    """Apply CLAHE to handle lighting variation and enhance contrast."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
