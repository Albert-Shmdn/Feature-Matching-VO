import cv2

STREAM_URL = "http://192.168.0.109:8080/video"

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("FAILED to open stream - check phone IP, WiFi network, and that IP Webcam server is running")
else:
    ret, frame = cap.read()
    if ret:
        print(f"SUCCESS - got frame with shape {frame.shape}")
        cv2.imwrite("test_phone_frame.jpg", frame)
        print("Saved a sample frame as test_phone_frame.jpg - open it to confirm it looks right")
    else:
        print("Stream opened but could not read a frame - try again in a few seconds")

cap.release()
