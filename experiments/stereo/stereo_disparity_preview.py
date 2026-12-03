import cv2
import numpy as np

LEFT_INDEX = 0
RIGHT_INDEX = 1

left_cam = cv2.VideoCapture(LEFT_INDEX)
right_cam = cv2.VideoCapture(RIGHT_INDEX)

left_cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
left_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
right_cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
right_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

stereo = cv2.StereoBM_create(numDisparities=16*6, blockSize=15)

print("Press Q to quit")

while True:
    retL, frameL = left_cam.read()
    retR, frameR = right_cam.read()

    if not retL or not retR:
        break

    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR)

    # Normalize for display
    disp_display = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_display = np.uint8(disp_display)

    cv2.imshow("Left", frameL)
    cv2.imshow("Disparity", disp_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
