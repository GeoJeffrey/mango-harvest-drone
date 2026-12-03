import os

import cv2

# ---- CHANGE THIS TO MATCH YOUR BOARD ----
CHESSBOARD_SIZE = (7, 4)  # inner corners

SAVE_LEFT = "calib/left"
SAVE_RIGHT = "calib/right"

os.makedirs(SAVE_LEFT, exist_ok=True)
os.makedirs(SAVE_RIGHT, exist_ok=True)

capL = cv2.VideoCapture(0, cv2.CAP_MSMF)
capR = cv2.VideoCapture(1, cv2.CAP_MSMF)

capL.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
capL.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
capR.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
capR.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not capL.isOpened() or not capR.isOpened():
    raise RuntimeError("Cannot open cameras")

count = 0

print("Press 's' to save stereo pair")
print("Press 'q' to quit")

while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()

    if not retL or not retR:
        break

    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    retL_chess, cornersL = cv2.findChessboardCorners(grayL, CHESSBOARD_SIZE)
    retR_chess, cornersR = cv2.findChessboardCorners(grayR, CHESSBOARD_SIZE)

    if retL_chess:
        cv2.drawChessboardCorners(frameL, CHESSBOARD_SIZE, cornersL, True)

    if retR_chess:
        cv2.drawChessboardCorners(frameR, CHESSBOARD_SIZE, cornersR, True)

    if retL_chess and retR_chess:
        status = "READY - Press S to Save"
        color = (0, 255, 0)
    else:
        status = "Align Chessboard"
        color = (0, 0, 255)

    cv2.putText(frameL, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frameR, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Left", frameL)
    cv2.imshow("Right", frameR)

    key = cv2.waitKey(1)

    if key == ord('s'):
        if retL_chess and retR_chess:
            cv2.imwrite(f"{SAVE_LEFT}/left_{count}.png", frameL)
            cv2.imwrite(f"{SAVE_RIGHT}/right_{count}.png", frameR)
            print(f"Saved pair {count}")
            count += 1
        else:
            print("Chessboard not detected in both cameras. Not saved.")

    if key == ord('q'):
        break

capL.release()
capR.release()
cv2.destroyAllWindows()
