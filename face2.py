import cv2
from simple_facerac import SimpleFacerec

# Load face recognizer
sfr = SimpleFacerec()
sfr.load_encoding_images("images/")

# Start camera
cap1=cv2.VideoCapture(0,cv2.CAP_DSHOW)
process_this_frame = True
try:
    while True:
        ret, frame = cap1.read()
        if not ret:
            break

        if process_this_frame:
            face_locations, face_names = sfr.detect_known_faces(frame)

        process_this_frame = not process_this_frame
        # Draw boxes and names
        for face_loc, name in zip(face_locations, face_names):
            y1, x2, y2, x1 = face_loc[0], face_loc[1], face_loc[2], face_loc[3]
            
            color = (0, 255, 0) if name != "UnKnown" else (0, 0, 255)
            cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 1, color, 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        cv2.imshow("Face Recognition", frame)

        key = cv2.waitKey(1)
        if key == ord('s'):
            break

finally:
 cap1.release()
 cv2.destroyAllWindows()
