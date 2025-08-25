import face_recognition
import cv2
import os
import glob
import numpy as np

class SimpleFacerec:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.frame_resizing = 0.25  # Resize frames for faster processing

    def load_encoding_images(self, images_path):
        images = glob.glob(os.path.join(images_path, "*.*"))
        print(f"{len(images)} encoding images found.")
        for img_path in images:
            img = cv2.imread(img_path)
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            basename = os.path.basename(img_path)
            name, _ = os.path.splitext(basename)

            encodings = face_recognition.face_encodings(rgb_img)
            if encodings:
                self.known_face_encodings.append(encodings[0])
                self.known_face_names.append(name)
                print(f"Encoded: {name}")
            else:
                print(f"No face found in {basename}")

    def detect_known_faces(self, frame):
        small_frame = cv2.resize(frame, (0, 0), fx=self.frame_resizing, fy=self.frame_resizing)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        face_names = []
        for encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, encoding)
            name = "UnKnown"
            distances = face_recognition.face_distance(self.known_face_encodings, encoding)
            if len(distances) > 0:
                best_index = np.argmin(distances)
                if matches[best_index]:
                    name = self.known_face_names[best_index]
            face_names.append(name)

        # Scale face locations back to original frame
        # Scale face locations back to original frame size
        face_locations = [(int(top / self.frame_resizing),
                   int(right / self.frame_resizing),
                   int(bottom / self.frame_resizing),
                   int(left / self.frame_resizing))
                  for (top, right, bottom, left) in face_locations]

        return face_locations, face_names
