import cv2
import numpy as np

class VehicleDetector:
    def __init__(self, video_path, min_contour_width=25, min_contour_height=25, offset=10, line_height=550):
        self.cap = cv2.VideoCapture(video_path)
        self.cap.set(3, 1920)  # Set width
        self.cap.set(4, 1080)  # Set height
        self.min_contour_width = min_contour_width
        self.min_contour_height = min_contour_height
        self.offset = offset
        self.line_height = line_height
        self.matches = []
        self.vehicles = 0
        self.ret, self.frame1 = self.cap.read()
        self.ret, self.frame2 = self.cap.read()

    def get_centroid(self, x, y, w, h):
        return int(x + w / 2), int(y + h / 2)

    def process_frame(self):
        diff = cv2.absdiff(self.frame1, self.frame2)
        grey = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(grey, (5, 5), 0)
        _, thresholded = cv2.threshold(blurred, 20, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresholded, np.ones((3, 3)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    def update_vehicle_count(self, contours):
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= self.min_contour_width and h >= self.min_contour_height:
                cv2.rectangle(self.frame1, (x-10, y-10), (x+w+10, y+h+10), (255, 0, 0), 2)
                cv2.line(self.frame1, (0, self.line_height), (1200, self.line_height), (0, 255, 0), 2)
                centroid = self.get_centroid(x, y, w, h)
                self.matches.append(centroid)
                cv2.circle(self.frame1, centroid, 5, (0, 255, 0), -1)

                for (cx, cy) in self.matches:
                    if self.line_height - self.offset < cy < self.line_height + self.offset:
                        self.vehicles += 1
                        self.matches.remove((cx, cy))

    def display_vehicle_count(self):
        cv2.putText(self.frame1, f"Total Vehicles Detected: {self.vehicles}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 170, 0), 2)

    def run(self):
        while self.ret:
            contours = self.process_frame()
            self.update_vehicle_count(contours)
            self.display_vehicle_count()

            cv2.imshow("Vehicle Detection", self.frame1)
            if cv2.waitKey(1) == 27:  # Exit on 'ESC' key
                break

            self.frame1 = self.frame2
            self.ret, self.frame2 = self.cap.read()

        self.cleanup()

    def cleanup(self):
        cv2.destroyAllWindows()
        self.cap.release()

# Running the detection
video_path = r"C:\Users\aranh\Desktop\video1.mp4"
vehicle_detector = VehicleDetector(video_path)
vehicle_detector.run()
