import cv2
import mediapipe as mp
import numpy as np
import time
import math


class FingerTracker:
    """
    A class for tracking the pointer finger using computer vision.
    
    This class uses MediaPipe to detect hand landmarks and track the pointer finger.
    """
    
    def __init__(self, camera_id=0):
        """
        Initialize the FingerTracker.
        
        Args:
            camera_id (int): The camera device ID to use (default: 0 for webcam)
        """
        self.cap = None
        self.camera_id = camera_id
        self.fps_start_time = 0
        self.fps = 0
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False,
                                        max_num_hands=1,
                                        min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Store previous positions for drawing trail
        self.prev_positions = []
        
    def start_camera(self):
        """
        Start the camera capture.
        
        Returns:
            bool: True if camera started successfully, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                print("Error: Could not open camera.")
                return False
            return True
        except Exception as e:
            print(f"Error starting camera: {e}")
            return False
    
    def stop_camera(self):
        """
        Release the camera and close all windows.
        """
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
    
    def calculate_fps(self):
        """
        Calculate the frames per second.
        
        Returns:
            float: Current FPS
        """
        current_time = time.time()
        fps = 1 / (current_time - self.fps_start_time)
        self.fps_start_time = current_time
        return fps
    
    def draw_trail(self, img, position, max_length=20):
        """
        Draw a trail behind the tracked object.
        
        Args:
            img: The image to draw on
            position: The current position (x, y)
            max_length: Maximum length of the trail
        """
        # Add current position to the list
        self.prev_positions.append(position)
        
        # Keep only the last max_length positions
        if len(self.prev_positions) > max_length:
            self.prev_positions.pop(0)
        
        # Draw lines connecting previous positions
        for i in range(1, len(self.prev_positions)):
            if self.prev_positions[i-1] is not None and self.prev_positions[i] is not None:
                cv2.line(img, self.prev_positions[i-1], self.prev_positions[i], 
                         (0, 0, 255), 2)
    
    def run(self):
        """
        Main method to run the finger tracking application.
        """
        if not self.start_camera():
            return
        
        self.fps_start_time = time.time()
        
        while True:
            # Read frame from camera
            success, img = self.cap.read()
            if not success:
                print("Error: Failed to capture image from camera.")
                break
            
            # Flip the image horizontally for a more intuitive mirror view
            img = cv2.flip(img, 1)
            
            # Convert the BGR image to RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process the image with MediaPipe Hands
            results = self.hands.process(rgb_img)
            
            # Draw hand landmarks on the image
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw all hand landmarks and connections
                    self.mp_drawing.draw_landmarks(
                        img,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style())
                    
                    # Get pointer finger tip coordinates (index 8 is the pointer finger tip)
                    pointer_finger_tip = hand_landmarks.landmark[8]
                    h, w, c = img.shape
                    cx, cy = int(pointer_finger_tip.x * w), int(pointer_finger_tip.y * h)
                    pointer_finger = (cx, cy)
                    
                    # Draw a circle at the pointer finger position
                    cv2.circle(img, pointer_finger, 15, (0, 255, 0), cv2.FILLED)
                    
                    # Draw a trail for the pointer finger
                    self.draw_trail(img, pointer_finger)
                    
                    # Display coordinates
                    cv2.putText(img, f"X: {pointer_finger[0]}, Y: {pointer_finger[1]}", 
                                (20, 50), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)
            
            # Calculate and display FPS
            self.fps = self.calculate_fps()
            cv2.putText(img, f"FPS: {int(self.fps)}", 
                        (20, 80), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)
            
            # Display the image
            cv2.imshow("Pointer Finger Tracker", img)
            
            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.stop_camera()


def main():
    """
    Main function to run the finger tracking application.
    """
    try:
        tracker = FingerTracker(camera_id=0)
        tracker.run()
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        # Ensure camera is released and windows are closed
        if 'tracker' in locals() and hasattr(tracker, 'stop_camera'):
            tracker.stop_camera()


if __name__ == "__main__":
    main()