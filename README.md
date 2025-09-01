# Pointer Finger Tracking Application

This application uses computer vision with MediaPipe to track the pointer finger in real-time using the system's front camera. It provides visual feedback by highlighting the tracked position and displaying its coordinates.

## Features

- Real-time hand and finger tracking using MediaPipe
- Specific pointer finger tip detection and tracking
- Visual trail showing the movement path
- Live video feed with hand landmarks visualization
- FPS (Frames Per Second) counter
- Error handling for camera access and tracking failures

## Requirements

- Python 3.11 (MediaPipe is not compatible with Python 3.13)
- OpenCV
- MediaPipe
- NumPy

## Installation

1. Create a virtual environment:
   ```
   python -m venv venv
   ```

2. Activate the virtual environment:
   - Windows:
     ```
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```
     source venv/bin/activate
     ```

3. Install the required packages:
   ```
   pip install opencv-python mediapipe numpy
   ```

## Usage

Run the application using:

```
python finger_tracker.py
```

- Press 'q' to quit the application

## How It Works

The application uses MediaPipe's hand tracking capabilities to detect hand landmarks in real-time. It specifically tracks the pointer finger tip (index finger tip, which is landmark index 8 in MediaPipe's hand model). The position is visualized with a green circle and a red trail showing the movement path, and the coordinates are displayed on the screen.

The application also draws all hand landmarks and connections for better visualization of the entire hand.

## Code Structure

- `FingerTracker` class: Handles the camera operations, MediaPipe hand detection, pointer finger tracking, and visualization
- Error handling for camera access and tracking failures
- FPS calculation for performance monitoring

## License

This project is open-source and available under the MIT License.