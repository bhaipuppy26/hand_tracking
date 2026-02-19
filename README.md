# Hand and Finger Tracking Application

A comprehensive Python application that uses computer vision to track hand and finger movements in real-time through a webcam. The system creates a fluid, precise visual representation of hand movements by drawing lines between finger joints and marking key points with small rectangles, making it suitable for gesture recognition, virtual interaction, and motion analysis.

![Hand Tracking Demo](https://via.placeholder.com/800x400?text=Hand+Tracking+Demo)

## Features

### Core Functionality
- Real-time hand and finger tracking using MediaPipe (21 landmarks per hand)
- Multi-hand support for tracking both hands simultaneously
- Precise finger joint detection and visualization
- Customizable visualization with multiple rendering options

### Visualization Options
- Colored joint rectangles with adjustable size
- Skeleton lines connecting joints for clear hand structure
- Color-coding for different fingers for easy identification
- Optional convex hull around the hand
- Motion trails to visualize movement paths

### Performance Features
- Multiple smoothing algorithms for fluid, jitter-free motion:
  - Moving average smoothing for general stability
  - Exponential smoothing for responsive tracking
  - One Euro Filter for adaptive smoothing based on movement speed
  - Kalman filtering for prediction and smoother transitions
- Performance monitoring with FPS display
- Optimized processing pipeline for minimal latency
- Resolution adjustment for different hardware capabilities

## Requirements

- Python 3.6+
- Webcam or video input device
- Required libraries:
  - OpenCV (computer vision)
  - MediaPipe (hand detection)
  - NumPy (numerical operations)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/hand-tracking.git
   cd hand-tracking
   ```

2. Install the required dependencies:
   ```bash
   pip install opencv-python
   pip install mediapipe
   pip install numpy
   ```

## Usage

Run the main application:
```bash
python main.py
```

### Controls

- **q**: Quit the application
- **f**: Toggle FPS display
- **c**: Toggle color coding for fingers
- **r**: Toggle joint rectangles
- **s**: Toggle skeleton display
- **h**: Toggle convex hull
- **t**: Toggle motion trails
- **+/-**: Adjust joint rectangle size
- **1**: Switch to Moving Average smoothing
- **2**: Switch to Exponential smoothing
- **3**: Switch to One Euro Filter smoothing
- **4**: Switch to Kalman Filter smoothing
- **d**: Toggle debug information

## Technical Details

### Hand Detection and Landmark Tracking
MediaPipe's hand solution identifies 21 landmarks on each hand:
- Wrist: 1 point
- Thumb: 4 points (from base to tip)
- Index finger: 4 points
- Middle finger: 4 points
- Ring finger: 4 points
- Pinky finger: 4 points

### Smoothing Algorithms
The application implements multiple smoothing techniques to ensure fluid motion visualization:

1. **Moving Average Filter**:
   - Takes the average of the last N positions for each landmark
   - Provides consistent smoothing but may introduce lag

2. **Exponential Smoothing**:
   - Weighted average of current and previous positions
   - More weight to recent positions for responsive tracking
   - Configurable smoothing factor

3. **One Euro Filter**:
   - Adaptive filter that adjusts smoothing based on movement speed
   - Less smoothing during fast movements, more during slow movements
   - Reduces both jitter and lag

4. **Kalman Filter**:
   - Predictive filtering using a motion model
   - Handles occlusions and tracking uncertainties
   - Estimates both position and velocity

### Performance Optimization
- Skip frames if necessary to maintain responsiveness
- Adjust processing resolution while maintaining display resolution
- Use region of interest (ROI) tracking to minimize processing area
- Efficient data structures for landmark management

## Project Structure

- **main.py**: Application entry point and main loop
- **hand_detector.py**: Hand detection and landmark extraction using MediaPipe
- **visualizer.py**: Visualization components for drawing hand skeleton and joints
- **smoother.py**: Implementation of various smoothing algorithms
- **utils.py**: Utility functions for coordinate conversion, performance monitoring, etc.

## Applications

- Gesture recognition for touchless interfaces
- Sign language translation
- Virtual/augmented reality interaction
- Motion analysis for rehabilitation
- Digital art and creative applications
- Gaming and interactive experiences

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests to improve the application.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## References
- [MediaPipe Hands Documentation](https://google.github.io/mediapipe/solutions/hands.html)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Hand Tracking 21 Landmarks](https://google.github.io/mediapipe/images/mobile/hand_landmarks.png)
