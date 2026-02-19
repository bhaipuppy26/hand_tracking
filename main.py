import cv2
import time
import numpy as np
from hand_detector import HandDetector
from visualizer import HandVisualizer
from smoother import LandmarkSmoother
import utils
import sys

def main():
    """
    Main entry point for the hand tracking application.

    This function initializes all necessary components, sets up the camera,
    and runs the main processing loop that:
    1. Captures frames from the camera
    2. Detects hands and their landmarks
    3. Applies smoothing for fluid motion
    4. Visualizes the hand skeleton and joints
    5. Handles user interaction through keyboard controls

    The application tracks finger movements with high precision and
    provides multiple visualization and smoothing options.
    """
    print("Starting Hand Tracking Application...")
    print("Initializing camera...")

    # Try to access the default camera
    cap = cv2.VideoCapture(0)  # 0 is typically the default camera

    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Failed to open camera. Trying another camera index...")
        # Try a different camera index
        cap = cv2.VideoCapture(1)

        if not cap.isOpened():
            print("Error: Could not access any camera.")
            print("Please check your camera connection and permissions.")
            sys.exit(1)

    print("Camera initialized successfully.")

    # Configure camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Set width to 640px
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # Set height to 480px

    # Verify camera settings took effect
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Camera resolution: {actual_width}x{actual_height}")

    try:
        # Initialize the hand detector with optimized parameters
        print("Initializing MediaPipe Hand Detector...")
        detector = HandDetector(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,  # 70% confidence threshold for detection
            min_tracking_confidence=0.5    # 50% confidence threshold for continued tracking
        )

        # Initialize the hand visualizer for rendering joints and skeleton
        visualizer = HandVisualizer()  # Uses default settings for colors and sizes

        # Initialize the landmark smoother with the One Euro Filter
        # This filter adapts to movement speed - more smoothing during slow movements,
        # less smoothing during fast movements for better responsiveness
        smoother = LandmarkSmoother(smoothing_technique="one_euro", window_size=5)

        # FPS counter for performance monitoring
        fps_counter = utils.FPS()  # Smoothed FPS calculation over multiple frames

        # Default visualization settings - these can be toggled with keyboard controls
        show_fps = True          # Display the frames per second
        color_coded = True       # Use different colors for each finger
        show_rectangles = True   # Show rectangles at joint positions
        show_skeleton = True     # Show lines connecting the joints
        show_convex_hull = False # Don't show the hand outline by default

        # Application instructions
        print("Hand Tracking Application")
        print("-------------------------")
        print("Press 'q' to quit")
        print("Press 'f' to toggle FPS display")
        print("Press 'c' to toggle color coding")
        print("Press 'r' to toggle joint rectangles")
        print("Press 's' to toggle skeleton display")
        print("Press 'h' to toggle convex hull")
        print("Press '+'/'-' to adjust joint size")
        print("Press '1'/'2'/'3' to change smoothing (1=Moving Avg, 2=Exponential, 3=One Euro)")
        print("Application is running. A window should open shortly...")

        # Read a test frame to make sure everything is working
        success, test_frame = cap.read()
        if not success:
            print("Error: Failed to read from camera. Please check your camera connection.")
            cap.release()
            sys.exit(1)

        # Main processing loop
        while cap.isOpened():
            # Read a frame from the camera
            success, image = cap.read()
            if not success:
                print("Failed to capture image from camera")
                break

            # Calculate and update FPS for performance monitoring
            fps = fps_counter.update()

            # Flip the image horizontally for a more intuitive mirror effect
            # This makes the hand movements match what the user expects to see
            image = cv2.flip(image, 1)

            # Detect hands in the image without drawing the default MediaPipe visualization
            # We'll use our custom visualizer instead for more control over the appearance
            image, results = detector.find_hands(image, draw=False)

            # Extract landmark positions from the detection results
            landmarks = detector.find_positions(image, results)

            # Apply smoothing to the landmarks if any were detected
            # The smoothing reduces jitter and makes movements appear more fluid
            if landmarks:
                landmarks = smoother.smooth_landmarks(landmarks, time.time())

            # Apply visualizations if landmarks were detected
            if landmarks:
                # Draw the skeleton (lines between joints) if enabled
                if show_skeleton:
                    image = visualizer.draw_skeleton(image, landmarks, color_coded=color_coded)

                # Draw rectangles at joint positions if enabled
                if show_rectangles:
                    image = visualizer.draw_joints(image, landmarks, color_coded=color_coded)

                # Draw a convex hull around the hand if enabled
                # This creates an outline around the entire hand
                if show_convex_hull:
                    image = visualizer.draw_convex_hull(image, landmarks)

            # Draw FPS counter for performance monitoring if enabled
            if show_fps:
                image = utils.draw_fps(image, fps)

            # Display the processed image in a window
            cv2.imshow("Hand Tracking", image)

            # Process keyboard input for user controls
            # waitKey(1) waits 1ms for a key press and returns the ASCII value
            key = cv2.waitKey(1) & 0xFF

            # Handle various keyboard controls
            if key == ord('q'):  # Quit the application
                break
            elif key == ord('f'):  # Toggle FPS display
                show_fps = not show_fps
            elif key == ord('c'):  # Toggle color coding for fingers
                color_coded = not color_coded
            elif key == ord('r'):  # Toggle joint rectangles
                show_rectangles = not show_rectangles
            elif key == ord('s'):  # Toggle skeleton lines
                show_skeleton = not show_skeleton
            elif key == ord('h'):  # Toggle convex hull
                show_convex_hull = not show_convex_hull
            elif key == ord('+') or key == ord('='):  # Increase joint size
                visualizer.set_joint_size(min(20, visualizer.joint_size + 1))
            elif key == ord('-') or key == ord('_'):  # Decrease joint size
                visualizer.set_joint_size(max(1, visualizer.joint_size - 1))
            elif key == ord('1'):  # Switch to Moving Average smoothing
                smoother.set_smoothing_technique("moving_average")
                print("Switched to Moving Average smoothing")
            elif key == ord('2'):  # Switch to Exponential smoothing
                smoother.set_smoothing_technique("exponential")
                print("Switched to Exponential smoothing")
            elif key == ord('3'):  # Switch to One Euro Filter smoothing
                smoother.set_smoothing_technique("one_euro")
                print("Switched to One Euro Filter smoothing")

    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Release resources when done
        print("Closing application and releasing resources...")
        cap.release()  # Release the camera
        cv2.destroyAllWindows()  # Close all OpenCV windows
        print("Application closed successfully.")

if __name__ == "__main__":
    main()
