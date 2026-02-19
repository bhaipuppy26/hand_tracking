import cv2
import mediapipe as mp
import numpy as np

class HandDetector:
    """
    HandDetector class for detecting and tracking hands using MediaPipe.

    This class provides a high-level interface to MediaPipe's hand tracking
    solution, offering methods to:
    1. Detect hands in images
    2. Extract landmark positions
    3. Determine finger positions (up/down)
    4. Apply basic smoothing

    MediaPipe's hand tracking identifies 21 landmarks per hand:
    - Landmark 0: Wrist
    - Landmarks 1-4: Thumb (from base to tip)
    - Landmarks 5-8: Index finger (from base to tip)
    - Landmarks 9-12: Middle finger (from base to tip)
    - Landmarks 13-16: Ring finger (from base to tip)
    - Landmarks 17-20: Pinky finger (from base to tip)
    """
    def __init__(self, static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        """
        Initialize the hand detector with MediaPipe Hands.

        Args:
            static_image_mode: Whether to treat the input images as a batch of static images (True)
                               or as a video stream (False). Static mode is more accurate but slower.
            max_num_hands: Maximum number of hands to detect. More hands require more processing power.
            min_detection_confidence: Minimum confidence value (0-1) for hand detection to be considered
                                    successful. Higher values reduce false positives.
            min_tracking_confidence: Minimum confidence value (0-1) for the hand landmarks to be considered
                                   tracked successfully. Higher values create more stable tracking.
        """
        # Initialize MediaPipe Hands components
        self.mp_hands = mp.solutions.hands  # Access to the hands module
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        # Access to MediaPipe's drawing utilities for visualization
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Store previous landmarks for smoothing across frames
        self.prev_landmarks = []

    def find_hands(self, image, draw=True):
        """
        Find hands in the image and optionally draw landmarks using MediaPipe's built-in visualization.

        This is the primary detection function that processes the input image
        and returns the detection results.

        Args:
            image: The input image (BGR format from OpenCV).
            draw: Whether to draw the default MediaPipe hand landmarks on the image.

        Returns:
            image: The image with or without MediaPipe's drawings.
            results: The hand detection results from MediaPipe, containing:
                    - multi_hand_landmarks: List of detected hand landmarks
                    - multi_handedness: List of detected hand types (left or right)
        """
        # Convert the image from BGR (OpenCV format) to RGB (MediaPipe format)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Set image as not writeable to improve performance
        # This prevents unnecessary copies of the data
        image_rgb.flags.writeable = False

        # Process the image using MediaPipe Hands
        # This is the main hand detection step
        results = self.hands.process(image_rgb)

        # Make the image writeable again for drawing
        image_rgb.flags.writeable = True

        # Convert the image back to BGR for OpenCV
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # Draw the hand landmarks if any were detected and drawing is enabled
        # This uses MediaPipe's built-in visualization
        if results.multi_hand_landmarks and draw:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,  # Default hand connections (skeleton)
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),  # Default landmark style
                    self.mp_drawing_styles.get_default_hand_connections_style()  # Default connection style
                )

        return image, results

    def find_positions(self, image, results, hand_no=0, smooth=True, smoothing_factor=0.5):
        """
        Find the positions of hand landmarks and convert them to pixel coordinates.

        This function extracts the landmark positions from the detection results
        and converts them from normalized coordinates (0-1) to pixel coordinates.
        It can also apply basic smoothing to reduce jitter.

        Args:
            image: The input image (used for dimensions).
            results: The hand detection results from MediaPipe.
            hand_no: Which hand to use if multiple hands are detected (0-based index).
            smooth: Whether to apply smoothing to landmark positions.
            smoothing_factor: How much smoothing to apply (0-1), higher means more smoothing.

        Returns:
            landmark_list: List of landmark positions [id, x, y], where:
                          - id: The landmark ID (0-20)
                          - x: The x-coordinate in pixels
                          - y: The y-coordinate in pixels
        """
        # Get image dimensions for coordinate conversion
        h, w, c = image.shape
        landmark_list = []

        # Check if any hands are detected
        if results.multi_hand_landmarks:
            # Check if the requested hand index exists
            if hand_no < len(results.multi_hand_landmarks):
                # Get the landmarks for the specified hand
                hand = results.multi_hand_landmarks[hand_no]

                # Extract landmarks and convert to pixel coordinates
                for id, lm in enumerate(hand.landmark):
                    # Convert normalized coordinates (0-1) to pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmark_list.append([id, cx, cy])

                # Apply smoothing if enabled and we have previous landmarks to blend with
                if smooth and self.prev_landmarks and len(self.prev_landmarks) == len(landmark_list):
                    for i in range(len(landmark_list)):
                        # Weighted average between current and previous positions
                        # This creates a smoother transition between frames
                        landmark_list[i][1] = int(landmark_list[i][1] * (1 - smoothing_factor) +
                                                self.prev_landmarks[i][1] * smoothing_factor)
                        landmark_list[i][2] = int(landmark_list[i][2] * (1 - smoothing_factor) +
                                                self.prev_landmarks[i][2] * smoothing_factor)

                # Store current landmarks for smoothing in the next frame
                self.prev_landmarks = landmark_list.copy()

        return landmark_list

    def get_finger_up_status(self, landmark_list):
        """
        Determine which fingers are up (extended) or down (folded).

        This function analyzes the finger landmarks to determine if each finger
        is in an extended (up) or folded (down) position. The analysis is based
        on the relative positions of the fingertips to their corresponding knuckles.

        Args:
            landmark_list: List of landmark positions [id, x, y].

        Returns:
            fingers: List indicating which fingers are up [thumb, index, middle, ring, pinky],
                    where 1 means the finger is up and 0 means it's down.
        """
        # Check if we have a valid set of landmarks
        if not landmark_list or len(landmark_list) < 21:
            return [0, 0, 0, 0, 0]

        fingers = []

        # Thumb: special case because it moves horizontally rather than vertically
        # Check if thumb tip (landmark 4) is to the right of thumb MCP joint (landmark 3)
        # This is a simplified approach that works best for right hands in a mirrored view
        if landmark_list[4][1] > landmark_list[3][1]:
            fingers.append(1)  # Thumb is extended
        else:
            fingers.append(0)  # Thumb is folded

        # For remaining fingers: check if fingertip is above finger MCP joint (knuckle)
        # If the y-coordinate of the tip is smaller (higher on screen) than the MCP,
        # then the finger is considered extended
        for finger_id in range(1, 5):  # Index (1), middle (2), ring (3), pinky (4)
            # Compare fingertip (landmark finger_id*4+4) with MCP joint (landmark finger_id*4)
            # Lower y value means higher position on screen
            if landmark_list[finger_id * 4 + 4][2] < landmark_list[finger_id * 4][2]:
                fingers.append(1)  # Finger is up
            else:
                fingers.append(0)  # Finger is down

        return fingers
