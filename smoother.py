import numpy as np
import collections

class LandmarkSmoother:
    """
    LandmarkSmoother class for applying various smoothing algorithms to hand landmarks.

    This class provides multiple smoothing techniques to reduce jitter and create
    more fluid hand tracking visualizations. It includes:

    1. Moving Average smoothing - simple averaging over multiple frames
    2. Exponential smoothing - weighted averaging favoring recent frames
    3. One Euro Filter - adaptive smoothing based on movement speed

    Each technique has different characteristics and trade-offs between
    smoothness and responsiveness. The optimal technique depends on the
    specific application requirements.
    """
    def __init__(self, smoothing_technique="moving_average", window_size=5):
        """
        Initialize the landmark smoother.

        Args:
            smoothing_technique: The type of smoothing to apply:
                               - 'moving_average': Simple averaging over multiple frames
                               - 'exponential': Weighted average favoring recent frames
                               - 'one_euro': Adaptive smoothing based on movement speed
            window_size: Number of frames to consider for moving average smoothing.
                        Larger values create smoother but more delayed tracking.
        """
        # The currently active smoothing technique
        self.smoothing_technique = smoothing_technique
        self.window_size = window_size

        # For moving average smoothing
        # A deque (double-ended queue) with a fixed maximum size
        # When new items are added and the deque is full, old items are removed
        self.landmark_history = collections.deque(maxlen=window_size)

        # For exponential smoothing
        # Stores the previously smoothed landmarks for the next calculation
        self.smoothed_landmarks = None
        # Alpha controls the balance between current and previous values
        # Higher alpha means less smoothing (more weight to current frame)
        self.alpha = 0.5  # Smoothing factor (0-1)

        # For one-euro filter (adaptive smoothing)
        self.prev_landmarks = None  # Previous frame landmarks
        self.prev_timestamp = None  # Previous frame timestamp
        self.min_cutoff = 1.0       # Minimum cutoff frequency
        self.beta = 0.007           # Speed coefficient (higher = more smoothing at higher speeds)
        self.d_cutoff = 1.0         # Derivative cutoff frequency

    def set_smoothing_technique(self, technique):
        """
        Change the active smoothing technique.

        Args:
            technique: The smoothing technique to use ('moving_average', 'exponential', or 'one_euro').
        """
        self.smoothing_technique = technique

    def set_window_size(self, size):
        """
        Change the window size for moving average smoothing.

        A larger window size means more frames are averaged together,
        creating smoother but potentially more delayed tracking.

        Args:
            size: The number of frames to include in the moving average.
        """
        self.window_size = size
        # Create a new deque with the updated maximum size
        self.landmark_history = collections.deque(maxlen=size)

    def set_alpha(self, alpha):
        """
        Set the alpha parameter for exponential smoothing.

        Alpha controls the balance between current and previous values:
        - alpha=1.0: No smoothing (only current frame)
        - alpha=0.0: Infinite smoothing (only first frame)
        - Typical values: 0.1-0.3 for strong smoothing, 0.4-0.6 for moderate

        Args:
            alpha: Smoothing factor between 0 and 1.
        """
        # Ensure alpha is between 0 and 1
        self.alpha = max(0.0, min(1.0, alpha))  # Clamp between 0 and 1

    def smooth_landmarks(self, landmarks, timestamp=None):
        """
        Apply smoothing to landmarks based on the selected technique.

        This is the main method to call when smoothing landmarks. It automatically
        applies the currently selected smoothing algorithm to the input landmarks.

        Args:
            landmarks: List of landmark positions [id, x, y].
            timestamp: Current timestamp for techniques that need time information
                      (required for one-euro filter).

        Returns:
            smoothed_landmarks: Smoothed list of landmark positions.
        """
        # Return original landmarks if none were detected
        if not landmarks:
            return landmarks

        # Apply the selected smoothing technique
        if self.smoothing_technique == "moving_average":
            return self._apply_moving_average(landmarks)
        elif self.smoothing_technique == "exponential":
            return self._apply_exponential_smoothing(landmarks)
        elif self.smoothing_technique == "one_euro":
            return self._apply_one_euro_filter(landmarks, timestamp)
        else:
            # If technique not recognized, return the original landmarks
            return landmarks

    def _apply_moving_average(self, landmarks):
        """
        Apply moving average smoothing to landmarks.

        Moving average smoothing works by averaging each landmark position
        over multiple frames. This creates very smooth motion but may
        introduce lag, especially with larger window sizes.

        Args:
            landmarks: Current frame landmarks.

        Returns:
            smoothed_landmarks: Landmarks smoothed by averaging over recent frames.
        """
        # Add current landmarks to history
        self.landmark_history.append(landmarks)

        # If we don't have enough history yet, just return the current landmarks
        # We need at least 2 frames for meaningful averaging
        if len(self.landmark_history) < 2:
            return landmarks

        # Initialize array for smoothed landmarks
        smoothed_landmarks = []

        # Process each landmark individually
        for i in range(len(landmarks)):
            # Get the ID of the current landmark
            landmark_id = landmarks[i][0]

            # Extract x, y coordinates for this landmark across all frames in history
            x_values = []
            y_values = []

            # Loop through all frames in our history
            for frame in self.landmark_history:
                # Find landmarks with matching ID in this frame
                matching_landmarks = [lm for lm in frame if lm[0] == landmark_id]
                if matching_landmarks:
                    # If found, add the coordinates to our lists
                    x_values.append(matching_landmarks[0][1])
                    y_values.append(matching_landmarks[0][2])

            # Calculate average position if we have any values
            if x_values and y_values:
                # Simple average of all values
                avg_x = int(sum(x_values) / len(x_values))
                avg_y = int(sum(y_values) / len(y_values))

                # Add smoothed landmark to result
                smoothed_landmarks.append([landmark_id, avg_x, avg_y])
            else:
                # If we couldn't find this landmark in history, use the current value
                smoothed_landmarks.append(landmarks[i])

        return smoothed_landmarks

    def _apply_exponential_smoothing(self, landmarks):
        """
        Apply exponential smoothing to landmarks.

        Exponential smoothing applies a weighted average between the current
        frame and the previously smoothed frame. This creates smoother motion
        while being more responsive than a simple moving average.

        Formula: y_t = α*x_t + (1-α)*y_{t-1}
        Where:
        - y_t is the smoothed value
        - x_t is the current value
        - y_{t-1} is the previous smoothed value
        - α is the smoothing factor (higher = less smoothing)

        Args:
            landmarks: Current frame landmarks.

        Returns:
            smoothed_landmarks: Exponentially smoothed landmarks.
        """
        # If this is the first frame, just store and return the landmarks
        if self.smoothed_landmarks is None:
            self.smoothed_landmarks = landmarks.copy()
            return landmarks

        # If the current and previous frames have different landmark counts,
        # reset the smoothing and use the current frame
        if len(self.smoothed_landmarks) != len(landmarks):
            self.smoothed_landmarks = landmarks.copy()
            return landmarks

        # Apply exponential smoothing formula: y_t = α*x_t + (1-α)*y_{t-1}
        for i in range(len(landmarks)):
            # Make sure we're comparing the same landmark ID
            current_id = landmarks[i][0]
            # Find the matching landmark in our smoothed set
            prev_landmark = next((lm for lm in self.smoothed_landmarks if lm[0] == current_id), None)

            if prev_landmark:
                # Apply the exponential smoothing formula to both x and y coordinates
                smoothed_x = int(self.alpha * landmarks[i][1] + (1 - self.alpha) * prev_landmark[1])
                smoothed_y = int(self.alpha * landmarks[i][2] + (1 - self.alpha) * prev_landmark[2])

                # Update the smoothed landmarks with the new values
                prev_landmark[1] = smoothed_x
                prev_landmark[2] = smoothed_y

        return self.smoothed_landmarks

    def _apply_one_euro_filter(self, landmarks, timestamp):
        """
        Apply One Euro Filter for smoother but responsive tracking.

        The One Euro Filter is an adaptive filter that adjusts smoothing
        based on the speed of movement. It applies:
        - More smoothing during slow movements for reduced jitter
        - Less smoothing during fast movements for better responsiveness

        This creates a more natural feel with both stability and responsiveness.

        Args:
            landmarks: Current landmarks.
            timestamp: Current time in seconds (required for velocity calculation).

        Returns:
            filtered_landmarks: Landmarks smoothed with the one-euro filter.
        """
        # Initialize with current values if this is the first call or missing data
        if self.prev_landmarks is None or timestamp is None or self.prev_timestamp is None:
            self.prev_landmarks = landmarks.copy()
            self.prev_timestamp = timestamp if timestamp is not None else 0
            return landmarks

        # Calculate time difference between frames
        dt = timestamp - self.prev_timestamp

        # If dt is too small or negative, just use the previous landmarks
        # This prevents division by zero and handles timestamp issues
        if dt <= 0:
            return self.prev_landmarks

        # Initialize result array
        filtered_landmarks = []

        # Process each landmark individually
        for i, landmark in enumerate(landmarks):
            landmark_id = landmark[0]

            # Find the corresponding landmark from the previous frame
            prev_landmark = next((lm for lm in self.prev_landmarks if lm[0] == landmark_id), None)

            if prev_landmark:
                # Calculate velocity (pixels per second)
                dx = (landmark[1] - prev_landmark[1]) / dt  # x velocity
                dy = (landmark[2] - prev_landmark[2]) / dt  # y velocity

                # Apply adaptive filtering based on velocity
                # Higher velocity = less smoothing, lower velocity = more smoothing
                cutoff = self.min_cutoff + self.beta * np.sqrt(dx*dx + dy*dy)

                # Calculate alpha based on cutoff frequency and time delta
                # This is a simplified version of the one-euro filter formula
                alpha = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * cutoff * dt)))

                # Apply filter using calculated alpha
                filtered_x = int(alpha * landmark[1] + (1 - alpha) * prev_landmark[1])
                filtered_y = int(alpha * landmark[2] + (1 - alpha) * prev_landmark[2])

                filtered_landmarks.append([landmark_id, filtered_x, filtered_y])
            else:
                # If no previous landmark, use the current one unfiltered
                filtered_landmarks.append(landmark)

        # Update state for next frame
        self.prev_landmarks = filtered_landmarks
        self.prev_timestamp = timestamp

        return filtered_landmarks
