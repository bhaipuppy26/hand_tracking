import cv2
import time
import numpy as np

class FPS:
    """
    Class to calculate and display frames per second (FPS).

    This class provides a smoothed FPS calculation over multiple frames
    to provide a more stable display. It helps monitor the performance
    of the application in real-time.
    """
    def __init__(self):
        """
        Initialize the FPS calculator with default values.

        Sets up the time tracking and frame history for calculating
        a smoothed FPS value.
        """
        self.prev_time = 0  # Previous frame timestamp
        self.fps_list = []  # List to store recent FPS values for averaging
        self.avg_frames = 10  # Number of frames to average for smoothing

    def update(self):
        """
        Update FPS calculation with the current frame.

        This method should be called once per frame to update the FPS calculation.
        It calculates the current FPS based on the time difference from the previous
        frame, then adds it to the history for smoothing.

        Returns:
            float: The current smoothed FPS value.
        """
        # Get current time for this frame
        current_time = time.time()

        # Calculate FPS: 1 / time_difference
        # If time difference is too small, default to 60 FPS to avoid division by zero
        fps = 1 / (current_time - self.prev_time) if (current_time - self.prev_time) > 0 else 0

        # Store current time for next frame's calculation
        self.prev_time = current_time

        # Keep a running list of recent FPS values for smoothing
        self.fps_list.append(fps)

        # Maintain the list at the specified length by removing oldest values
        if len(self.fps_list) > self.avg_frames:
            self.fps_list.pop(0)

        # Return the current smoothed FPS
        return self.get()

    def get(self):
        """
        Get the current smoothed FPS value.

        Returns the average FPS over the recent frames to provide
        a more stable display value.

        Returns:
            float: The averaged FPS value, or 0 if no frames have been processed.
        """
        # Calculate average FPS from the history list
        # If list is empty, return 0 to avoid division by zero
        return sum(self.fps_list) / len(self.fps_list) if self.fps_list else 0

def draw_fps(image, fps):
    """
    Draw FPS counter on the image for performance monitoring.

    This function adds a text overlay showing the current FPS (frames per second)
    to help monitor application performance.

    Args:
        image: The input image to draw on (numpy array).
        fps: The FPS value to display.

    Returns:
        image: The image with FPS text overlay.
    """
    # Add text to the top-left corner of the image
    # Parameters: image, text, position, font, scale, color, thickness
    cv2.putText(image, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return image

def resize_image(image, width=None, height=None, interpolation=cv2.INTER_AREA):
    """
    Resize image while maintaining aspect ratio.

    This function resizes an image to a specified width or height
    while preserving the original aspect ratio. This is useful for
    scaling images for display or processing.

    Args:
        image: The input image to resize (numpy array).
        width: Target width in pixels (optional).
        height: Target height in pixels (optional).
        interpolation: The interpolation method to use (default: cv2.INTER_AREA,
                      which is good for downsampling).

    Returns:
        resized: The resized image.

    Note:
        - If both width and height are specified, the image will be resized to
          fit within those dimensions while maintaining aspect ratio.
        - If neither width nor height is specified, the original image is returned.
        - If only one dimension is specified, the other is calculated to maintain
          the original aspect ratio.
    """
    # Initialize dimensions
    dim = None
    (h, w) = image.shape[:2]  # Extract current height and width

    # If both width and height are None, return original image
    if width is None and height is None:
        return image

    # Calculate new dimensions based on the provided parameters
    if width is None:
        # Calculate width based on height while preserving aspect ratio
        r = height / float(h)  # height ratio
        dim = (int(w * r), height)
    else:
        # Calculate height based on width while preserving aspect ratio
        r = width / float(w)  # width ratio
        dim = (width, int(h * r))

    # Resize and return the image using the specified interpolation method
    # Common interpolation methods:
    # - INTER_NEAREST: Fastest but lowest quality
    # - INTER_LINEAR: Good balance of speed and quality
    # - INTER_AREA: Best for downsampling (reducing size)
    # - INTER_CUBIC: Better quality but slower
    # - INTER_LANCZOS4: Highest quality but slowest
    resized = cv2.resize(image, dim, interpolation=interpolation)
    return resized

def calculate_distance(point1, point2):
    """
    Calculate Euclidean distance between two points.

    This function computes the straight-line distance between two 2D points
    using the Euclidean distance formula: sqrt((x2-x1)² + (y2-y1)²).

    Args:
        point1: First point as (x, y) tuple or list.
        point2: Second point as (x, y) tuple or list.

    Returns:
        float: The Euclidean distance between the points.

    This is useful for measuring distances between landmarks, such as
    checking finger spread or hand size.
    """
    # Implementation of Euclidean distance formula
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def calculate_angle(point1, point2, point3):
    """
    Calculate the angle between three points.

    This function calculates the angle formed at point2, between the lines
    point1-point2 and point2-point3. This can be used to measure joint angles
    like finger bending.

    Args:
        point1: First point as (x, y) tuple or list.
        point2: Middle point (vertex) as (x, y) tuple or list.
        point3: Third point as (x, y) tuple or list.

    Returns:
        float: The angle in degrees (0-180).

    This is useful for gesture recognition, such as determining if
    a finger is bent or straight.
    """
    # Create vectors from the points
    # Vector from point2 to point1
    a = np.array([point1[0] - point2[0], point1[1] - point2[1]])
    # Vector from point2 to point3
    b = np.array([point3[0] - point2[0], point3[1] - point2[1]])

    # Calculate dot product of the vectors
    dot_product = np.dot(a, b)

    # Calculate magnitudes (lengths) of the vectors
    mag_a = np.linalg.norm(a)  # sqrt(a_x² + a_y²)
    mag_b = np.linalg.norm(b)  # sqrt(b_x² + b_y²)

    # Calculate the angle using the dot product formula: cos(θ) = (a·b)/(|a|·|b|)
    cos_angle = dot_product / (mag_a * mag_b)

    # Handle potential numerical issues by clamping to valid cosine range [-1, 1]
    cos_angle = min(1.0, max(-1.0, cos_angle))

    # Convert from radians to degrees (0-180 range)
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)

    return angle_deg

def apply_brightness_contrast(image, brightness=0, contrast=0):
    """
    Apply brightness and contrast adjustments to an image.

    This function modifies the brightness and contrast of an input image,
    which can be useful for preprocessing before hand detection or for
    enhancing visualization.

    Args:
        image: Input image (numpy array).
        brightness: Brightness adjustment (-255 to 255):
                   - Positive values increase brightness
                   - Negative values decrease brightness
                   - 0 means no change
        contrast: Contrast adjustment (-255 to 255):
                 - Positive values increase contrast
                 - Negative values decrease contrast
                 - 0 means no change

    Returns:
        image: The adjusted image.

    This function can help improve hand detection in different lighting conditions.
    """
    # Apply brightness adjustment if requested
    if brightness != 0:
        # Calculate parameters based on brightness direction
        if brightness > 0:
            # For increased brightness
            shadow = brightness
            highlight = 255
        else:
            # For decreased brightness
            shadow = 0
            highlight = 255 + brightness

        # Calculate alpha and gamma for the brightness transformation
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow

        # Apply brightness adjustment using the formula: img * alpha + gamma
        image = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)

    # Apply contrast adjustment if requested
    if contrast != 0:
        # Calculate alpha and gamma for the contrast transformation
        # This formula maps the contrast range (-255 to 255) to appropriate alpha values
        alpha_c = 131 * (contrast + 127) / (127 * (131 - contrast))
        gamma_c = 127 * (1 - alpha_c)

        # Apply contrast adjustment using the formula: img * alpha + gamma
        image = cv2.addWeighted(image, alpha_c, image, 0, gamma_c)

    return image
