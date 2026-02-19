import cv2
import numpy as np

class HandVisualizer:
    """
    HandVisualizer class for rendering hand skeletons, joints, and other visual elements.

    This class provides various visualization methods to create a visual representation
    of hand tracking results. It offers:

    1. Joint visualization with customizable rectangles
    2. Skeleton visualization with lines between joints
    3. Convex hull drawing around the hand
    4. Color coding options for different fingers
    5. Customizable appearance (colors, sizes, thicknesses)

    The visualizer works with landmark data obtained from the HandDetector class.
    """
    def __init__(self):
        """
        Initialize the hand visualizer with default settings.

        Sets up default colors, sizes, and appearance parameters that can be
        customized later through the provided methods.
        """
        # Default colors for visualization elements
        self.joint_color = (0, 255, 0)  # Green for joint rectangles (BGR format)
        self.line_color = (255, 0, 255)  # Magenta for skeleton lines (BGR format)

        # Specific colors for each finger when using color-coding
        # These colors are in BGR format (Blue, Green, Red)
        self.finger_colors = [
            (255, 0, 0),    # Blue - Thumb
            (0, 255, 0),    # Green - Index finger
            (0, 255, 255),  # Yellow - Middle finger
            (0, 128, 255),  # Orange - Ring finger
            (0, 0, 255)     # Red - Pinky finger
        ]

        # Default dimensions for visual elements
        self.joint_size = 8       # Size of rectangle drawn at joint positions (pixels)
        self.line_thickness = 2   # Thickness of lines connecting joints (pixels)

    def set_joint_color(self, color):
        """
        Set the color for joint rectangles.

        Args:
            color: Tuple of (B, G, R) values (0-255) for the joint color.
        """
        self.joint_color = color

    def set_line_color(self, color):
        """
        Set the color for skeleton lines.

        Args:
            color: Tuple of (B, G, R) values (0-255) for the line color.
        """
        self.line_color = color

    def set_joint_size(self, size):
        """
        Set the size for joint rectangles.

        Args:
            size: Integer size in pixels for the joint rectangles.
        """
        self.joint_size = size

    def set_line_thickness(self, thickness):
        """
        Set the thickness for skeleton lines.

        Args:
            thickness: Integer thickness in pixels for the skeleton lines.
        """
        self.line_thickness = thickness

    def draw_joints(self, image, landmark_list, color_coded=False):
        """
        Draw rectangles at joint positions to highlight hand landmarks.

        This function renders a small filled rectangle at each joint position,
        making it easy to visualize the key points of the hand. The rectangles
        can be color-coded by finger for better visualization.

        Args:
            image: The input image to draw on (numpy array).
            landmark_list: List of landmark positions [id, x, y].
            color_coded: Whether to color-code fingers differently (True) or
                        use a single color for all joints (False).

        Returns:
            image: The image with joint rectangles drawn.
        """
        # Return original image if no landmarks are detected
        if not landmark_list:
            return image

        # Process each landmark in the landmark list
        for lm in landmark_list:
            id, x, y = lm  # Extract landmark ID and coordinates

            # Determine the appropriate color for this landmark
            if color_coded:
                # Assign different colors based on which finger the landmark belongs to
                if id == 0:  # Wrist
                    color = (255, 255, 255)  # White for wrist
                elif 1 <= id <= 4:  # Thumb landmarks
                    color = self.finger_colors[0]
                elif 5 <= id <= 8:  # Index finger landmarks
                    color = self.finger_colors[1]
                elif 9 <= id <= 12:  # Middle finger landmarks
                    color = self.finger_colors[2]
                elif 13 <= id <= 16:  # Ring finger landmarks
                    color = self.finger_colors[3]
                elif 17 <= id <= 20:  # Pinky finger landmarks
                    color = self.finger_colors[4]
                else:
                    color = self.joint_color  # Default color for unexpected IDs
            else:
                # Use the same color for all joints
                color = self.joint_color

            # Calculate rectangle bounds centered at the joint position
            half_size = self.joint_size // 2

            # Draw a filled rectangle at the joint position
            # The rectangle is centered on the joint coordinates (x, y)
            cv2.rectangle(image,
                         (x - half_size, y - half_size),  # Top-left corner
                         (x + half_size, y + half_size),  # Bottom-right corner
                         color,  # Color (BGR)
                         cv2.FILLED)  # Fill the rectangle

        return image

    def draw_skeleton(self, image, landmark_list, color_coded=False):
        """
        Draw lines connecting joints to form a hand skeleton.

        This function draws lines between the detected landmarks to create
        a skeleton-like visualization of the hand. The lines can be color-coded
        by finger for better differentiation.

        Args:
            image: The input image to draw on (numpy array).
            landmark_list: List of landmark positions [id, x, y].
            color_coded: Whether to color-code fingers differently (True) or
                        use a single color for all connections (False).

        Returns:
            image: The image with skeleton lines drawn.
        """
        # Return original image if insufficient landmarks are detected
        if not landmark_list or len(landmark_list) < 21:
            return image

        # Sort landmarks by ID to ensure they're in the correct order
        # This is important because the connections rely on specific landmark IDs
        landmark_list.sort(key=lambda x: x[0])

        # Define the connections between landmarks to form lines
        # Each tuple represents (start_point_id, end_point_id)
        # These connections create the hand skeleton structure
        connections = [
            # Thumb connections (landmarks 0-4)
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index finger connections (landmarks 0,5-8)
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle finger connections (landmarks 0,9-12)
            (0, 9), (9, 10), (10, 11), (11, 12),
            # Ring finger connections (landmarks 0,13-16)
            (0, 13), (13, 14), (14, 15), (15, 16),
            # Pinky finger connections (landmarks 0,17-20)
            (0, 17), (17, 18), (18, 19), (19, 20),
            # Palm connections (connect knuckles)
            (5, 9), (9, 13), (13, 17)
        ]

        # Draw lines for each defined connection
        for connection in connections:
            start_id, end_id = connection

            # Get coordinates for the start and end points of the line
            start_point = (landmark_list[start_id][1], landmark_list[start_id][2])
            end_point = (landmark_list[end_id][1], landmark_list[end_id][2])

            # Determine the color for this connection
            if color_coded:
                # Assign colors based on which finger the connection belongs to
                # We use the end point's ID to determine the finger
                if 1 <= end_id <= 4:  # Thumb connections
                    color = self.finger_colors[0]
                elif 5 <= end_id <= 8:  # Index finger connections
                    color = self.finger_colors[1]
                elif 9 <= end_id <= 12:  # Middle finger connections
                    color = self.finger_colors[2]
                elif 13 <= end_id <= 16:  # Ring finger connections
                    color = self.finger_colors[3]
                elif 17 <= end_id <= 20:  # Pinky finger connections
                    color = self.finger_colors[4]
                else:
                    # Default color for palm or unexpected connections
                    color = self.line_color
            else:
                # Use the same color for all connections
                color = self.line_color

            # Draw the line between the two landmarks
            cv2.line(image, start_point, end_point, color, self.line_thickness)

        return image

    def draw_convex_hull(self, image, landmark_list, color=(0, 255, 255), thickness=2):
        """
        Draw a convex hull around the hand points to create an outline.

        A convex hull is the smallest convex polygon that contains all the
        landmark points. This creates an outline around the hand shape.

        Args:
            image: The input image to draw on (numpy array).
            landmark_list: List of landmark positions [id, x, y].
            color: Color of the convex hull lines in BGR format.
            thickness: Thickness of the convex hull lines in pixels.

        Returns:
            image: The image with convex hull drawn.
        """
        # Return original image if insufficient landmarks for a meaningful hull
        if not landmark_list or len(landmark_list) < 5:
            return image

        # Extract points from landmark list for convex hull calculation
        # Convert to the format expected by cv2.convexHull
        points = np.array([[lm[1], lm[2]] for lm in landmark_list], dtype=np.int32)

        # Compute the convex hull using OpenCV
        # This returns the points that form the convex polygon
        hull = cv2.convexHull(points)

        # Draw the convex hull as a polygon
        # The True parameter means the polygon will be closed
        cv2.polylines(image, [hull], True, color, thickness)

        return image
