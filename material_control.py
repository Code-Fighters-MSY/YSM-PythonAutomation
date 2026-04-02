import cv2
import numpy as np

class Material:
    def __init__(self, pos=(200, 200), size=(100, 100), color=(0, 255, 0), rotation=0):
        self.pos = np.array(pos, dtype=float)
        self.size = np.array(size, dtype=float)
        self.base_color = color
        self.color = color
        self.rotation = rotation # degrees
        self.motion_level = 0

    def update(self, pos=None, size=None, rotation=None, tilts=None, hotspots=None):
        if pos is not None:
            self.pos = np.array(pos, dtype=float)
        if size is not None:
            self.size = np.array(size, dtype=float)
        
        # Base rotation from hand
        base_rotation = rotation if rotation is not None else self.rotation
        
        # Add influence from multiple face tilts
        face_influence = sum(tilts) if tilts else 0
        self.rotation = base_rotation + face_influence
        
        # Handle multiple motion hotspots
        self.motion_level = 0
        if hotspots:
            # Color based on maximum motion area detected
            max_area = max(h['area'] for h in hotspots)
            self.motion_level = max_area / 10000.0 # Normalize roughly
            
            if self.motion_level > 0.1:
                self.color = (0, 0, 255) # Red for high motion
            else:
                self.color = self.base_color
        else:
            self.color = self.base_color

    def apply_command(self, cmd):
        """Allows external AI Agent to control material properties."""
        if not cmd: return
        
        if "color" in cmd:
            self.color = tuple(cmd["color"])
            self.base_color = self.color # Permenant change
        if "size" in cmd:
            factor = max(0.5, min(2.0, cmd["size"]))
            self.size *= factor

    def draw(self, img):
        # Calculate the 4 corners of the rectangle
        w, h = self.size
        cx, cy = self.pos
        
        # Define the rectangle points relative to the center
        pts = np.array([
            [-w/2, -h/2],
            [w/2, -h/2],
            [w/2, h/2],
            [-w/2, h/2]
        ])

        # Rotation matrix
        theta = np.radians(self.rotation)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array(((c, -s), (s, c)))

        # Rotate and translate points
        rotated_pts = np.dot(pts, R.T) + self.pos
        
        # Convert to integer and draw
        rotated_pts = rotated_pts.astype(int)
        
        # Draw with slight transparency effect if motion is high
        overlay = img.copy()
        cv2.fillPoly(overlay, [rotated_pts], self.color)
        alpha = 0.6 if self.motion_level > 0.1 else 0.9
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        # Add a border
        cv2.polylines(img, [rotated_pts], True, (255, 255, 255), 2)
        
        # Add some "texture" or detail to make it look like a material
        cv2.circle(img, (int(cx), int(cy)), 5, (0, 0, 0), cv2.FILLED)
        
        return img
