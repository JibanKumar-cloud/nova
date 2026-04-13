"""Vision — Camera capture and facial expression analysis."""

import numpy as np
import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


class VisionModule:
    """Captures and analyzes visual input from camera.
    
    Uses smart snapshots (not continuous video):
    - Periodic captures every N seconds
    - Triggered when user goes quiet
    - On-demand when user says "look at this"
    
    Analyzes:
    - Facial expression (happy, sad, angry, etc.)
    - Eye contact
    - Posture estimation
    - Environmental context (lighting, setting)
    """
    
    def __init__(self, config: dict):
        self.config = config.get("vision", {})
        self.enabled = self.config.get("enabled", False)
        self.snapshot_interval = self.config.get("snapshot_interval", 30)
        self.camera_index = self.config.get("camera_index", 0)
        self.resolution = self.config.get("resolution", [640, 480])
        self.camera = None
        self.last_snapshot_time = 0
        self.face_cascade = None
    
    def initialize(self):
        """Initialize camera and face detection."""
        if not self.enabled:
            logger.info("Vision disabled")
            return
        
        try:
            import cv2
            self.camera = cv2.VideoCapture(self.camera_index)
            if self.camera.isOpened():
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                logger.info("Camera initialized")
            else:
                logger.warning("Camera not available")
                self.camera = None
            
            # Load face detection cascade
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        except ImportError:
            logger.warning("OpenCV not available — vision disabled")
            self.enabled = False
        except Exception as e:
            logger.warning(f"Vision init failed: {e}")
            self.enabled = False
    
    def should_capture(self, user_silent_seconds: float = 0) -> bool:
        """Determine if it's time for a snapshot."""
        if not self.enabled or not self.camera:
            return False
        
        now = time.time()
        
        # Periodic capture
        if now - self.last_snapshot_time >= self.snapshot_interval:
            return True
        
        # User went quiet
        silent_threshold = self.config.get("triggers", {}).get("user_silent_seconds", 10)
        if user_silent_seconds >= silent_threshold:
            return True
        
        return False
    
    def capture_and_analyze(self) -> dict:
        """Capture a frame and analyze it."""
        if not self.enabled or not self.camera:
            return {}
        
        try:
            import cv2
            
            ret, frame = self.camera.read()
            if not ret:
                return {}
            
            self.last_snapshot_time = time.time()
            
            # Analyze the frame
            analysis = self._analyze_frame(frame)
            
            # We do NOT store the raw image (privacy)
            # Only the extracted features are kept
            return analysis
        
        except Exception as e:
            logger.error(f"Capture failed: {e}")
            return {}
    
    def _analyze_frame(self, frame: np.ndarray) -> dict:
        """Extract visual features from a camera frame."""
        import cv2
        
        result = {
            "face_detected": False,
            "expression": "neutral",
            "expression_confidence": 0.0,
            "eye_contact": False,
            "posture": "unknown",
            "lighting": "normal",
            "timestamp": time.time(),
        }
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            
            if len(faces) > 0:
                result["face_detected"] = True
                
                # Get largest face
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                face_roi = gray[y:y+h, x:x+w]
                
                # Basic expression analysis from face ROI
                result.update(self._analyze_expression(face_roi))
                
                # Check if face is centered (proxy for eye contact)
                frame_center_x = frame.shape[1] / 2
                face_center_x = x + w / 2
                result["eye_contact"] = abs(face_center_x - frame_center_x) < frame.shape[1] * 0.2
        
        # Lighting analysis
        brightness = np.mean(gray)
        if brightness < 50:
            result["lighting"] = "dark"
        elif brightness > 200:
            result["lighting"] = "bright"
        else:
            result["lighting"] = "normal"
        
        return result
    
    def _analyze_expression(self, face_roi: np.ndarray) -> dict:
        """Analyze facial expression from face region.
        
        This is a simplified version. In production, use a
        dedicated facial expression recognition model like
        FER or a fine-tuned CNN.
        """
        # Simple heuristic based on face features
        # Real implementation would use a trained model
        mean_intensity = np.mean(face_roi)
        std_intensity = np.std(face_roi)
        
        # Very rough heuristic (placeholder for real model)
        if std_intensity > 60:
            expression = "surprised"
            confidence = 0.4
        elif mean_intensity < 80:
            expression = "sad"
            confidence = 0.3
        elif mean_intensity > 160:
            expression = "happy"
            confidence = 0.3
        else:
            expression = "neutral"
            confidence = 0.5
        
        return {
            "expression": expression,
            "expression_confidence": confidence,
        }
    
    def shutdown(self):
        """Release camera."""
        if self.camera:
            self.camera.release()
            logger.info("Camera released")
    
    def capture_on_demand(self) -> dict:
        """Capture immediately (user requested)."""
        self.last_snapshot_time = 0  # Reset timer
        return self.capture_and_analyze()
