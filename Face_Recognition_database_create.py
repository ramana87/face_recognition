import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog, ttk
from typing import List, Tuple
import pickle
from collections import defaultdict

class VideoFaceRecognitionSystem:
    def __init__(self):
        self.video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
        self.yolo_model = None
        self.arcface_model = None
        self.sface_model = None
        self.face_database = {}
        self.recognition_method = 'arcface'  # or 'sface'
        
    def scan_videos(self, folder_path: str) -> List[Path]:
        """Scan folder for video files"""
        folder = Path(folder_path)
        videos = []
        
        print(f"\nScanning folder: {folder_path}")
        for ext in self.video_extensions:
            videos.extend(folder.glob(f"*{ext}"))
            videos.extend(folder.glob(f"*{ext.upper()}"))
        
        print(f"Found {len(videos)} video files")
        return sorted(videos)
    
    def select_videos_gui(self, video_list: List[Path]) -> List[Path]:
        """GUI for selecting videos to process"""
        selected = []
        
        root = tk.Tk()
        root.title("Select Videos to Process")
        root.geometry("600x400")
        
        frame = ttk.Frame(root, padding="10")
        frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        ttk.Label(frame, text="Select videos to process:").grid(row=0, column=0, columnspan=2, pady=5)
        
        listbox = tk.Listbox(frame, selectmode=tk.MULTIPLE, width=70, height=15)
        listbox.grid(row=1, column=0, columnspan=2, pady=5)
        
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=listbox.yview)
        scrollbar.grid(row=1, column=2, sticky=(tk.N, tk.S))
        listbox.config(yscrollcommand=scrollbar.set)
        
        for video in video_list:
            listbox.insert(tk.END, video.name)
        
        def select_all():
            listbox.select_set(0, tk.END)
        
        def on_ok():
            indices = listbox.curselection()
            selected.extend([video_list[i] for i in indices])
            root.quit()
            root.destroy()
        
        ttk.Button(frame, text="Select All", command=select_all).grid(row=2, column=0, pady=5)
        ttk.Button(frame, text="OK", command=on_ok).grid(row=2, column=1, pady=5)
        
        root.mainloop()
        return selected
    
    
    def load_yolov8_face(self, model_path: str = "D:\Face Recognition\yolov8m-face-lindevs.pt"):
        """Load YOLOv8-face model"""
        print("\nLoading YOLOv8-face model...")
        if model_path is not None:
            self.yolo_model = YOLO(model_path)
            print("YOLOv8-face model loaded successfully")
            return
        else:
            print(f"Model path {model_path} does not exist.")
        
        
    
    def download_arcface_model(self, model_dir: str = "models") -> str:
        """Download ArcFace model if not exists"""
        import urllib.request
        import os
        
        os.makedirs(model_dir, exist_ok=True)
        model_path = "/media/mdmlab/F47CCC667CCC2568/Python code/arcface.onnx"
        
        if os.path.exists(model_path):
            print(f"ArcFace model already exists at {model_path}")
            return model_path
        
        print("Downloading ArcFace model (this may take a few minutes)...")
        model_url = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcface-r100-8.onnx"
        
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print(f"Model downloaded successfully to {model_path}")
            return model_path
        except Exception as e:
            print(f"Error downloading model: {e}")
            print("\nAlternative download options:")
            print("1. Download from: https://github.com/deepinsight/insightface/tree/master/model_zoo")
            print("2. Or use: https://github.com/onnx/models/tree/main/validated/vision/body_analysis/arcface")
            return None
    
    def load_arcface(self):
        """Load ArcFace model for face recognition"""
        print("\nLoading ArcFace model...")
        
        # Try to download or find model
        model_path = self.download_arcface_model()
        
        if model_path is None:
            # Try alternative local paths
            alternative_paths = [
                "arcface_model.onnx",
                "models/arcface_model.onnx",
                "arcface-r100-8.onnx",
                "models/arcface-r100-8.onnx"
            ]
            
            for path in alternative_paths:
                if Path(path).exists():
                    model_path = path
                    print(f"Found model at: {model_path}")
                    break
        
        if model_path is None:
            print("ERROR: Could not find or download ArcFace model")
            print("\nManual download instructions:")
            print("1. Visit: https://github.com/deepinsight/insightface/tree/master/model_zoo")
            print("2. Download any .onnx model (e.g., buffalo_l, antelopev2)")
            print("3. Place in 'models/' folder or current directory")
            return
        
        try:
            self.arcface_model = cv2.dnn.readNetFromONNX(model_path)
            print("ArcFace model loaded successfully")
        except Exception as e:
            print(f"Error loading ArcFace: {e}")
            print(f"Model path: {model_path}")
            print("Please ensure the ONNX model is compatible with OpenCV DNN")
    
    def download_sface_model(self, model_dir: str = "models") -> str:
        """Download SFace model if not exists"""
        import urllib.request
        import os
        
        os.makedirs(model_dir, exist_ok=True)
        model_path = "D:\Face Recognition\face_recognition_sface_2021dec.onnx"
        
        if os.path.exists(model_path):
            print(f"SFace model already exists at {model_path}")
            return model_path
        
        print("Downloading SFace model...")
        model_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print(f"SFace model downloaded successfully to {model_path}")
            return model_path
        except Exception as e:
            print(f"Error downloading SFace model: {e}")
            return None
    
    def load_sface(self):
        """Load SFace model for face recognition"""
        print("\nLoading SFace model...")
        
        # Try to download or find model
        model_path = self.download_sface_model()
        
        if model_path is None:
            # Try alternative local paths
            alternative_paths = [
                "face_recognition_sface_2021dec.onnx",
            ]
            
            for path in alternative_paths:
                if Path(path).exists():
                    model_path = path
                    print(f"Found model at: {model_path}")
                    break
        
        if model_path is None:
            print("ERROR: Could not find or download SFace model")
            print("Please download from: https://github.com/opencv/opencv_zoo")
            return
        
        try:
            self.sface_model = cv2.FaceRecognizerSF.create(model_path, "")
            print("SFace model loaded successfully")
        except Exception as e:
            print(f"Error loading SFace: {e}")
            print(f"Model path: {model_path}")
            print("Trying alternative method...")
            try:
                # Alternative using DNN
                self.sface_model = cv2.dnn.readNet(model_path)
                print("SFace loaded using DNN backend")
            except:
                print("Failed to load SFace model")
    
    def detect_faces_yolo(self, frame: np.ndarray, conf_threshold: float = 0.5) -> List[Tuple]:
        """Detect faces using YOLOv8"""
        results = self.yolo_model(frame, conf=conf_threshold, verbose=False)
        
        faces = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                faces.append((x1, y1, x2, y2, conf))
        
        return faces
    
    def extract_face_embedding_arcface(self, face_img: np.ndarray) -> np.ndarray:
        """Extract face embedding using ArcFace"""
        if self.arcface_model is None:
            return None
        
        # Preprocess face image
        face_img = cv2.resize(face_img, (112, 112))

        # Use OpenCV's blobFromImage to create a NCHW blob with correct channel order
        # swapRB=True converts BGR->RGB which ArcFace expects, scalefactor normalizes to [0,1]
        blob = cv2.dnn.blobFromImage(face_img, scalefactor=1.0/255.0,
                                     size=(112, 112), mean=(127.5, 127.5, 127.5),
                                     swapRB=True, crop=False)

        # Get embedding
        self.arcface_model.setInput(blob)
        embedding = self.arcface_model.forward()
        
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.flatten()
    
    def extract_face_embedding_sface(self, frame: np.ndarray, face_box: Tuple) -> np.ndarray:
        """Extract face embedding using SFace"""
        if self.sface_model is None:
            return None
        
        x1, y1, x2, y2 = face_box[:4]
        face_align = self.sface_model.alignCrop(frame, np.array([[x1, y1, x2, y2]]))
        embedding = self.sface_model.feature(face_align)
        
        return embedding.flatten()

    def extract_face_embedding_image_sface(self, face_img: np.ndarray) -> np.ndarray:
        """Extract SFace embedding from a cropped face image"""
        if self.sface_model is None or face_img is None:
            return None

        # Resize to expected size
        try:
            face_resized = cv2.resize(face_img, (112, 112))
        except Exception:
            return None

        # Try using FaceRecognizerSF API first
        
        embedding = self.sface_model.feature(face_resized)
        return embedding.flatten()
    
    
    def compare_faces(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between embeddings"""
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        return float(similarity)
    
    def register_face(self, name: str, embedding: np.ndarray, known_face_database: dict):
        """Register a face in the database"""
        # Use the provided database dict so caller can manage persistence
        if known_face_database is None:
            return

        if name not in known_face_database:
            known_face_database[name] = []
        known_face_database[name].append(embedding)
    
    def recognize_face(self, embedding: np.ndarray, threshold: float = 0.25) -> Tuple[str, float]:
        """Recognize face from database"""
        if not self.known_face_database or embedding is None:
            return "Unknown", 0.0
        
        best_match = "Unknown"
        best_score = 0.0
        
        for name, embeddings in self.known_face_database.items():
            for db_embedding in embeddings:
                score = self.compare_faces(embedding, db_embedding)
                if score > best_score:
                    best_score = score
                    best_match = name
        
        if best_score < threshold:
            return "Unknown", best_score
        
        return best_match, best_score
    
    def process_video(self, video_path: Path, output_path: Path = None, 
                     skip_frames: int = 5, save_output: bool = True):
        """Process video for face detection and recognition"""
        print(f"\nProcessing: {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {fps}fps, Total frames: {total_frames}")
        
        # Setup video writer
        out = None
        if save_output and output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        frame_count = 0
        detected_faces = defaultdict(int)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every nth frame
            if frame_count % skip_frames != 0:
                if out:
                    out.write(frame)
                continue
            
            # Detect faces
            faces = self.detect_faces_yolo(frame)
            
            # Process each detected face
            for face in faces:
                x1, y1, x2, y2, conf = face
                
                # Extract face region
                face_img = frame[y1:y2, x1:x2]
                
                # Get embedding based on selected method
                if self.recognition_method == 'arcface':
                    embedding = self.extract_face_embedding_arcface(face_img)
                else:  # sface
                    embedding = self.extract_face_embedding_sface(frame, face)
                
                # Recognize face
                name, score = self.recognize_face(embedding)
                detected_faces[name] += 1
                
                # Draw bounding box and label
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"{name}: {score:.2f}"
                cv2.putText(frame, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Write frame
            if out:
                out.write(frame)
            
            # Progress
            if frame_count % 100 == 0:
                print(f"Processed {frame_count}/{total_frames} frames", end='\r')
        
        cap.release()
        if out:
            out.release()
        
        print(f"\nCompleted processing {video_path.name}")
        print(f"Detected faces: {dict(detected_faces)}")
    
    def save_database(self, filepath: str = "face_database.pkl"):
        """Save face database to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.face_database, f)
        print(f"\nFace database saved to {filepath}")
    
    def load_database(self, filepath: str = "/media/mdmlab/F47CCC667CCC2568/Python code/face_database.pkl"):
        """Load face database from file"""
        try:
            with open(filepath, 'rb') as f:
                self.face_database = pickle.load(f)
            print(f"\nFace database loaded from {filepath}")
            print(f"Known faces: {list(self.face_database.keys())}")
        except FileNotFoundError:
            print(f"\nNo existing database found at {filepath}")


def main():
    """Main execution function"""
    known_face_database = {}
    # Initialize system
    system = VideoFaceRecognitionSystem()
    
    system.load_yolov8_face()
    
    system.recognition_method = 'sface'
    system.load_sface()
    
    image_dir = Path(r"D:\Face Recognition\Allan_photo")

    image_paths = [
        str(p) for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    ]

    for image_person in image_paths:
        img = cv2.imread(image_person)
        if img is None:
            print(f"Warning: could not read {image_person}")
            continue

        face_boxes = system.detect_faces_yolo(img)

        for idx, face_box in enumerate(face_boxes, start=1):
            x1, y1, x2, y2, conf = face_box
            face_crop = img[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            # Show the face to the user and ask for a name
            window_name = f"Face: {Path(image_person).name} - #{idx}"
            cv2.imshow(window_name, face_crop)
            cv2.waitKey(1)
            try:
                name = input(f"Enter name for face #{idx} from '{Path(image_person).name}' (leave empty to skip): ").strip()
            except Exception:
                name = ''
            cv2.destroyWindow(window_name)

            if not name:
                print("Skipped")
                continue

            # Extract embedding and register
            embedding = system.extract_face_embedding_image_sface(face_crop)
            if embedding is None:
                print("Failed to extract embedding for this face, skipping")
                continue

            system.register_face(name, embedding, known_face_database)

    # Save known face database to pickle
    try:
        with open('face_database_allan.pkl', 'wb') as f:
            pickle.dump(known_face_database, f)
        print("Saved known_face_database to 'face_database.pkl'")
    except Exception as e:
        print(f"Error saving known_face_database: {e}")

    
    


if __name__ == "__main__":
    main()