import cv2
import os
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import sqlite3
from deepface import DeepFace
import pandas as pd
import time
from PIL import Image, ImageTk
import random
import threading
import csv

# Configuration
DATASET_DIR = "dataset"
DATABASE_FILE = "attendance.db"
CSV_FILE = "attendance_log.csv"

QUOTES = {
    "happy": ["Keep shining! Your positive energy is amazing!", "Your smile brightens everyone's day!"],
    "sad": ["Tomorrow brings new opportunities", "You're stronger than you think"],
    "angry": ["Take a deep breath. You can turn this day around", "You control your reactions"],
    "neutral": ["Today is full of possibilities!", "Every moment is a fresh start"],
    "surprise": ["Life is full of beautiful surprises!", "Embrace the unexpected!"],
    "disgust": ["Focus on the positive things today", "You have the power to change your perspective"],
    "fear": ["You are braver than you believe!", "Courage is acting despite fear"]
}

# CSV Functions
def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, 'w', newline='', encoding='utf-8') as file:
            csv.writer(file).writerow(["ID", "Name", "Entry_Time", "Exit_Time", "Emotion", "Confidence", "Date"])

def log_csv(name, entry_time, exit_time=None, emotion=None, confidence=0.0):
    init_csv()
    last_id = 0
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, 'r', encoding='utf-8') as file:
            for row in csv.reader(file):
                if row and row[0] != "ID": 
                    try: last_id = max(last_id, int(row[0]))
                    except: pass
    
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow([last_id + 1, name, entry_time, exit_time or "", emotion or "", round(confidence, 3), datetime.now().strftime("%Y-%m-%d")])

def update_exit_csv(name):
    if not os.path.exists(CSV_FILE): return
    rows = []
    with open(CSV_FILE, 'r', encoding='utf-8') as file:
        rows = list(csv.reader(file))
    
    exit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    current_date = datetime.now().strftime("%Y-%m-%d")
    
    for i in range(len(rows) - 1, 0, -1):
        if len(rows[i]) >= 7 and rows[i][1] == name and rows[i][6] == current_date and rows[i][3] == "":
            rows[i][3] = exit_time
            break
    
    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as file:
        csv.writer(file).writerows(rows)

def update_emotion_csv(name, emotion):
    if not os.path.exists(CSV_FILE): return
    rows = []
    with open(CSV_FILE, 'r', encoding='utf-8') as file:
        rows = list(csv.reader(file))
    
    current_date = datetime.now().strftime("%Y-%m-%d")
    for i in range(len(rows) - 1, 0, -1):
        if len(rows[i]) >= 7 and rows[i][1] == name and rows[i][6] == current_date and rows[i][4] == "":
            rows[i][4] = emotion
            break
    
    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as file:
        csv.writer(file).writerows(rows)

# Database Functions
def setup_database():
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, entry_time TEXT NOT NULL, exit_time TEXT, emotion TEXT, confidence REAL)''')
    conn.commit()
    conn.close()

def log_attendance(person_name, confidence=0.0):
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    entry_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO attendance (name, entry_time, confidence) VALUES (?, ?, ?)", (person_name, entry_time, confidence))
    conn.commit()
    conn.close()
    log_csv(person_name, entry_time, confidence=confidence)

def update_exit_time(person_name):
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    exit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""UPDATE attendance SET exit_time = ? WHERE id = (SELECT id FROM attendance WHERE name = ? AND exit_time IS NULL ORDER BY entry_time DESC LIMIT 1)""", (exit_time, person_name))
    conn.commit()
    conn.close()
    update_exit_csv(person_name)

def log_emotion(person_name, emotion):
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute("""UPDATE attendance SET emotion = ? WHERE id = (SELECT id FROM attendance WHERE name = ? AND emotion IS NULL ORDER BY entry_time DESC LIMIT 1)""", (emotion, person_name))
    conn.commit()
    conn.close()
    update_emotion_csv(person_name, emotion)

def get_attendance_records():
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute("SELECT * FROM attendance ORDER BY entry_time DESC")
    records = c.fetchall()
    conn.close()
    return records

def get_active_users():
    conn = sqlite3.connect(DATABASE_FILE)
    c = conn.cursor()
    c.execute("SELECT DISTINCT name FROM attendance WHERE exit_time IS NULL")
    users = [row[0] for row in c.fetchall()]
    conn.close()
    return users

# Camera Management Class
class CameraManager:
    def __init__(self):
        self.cap = None
        
    def initialize_color_camera(self):
        for backend in [cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY]:
            for camera_index in range(3):
                self.cap = cv2.VideoCapture(camera_index, backend)
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    self.cap.set(cv2.CAP_PROP_FPS, 30)
                    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                    ret, test_frame = self.cap.read()
                    if ret and test_frame is not None:
                        return True
                self.cap.release()
        return False
            
    def get_color_frame(self):
        if not self.cap or not self.cap.isOpened():
            return False, None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None
        
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 1:
            frame = cv2.cvtColor(frame.squeeze(), cv2.COLOR_GRAY2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4, 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.2, 0, 255)
            frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        except:
            pass
        return True, frame
        
    def release(self):
        if self.cap:
            self.cap.release()

# Face Recognition Engine
class FaceRecognitionEngine:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.emotion_cache = {}
        
    def capture_faces(self, person_name, num_images=40):
        if not os.path.exists(DATASET_DIR):
            os.makedirs(DATASET_DIR)
        person_dir = os.path.join(DATASET_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)
        
        camera = CameraManager()
        if not camera.initialize_color_camera():
            return False
        
        count = 0
        while count < num_images:
            ret, frame = camera.get_color_frame()
            if not ret:
                break
            
            display_frame = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(120, 120))
            
            for (x, y, w, h) in faces:
                padding = 20
                x_start, y_start = max(0, x - padding), max(0, y - padding)
                x_end, y_end = min(frame.shape[1], x + w + padding), min(frame.shape[0], y + h + padding)
                face_img = frame[y_start:y_end, x_start:x_end]
                
                if face_img.size > 0 and len(face_img.shape) == 3:
                    cv2.imwrite(os.path.join(person_dir, f"{person_name}_{count:04d}.jpg"), face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    count += 1
                    
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                time.sleep(0.15)
                break
            
            cv2.putText(display_frame, f"Capturing: {count}/{num_images}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display_frame, "Look at camera - Press 'q' to stop", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('COLOR Face Capture', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        camera.release()
        cv2.destroyAllWindows()
        return count >= 20
    
    def recognize_and_detect_emotion(self, frame):
        try:
            temp_path = "temp_recognition.jpg"
            cv2.imwrite(temp_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            results = DeepFace.find(img_path=temp_path, db_path=DATASET_DIR, enforce_detection=False, silent=True, distance_metric="cosine")
            
            name, confidence, emotion, bbox = None, 0.0, None, None
            
            if results and len(results) > 0:
                df = results[0]
                if not df.empty:
                    distance = df['distance'].iloc[0]
                    if distance < 0.65:
                        identity_path = df['identity'].iloc[0]
                        name = os.path.basename(os.path.dirname(identity_path))
                        confidence = 1 - distance
                        
                        x, y = max(0, int(df['source_x'].iloc[0])), max(0, int(df['source_y'].iloc[0]))
                        w, h = min(frame.shape[1] - x, int(df['source_w'].iloc[0])), min(frame.shape[0] - y, int(df['source_h'].iloc[0]))
                        bbox = (x, y, w, h)
                        
                        if w > 100 and h > 100:
                            face_roi = frame[y:y+h, x:x+w]
                            emotion = self.detect_emotion_from_roi(face_roi, name)
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return name, confidence, emotion, bbox
            
        except Exception as e:
            return None, 0.0, None, None
    
    def detect_emotion_from_roi(self, face_roi, person_name):
        try:
            if face_roi is None or face_roi.size == 0:
                return None
                
            current_time = time.time()
            if person_name in self.emotion_cache:
                last_time, last_emotion = self.emotion_cache[person_name]
                if current_time - last_time < 3:
                    return last_emotion
            
            if face_roi.shape[0] < 48 or face_roi.shape[1] < 48:
                return None
                
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB) if len(face_roi.shape) == 3 else face_roi
            temp_face_path = "temp_emotion_face.jpg"
            cv2.imwrite(temp_face_path, face_rgb, [cv2.IMWRITE_JPEG_QUALITY, 100])
            
            for attempt in range(2):
                try:
                    emotion_result = DeepFace.analyze(temp_face_path, actions=['emotion'], enforce_detection=False, silent=True, detector_backend='opencv')
                    
                    if emotion_result and len(emotion_result) > 0:
                        emotion = emotion_result[0]['dominant_emotion']
                        confidence = emotion_result[0]['emotion'][emotion]
                        
                        if confidence > 30:
                            self.emotion_cache[person_name] = (current_time, emotion)
                            if os.path.exists(temp_face_path):
                                os.remove(temp_face_path)
                            return emotion
                            
                except:
                    continue
            
            if os.path.exists(temp_face_path):
                os.remove(temp_face_path)
            return None
            
        except:
            return None

# Main GUI Application
class AttendanceApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition Attendance System - COLOR & EMOTION + CSV")
        self.geometry("1200x800")
        self.configure(bg='#f0f0f0')
        
        setup_database()
        init_csv()
        self.camera = CameraManager()
        self.face_engine = FaceRecognitionEngine()
        self.is_running = False
        self.logged_users = set()
        self.frame_count = 0
        
        self.create_widgets()
        self.update_active_display()
    
    def create_widgets(self):
        main_frame = ttk.Frame(self, padding="15")
        main_frame.pack(fill="both", expand=True)
        
        ttk.Label(main_frame, text="Face Recognition Attendance System", font=("Arial", 18, "bold")).pack(pady=(0, 10))
        
        # Controls
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill="x", pady=(0, 15))
        
        main_controls = ttk.Frame(control_frame)
        main_controls.pack(side="left")
        
        self.start_btn = ttk.Button(main_controls, text="▶️ Start Recognition", command=self.start_recognition)
        self.start_btn.pack(side="left", padx=(0, 10))
        
        self.stop_btn = ttk.Button(main_controls, text="⏹️ Stop Recognition", command=self.stop_recognition, state="disabled")
        self.stop_btn.pack(side="left", padx=(0, 10))
        
        # Status
        status_controls = ttk.Frame(control_frame)
        status_controls.pack(side="right")
        
        self.status_label = ttk.Label(status_controls, text="Status: Ready", font=("Arial", 12, "bold"), foreground="blue")
        self.status_label.pack(side="left", padx=(0, 15))
        
        self.active_frame = ttk.LabelFrame(status_controls, text="Currently Active")
        self.active_frame.pack(side="left")
        self.active_label = ttk.Label(self.active_frame, text="No active users")
        self.active_label.pack(padx=10, pady=5)
        
        # Add person
        add_frame = ttk.LabelFrame(main_frame, text="➕ Add New Person")
        add_frame.pack(fill="x", pady=(0, 15))
        
        input_frame = ttk.Frame(add_frame)
        input_frame.pack(pady=10)
        
        ttk.Label(input_frame, text="Name:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 5))
        self.name_entry = ttk.Entry(input_frame, width=25, font=("Arial", 10))
        self.name_entry.pack(side="left", padx=(0, 10))
        ttk.Button(input_frame, text="📸 Capture Faces", command=self.capture_new_person).pack(side="left")
        
        # Video display
        video_frame = ttk.LabelFrame(main_frame, text="Live Video Feed")
        video_frame.pack(fill="both", expand=True, pady=(0, 15))
        
        self.video_label = ttk.Label(video_frame, text="Camera feed will appear here\nClick 'Start Recognition' to begin")
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Messages
        message_frame = ttk.LabelFrame(main_frame, text="💬 Messages & Emotions")
        message_frame.pack(fill="x", pady=(0, 15))
        
        self.message_label = ttk.Label(message_frame, text="Welcome! Add people and start recognition", font=("Arial", 14, "bold"))
        self.message_label.pack(pady=(10, 5))
        
        self.quote_label = ttk.Label(message_frame, text="", wraplength=900, font=("Arial", 12, "italic"), foreground="green")
        self.quote_label.pack(pady=(0, 10))
        
        # Utilities
        util_frame = ttk.Frame(main_frame)
        util_frame.pack(fill="x")
        
        util_controls = ttk.Frame(util_frame)
        util_controls.pack(side="right")
        
        ttk.Button(util_controls, text="🚪 Logout All", command=self.logout_all).pack(side="right", padx=(10, 0))
        ttk.Button(util_controls, text="📊 Generate Report", command=self.generate_report).pack(side="right", padx=(10, 0))
        ttk.Button(util_controls, text="📈 Open CSV File", command=self.open_csv_file).pack(side="right", padx=(10, 0))
    
    def open_csv_file(self):
        try:
            if os.path.exists(CSV_FILE):
                os.startfile(CSV_FILE)
                messagebox.showinfo("Success", f"Opening CSV file: {CSV_FILE}")
            else:
                messagebox.showwarning("File Not Found", "CSV file not found. Start recognition to create it.")
        except:
            try: os.system(f"open {CSV_FILE}")
            except: 
                try: os.system(f"xdg-open {CSV_FILE}")
                except: messagebox.showerror("Error", "Cannot open CSV file")
    
    def update_active_display(self):
        active = get_active_users()
        if active:
            self.active_label.config(text=f"Active: {', '.join(active)}", foreground="green")
        else:
            self.active_label.config(text="No active users", foreground="gray")
        self.after(5000, self.update_active_display)
    
    def capture_new_person(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Input Error", "Please enter a name")
            return
        
        was_running = self.is_running
        if was_running:
            self.stop_recognition()
        
        def capture_thread():
            success = self.face_engine.capture_faces(name)
            self.after(100, lambda: self.capture_complete(success, name, was_running))
        
        threading.Thread(target=capture_thread, daemon=True).start()
        self.name_entry.delete(0, 'end')
    
    def capture_complete(self, success, name, was_running):
        if success:
            messagebox.showinfo("Success", f"Successfully captured faces for {name}!")
        else:
            messagebox.showerror("Error", "Failed to capture faces. Please try again.")
        if was_running:
            self.start_recognition()
    
    def start_recognition(self):
        if not os.path.exists(DATASET_DIR) or not os.listdir(DATASET_DIR):
            messagebox.showwarning("No Dataset", "No faces in dataset. Please add people first.")
            return
        
        if not self.camera.initialize_color_camera():
            messagebox.showerror("Camera Error", "Cannot initialize camera")
            return
        
        self.is_running = True
        self.start_btn["state"] = "disabled"
        self.stop_btn["state"] = "normal"
        self.status_label.config(text="Status: Recognition Active", foreground="green")
        self.message_label.config(text="Camera active - looking for faces...")
        self.update_frame()
    
    def stop_recognition(self):
        self.is_running = False
        self.camera.release()
        cv2.destroyAllWindows()
        
        self.start_btn["state"] = "normal"
        self.stop_btn["state"] = "disabled"
        self.status_label.config(text="Status: Stopped", foreground="red")
        self.message_label.config(text="Recognition stopped")
    
    def logout_all(self):
        active = get_active_users()
        if not active:
            messagebox.showinfo("Info", "No users to logout")
            return
        
        for user in active:
            update_exit_time(user)
        
        self.logged_users.clear()
        messagebox.showinfo("Success", f"Logged out {len(active)} users")
        self.update_active_display()
    
    def generate_report(self):
        records = get_attendance_records()
        if not records:
            messagebox.showinfo("No Data", "No attendance records to generate report")
            return
        
        df = pd.DataFrame(records, columns=["ID", "Name", "Entry", "Exit", "Emotion", "Confidence"])
        filename = f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        messagebox.showinfo("Success", f"Additional CSV Report generated: {filename}")
    
    def update_frame(self):
        if not self.is_running:
            return
        
        ret, frame = self.camera.get_color_frame()
        if not ret:
            self.after(50, self.update_frame)
            return
        
        display_frame = frame.copy()
        self.frame_count += 1
        
        if self.frame_count % 3 == 0:
            name, confidence, emotion, bbox = self.face_engine.recognize_and_detect_emotion(frame)
            
            if name and bbox:
                x, y, w, h = bbox
                
                if name not in self.logged_users:
                    log_attendance(name, confidence)
                    self.logged_users.add(name)
                    self.message_label.config(text=f"Welcome, {name}! (Confidence: {confidence:.2f})")
                    self.update_active_display()
                
                if emotion:
                    log_emotion(name, emotion)
                    quote = random.choice(QUOTES.get(emotion, QUOTES['neutral']))
                    self.quote_label.config(text=f"Emotion: {emotion.upper()} - {quote}")
                    self.message_label.config(text=f"{name} looks {emotion}!")
                
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                label = f"{name} ({confidence:.2f})"
                if emotion:
                    label += f" - {emotion}"
                cv2.putText(display_frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_engine.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
                
                for (x, y, w, h) in faces:
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(display_frame, "UNKNOWN", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                if len(faces) > 0:
                    self.message_label.config(text="Unknown person detected")
                else:
                    self.message_label.config(text="Searching for faces...")
        
        self.display_frame(display_frame)
        self.after(100, self.update_frame)
    
    def display_frame(self, display_frame):
        try:
            if display_frame is None or display_frame.size == 0:
                return
                
            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB) if len(display_frame.shape) == 3 else display_frame
            img_pil = Image.fromarray(display_rgb)
            img_resized = img_pil.resize((900, 500), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(image=img_resized)
            
            self.video_label.config(image=img_tk)
            self.video_label.image = img_tk
            
        except Exception as e:
            self.video_label.config(text=f"Display Error: {e}")
    
    def on_closing(self):
        self.stop_recognition()
        self.destroy()

def main():
    try:
        print("Starting Face Recognition Attendance System with CSV Logging...")
        print(f"CSV file will be created/updated at: {CSV_FILE}")
        
        app = AttendanceApp()
        app.protocol("WM_DELETE_WINDOW", app.on_closing)
        app.mainloop()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Error", f"Application failed: {e}")

if __name__ == "__main__":
    main()