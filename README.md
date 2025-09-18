# 🎯 Face Recognition Attendance System with Emotion Detection

![Python](https://img.shields.io/badge/Python-3.10-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Neural%20Networks-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## 📌 Overview
This project was developed as part of the **Intro to AI & Computer Vision Summer Program**.  
It integrates **Face Recognition** with **Emotion Detection** to create a real-time **Attendance System**.  

- ✅ Detects and recognizes faces via webcam  
- ✅ Records attendance automatically in **CSV & SQLite database**  
- ✅ Identifies emotions (happy, sad, neutral, etc.) using **ML & CNN models**  
- ✅ Built with **Python & OpenCV**, applying OOP principles  

---

## 🛠️ Tech Stack
- **Programming:** Python 3.10  
- **Libraries:** OpenCV, NumPy, Pandas, Scikit-learn, TensorFlow/Keras  
- **Database:** SQLite + CSV  
- **Concepts:** OOP, Machine Learning, Neural Networks, Computer Vision  

---

## 📂 Project Structure
├── dataset/ # Training images & model files
├── attendance.db # SQLite database
├── attendance_log.csv # Attendance log file
├── pm.py # Main Python script
├── Report.pdf # Documentation & explanation
├── .gitignore # Ignored files & folders
└── requirements.txt # Dependencies (to be created)





## 🚀 Installation & Usage
1. **Clone the repo**
  
   git clone https://github.com/Michaelll402/face-recognition-attendance.git
   cd face-recognition-attendance
2. Create virtual environment (recommended)

bash
Copy code
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

3. Install dependencies


Copy code
pip install -r requirements.txt

4. Run the project


Copy code
python pm.py
