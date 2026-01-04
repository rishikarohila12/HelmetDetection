import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
import numpy as np
import time
import pandas as pd
import io
import sqlite3
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# -----------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------
st.set_page_config(
    page_title="VisionAI Helmet Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# -----------------------------------------------------------
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🖼️ Image Detection"

# -----------------------------------------------------------
# 3. USER CONFIGURATION (Email)
# -----------------------------------------------------------
SENDER_EMAIL = "ruhelarishika@gmail.com"
SENDER_PASSWORD = "xrqb uqmj fdyy shyg"  # Your App Password
RECEIVER_EMAIL = "ruhelarishika@gmail.com"

# -----------------------------------------------------------
# 4. HELPER FUNCTIONS
# -----------------------------------------------------------
def play_alarm():
    sound_html = """
    <audio autoplay>
    <source src="https://assets.mixkit.co/active_storage/sfx/995/995-preview.mp3" type="audio/mp3">
    </audio>
    """
    st.components.v1.html(sound_html, height=0, width=0)

def init_db():
    conn = sqlite3.connect('helmet_logs.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detections
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  date TEXT, time TEXT, count INTEGER, avg_conf REAL)''')
    conn.commit()
    conn.close()

def log_to_db(count, avg_conf):
    conn = sqlite3.connect('helmet_logs.db')
    c = conn.cursor()
    c.execute("INSERT INTO detections (date, time, count, avg_conf) VALUES (?, ?, ?, ?)",
              (time.strftime("%Y-%m-%d"), time.strftime("%H:%M:%S"), count, float(avg_conf)))
    conn.commit()
    conn.close()

def load_logs():
    conn = sqlite3.connect('helmet_logs.db')
    try:
        df = pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", conn)
    except:
        df = pd.DataFrame(columns=["id", "date", "time", "count", "avg_conf"])
    conn.close()
    return df

def send_email_thread(image_array, count):
    try:
        msg = MIMEMultipart()
        msg['Subject'] = f"🚨 ALERT: {count} Traffic Violations Detected"
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL
        body = f"Violation Alert at {time.strftime('%H:%M:%S')}.\nCamera: CCTV-01\nEvidence Attached."
        msg.attach(MIMEText(body, 'plain'))
        
        is_success, buffer = cv2.imencode(".jpg", cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))
        if is_success:
            msg.attach(MIMEImage(buffer.tobytes()))
        
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
            print("Email sent successfully!")
    except Exception as e:
        print(f"Email Error: {e}")

def generate_pdf(dataframe):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    c.setFont("Helvetica-Bold", 14); c.drawString(180, 800, "Helmet Detection Report")
    c.setFont("Helvetica", 10); c.drawString(50, 770, f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    y = 730
    c.drawString(50, y, "Date"); c.drawString(150, y, "Time"); c.drawString(250, y, "Count"); c.drawString(350, y, "Avg Conf")
    y -= 20
    for i, row in dataframe.iterrows():
        c.drawString(50, y, str(row['date'])); c.drawString(150, y, str(row['time']))
        c.drawString(250, y, str(row['count'])); c.drawString(350, y, f"{row['avg_conf']:.2%}")
        y -= 20
        if y < 50: c.showPage(); y = 800
    c.save(); buffer.seek(0)
    return buffer

init_db()

# -----------------------------------------------------------
# 5. LOAD MODEL
# -----------------------------------------------------------
@st.cache_resource
def load_model():
    try:
        return YOLO('best.pt')
    except:
        return YOLO('yolov8n.pt')

model = load_model()

# -----------------------------------------------------------
# 6. PROCESS FRAME (Clean - No Banner)
# -----------------------------------------------------------
def process_frame(frame, conf_threshold):
    # 1. Run Prediction
    results = model(frame, conf=conf_threshold)
    
    # 2. Get Annotated Frame (Bounding Boxes only)
    annotated_frame_bgr = results[0].plot()
    
    # 3. Calculate Violations
    violation_count = 0
    confs = []
    
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = results[0].names[cls_id].lower()
        conf = float(box.conf[0])
        
        if "without" in class_name or "no helmet" in class_name:
            violation_count += 1
            confs.append(conf)
            
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return annotated_frame_bgr, violation_count, avg_conf

# -----------------------------------------------------------
# 7. LOGIN PAGE
# -----------------------------------------------------------
def login_page():
    st.title("🛡️ VisionAI Helmet System")
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        with st.form("login"):
            user = st.text_input("Username"); pwd = st.text_input("Password", type="password")
            if st.form_submit_button("Login", use_container_width=True):
                if (user=="admin" and pwd=="admin123") or (user=="officer" and pwd=="1234"):
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid credentials")

# -----------------------------------------------------------
# 8. DASHBOARD
# -----------------------------------------------------------
def dashboard():
    st.sidebar.title("🛡️ Menu")
    conf_threshold = st.sidebar.slider("Confidence", 0.0, 1.0, 0.45)
    enable_email = st.sidebar.checkbox("📧 Email Alerts", False)
    enable_audio = st.sidebar.checkbox("🔊 Audio Alarm", True)
    
    page = st.sidebar.radio("Navigate", ["🖼️ Image", "🎬 Video", "📊 Analytics", "📸 Live Camera"])
    
    if st.sidebar.button("Logout"):
        st.session_state.authenticated = False
        st.rerun()

    # --- PAGE 1: IMAGE ---
    if page == "🖼️ Image":
        st.header("🖼️ Image Detection")
        up_img = st.file_uploader("Upload Image", type=['jpg','png','jpeg'])
        if up_img:
            img = Image.open(up_img)
            col1, col2 = st.columns(2)
            with col1: st.image(img, "Original", use_container_width=True)
            if st.button("Analyze"):
                frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                res_img, count, conf = process_frame(frame_bgr, conf_threshold)
                st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), "Result", use_container_width=True)
                
                if count > 0:
                    st.error(f"🚨 {count} Violations Found!")
                    log_to_db(count, conf)
                    # Email Logic for Image
                    if enable_email:
                        st.toast("Sending Email...", icon="⏳")
                        send_email_thread(res_img, count)
                        st.toast("Email Sent!", icon="✅")
                else:
                    st.success("✅ Safe: Everyone has a helmet.")

    # --- PAGE 2: VIDEO ---
    elif page == "🎬 Video":
        st.header("🎬 Video Detection")
        up_vid = st.file_uploader("Upload Video", type=['mp4','avi'])
        if up_vid:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(up_vid.read())
            cap = cv2.VideoCapture(tfile.name)
            
            # Layout: Video Frame first, then Status Message
            stframe = st.empty()
            status_placeholder = st.empty() 
            
            stop = st.button("Stop")
            last_email = 0  # Timer initialize kiya video ke liye
            
            while cap.isOpened() and not stop:
                ret, frame = cap.read()
                if not ret: break
                
                # Process
                res_img, count, conf = process_frame(frame, conf_threshold)
                
                # Update Video
                stframe.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                
                # Update Status Message & Email Logic
                if count > 0:
                    status_placeholder.error(f"🚨 VIOLATION DETECTED: {count} person(s) without helmet!")
                    
                    # --- EMAIL LOGIC ADDED HERE ---
                    if enable_email and (time.time() - last_email > 15):
                        threading.Thread(target=send_email_thread, args=(res_img, count)).start()
                        last_email = time.time()
                        log_to_db(count, conf)
                        st.toast("📧 Alert Sent for Video Violation!", icon="🚨")
                else:
                    status_placeholder.success("✅ SAFE: Helmet Compliance Verified")
                    
            cap.release()

    # --- PAGE 3: ANALYTICS ---
    elif page == "📊 Analytics":
        st.header("📊 Logs")
        df = load_logs()
        st.dataframe(df, use_container_width=True)
        if not df.empty:
            st.download_button("Download PDF", generate_pdf(df), "report.pdf")

    # --- PAGE 4: LIVE CAMERA ---
    elif page == "📸 Live Camera":
        st.header("📸 Live Camera")
        col1, col2 = st.columns(2)
        with col1: 
            if st.button("Start Camera", use_container_width=True): st.session_state.camera_running = True; st.rerun()
        with col2: 
            if st.button("Stop Camera", use_container_width=True): st.session_state.camera_running = False; st.rerun()
        
        # Layout
        stframe = st.empty()
        status_placeholder = st.empty() 
        last_email = 0
        
        if st.session_state.camera_running:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened(): 
                st.error("Camera not found")
            else:
                while st.session_state.camera_running:
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # Process
                    res_img, count, conf = process_frame(frame, conf_threshold)
                    
                    # ALARM LOGIC
                    if count > 0:
                        if enable_audio: play_alarm()
                        if enable_email and (time.time() - last_email > 15):
                            threading.Thread(target=send_email_thread, args=(res_img, count)).start()
                            last_email = time.time()
                            log_to_db(count, conf)
                            st.toast("📧 Email Sent!", icon="🚨")

                    # Update Video
                    stframe.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    
                    # Update Status Message BELOW Video
                    if count > 0:
                        status_placeholder.error(f"🚨 VIOLATION DETECTED: {count} person(s) without helmet!")
                    else:
                        status_placeholder.success("✅ SAFE: Helmet Compliance Verified")
                        
                cap.release()

# -----------------------------------------------------------
# MAIN EXECUTION
# -----------------------------------------------------------
if not st.session_state.authenticated:
    login_page()
else:
    dashboard()