import streamlit as st
import streamlit.components.v1 as components
import hmac
import cv2
import av
import time
import threading
import numpy as np
import pandas as pd

RTC_CONFIGURATION = {
    "iceServers": [
        {
            "urls": ["stun:stun.relay.metered.ca:80"]
        },
        {
            "urls": ["turn:global.relay.metered.ca:80"],
            "username": st.secrets["e6e651e195be541b03523f0a"],
            "credential": st.secrets["td9bWxYp4xGKnwQI"]
        },
        {
            "urls": ["turn:global.relay.metered.ca:80?transport=tcp"],
            "username": st.secrets["e6e651e195be541b03523f0a"],
            "credential": st.secrets["td9bWxYp4xGKnwQI"]
        },
        {
            "urls": ["turn:global.relay.metered.ca:443"],
            "username": st.secrets["e6e651e195be541b03523f0a"],
            "credential": st.secrets["td9bWxYp4xGKnwQI"]
        },
        {
            "urls": ["turns:global.relay.metered.ca:443?transport=tcp"],
            "username": st.secrets["e6e651e195be541b03523f0a"],
            "credential": st.secrets["td9bWxYp4xGKnwQI"]
        }
    ]
}

from streamlit_webrtc import webrtc_streamer, WebRtcMode

from src.config import MAX_FACE_IMAGES, ATTENDANCE_FILE
from src.face_embedding import FaceEmbedding

from src.database import (
    get_students,
    register_student
)

from src.embedding_database import (
    load_embeddings,
    save_embeddings
)

from src.recognition import predict_student
from src.attendance import process_attendance


# ---------------------------------
# 1. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Face Recognition Attendance",
    page_icon="👤",
    layout="wide"
)


# ---------------------------------
# 2. Secure Login
# ---------------------------------

def login():

    if st.session_state.get("authenticated", False):
        return True

    st.title("🔐 Face Recognition Attendance")
    st.subheader("Admin Login")

    with st.form("login_form"):

        password = st.text_input(
            "Enter Password",
            type="password"
        )

        submitted = st.form_submit_button("Login")

        if submitted:

            correct_password = st.secrets["APP_PASSWORD"]

            if hmac.compare_digest(
                password,
                correct_password
            ):

                st.session_state["authenticated"] = True
                st.rerun()

            else:

                st.error("Incorrect Password!")

    return False


if not login():
    st.stop()


st.title("👤 Face Recognition Attendance System")

st.write(
    "Student Registration and Attendance Monitoring"
)


# ---------------------------------
# 3. Frame Processor
# ---------------------------------

class FaceProcessor:

    def __init__(self, mode, name=None):

        self.mode = mode
        self.name = name

        self.face_system = FaceEmbedding()

        self.lock = threading.Lock()

        self.frame_number = 0
        self.embeddings_list = []

        self.previous_candidate = None
        self.stable_count = 0
        self.attendance_handled_for = None
        self.last_message = ""

        self.saved_embeddings = None
        self.saved_ids = None
        self.student_names = {}

        if self.mode == "recognition":

            embeddings, ids = load_embeddings()

            if embeddings is not None:

                self.saved_embeddings = np.asarray(
                    embeddings,
                    dtype=np.float32
                )

                self.saved_ids = ids.astype(str)

            students_df = get_students()

            self.student_names = dict(
                zip(
                    students_df["ID"].astype(str),
                    students_df["Name"].astype(str)
                )
            )

    # ---------------------------------
    # 4. Process Browser Camera Frames
    # ---------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        with self.lock:

            embeddings, faces = (
                self.face_system.extract_embeddings(image)
            )

            if self.mode == "registration":

                self.process_registration(
                    image,
                    embeddings,
                    faces
                )

            elif self.mode == "recognition":

                self.process_recognition(
                    image,
                    embeddings,
                    faces
                )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    # ---------------------------------
    # 5. Registration Logic
    # ---------------------------------

    def process_registration(self, image, embeddings, faces):

        if faces is not None and len(faces) == 1:

            box = faces[0]

            if box is not None:

                x1, y1, x2, y2 = map(int, box)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                if (
                    len(embeddings) == 1
                    and self.frame_number % 5 == 0
                    and len(self.embeddings_list) < MAX_FACE_IMAGES
                ):

                    self.embeddings_list.append(
                        embeddings[0]
                    )

        elif faces is not None and len(faces) > 1:

            cv2.putText(
                image,
                "Only one person should be visible",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.putText(
            image,
            f"Samples: {len(self.embeddings_list)}/{MAX_FACE_IMAGES}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        self.frame_number += 1

    # ---------------------------------
    # 6. Recognition Logic
    # ---------------------------------

    def process_recognition(self, image, embeddings, faces):

        candidate_id = None
        similarity = 0.0

        if (
            self.saved_embeddings is None
            or self.saved_ids is None
        ):

            cv2.putText(
                image,
                "No registered students found",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            return

        if (
            faces is not None
            and len(faces) == 1
            and len(embeddings) == 1
        ):

            box = faces[0]

            if box is not None:

                x1, y1, x2, y2 = map(int, box)

                candidate_id, similarity = predict_student(
                    embeddings[0],
                    self.saved_embeddings,
                    self.saved_ids
                )

                if candidate_id is not None:

                    student_name = self.student_names.get(
                        candidate_id
                    )

                    if student_name is not None:

                        display_text = (
                            f"{student_name} | Similarity: "
                            f"{similarity:.2f}"
                        )

                        color = (0, 255, 0)

                    else:

                        candidate_id = None
                        display_text = "Unknown Face"
                        color = (0, 0, 255)

                else:

                    display_text = "Unknown Face"
                    color = (0, 0, 255)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    image,
                    display_text,
                    (x1, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        elif faces is not None and len(faces) > 1:

            cv2.putText(
                image,
                "Only one face should be visible",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Stable prediction check

        if candidate_id is not None:

            if candidate_id == self.previous_candidate:

                self.stable_count += 1

            else:

                self.previous_candidate = candidate_id
                self.stable_count = 1
                self.last_message = ""

            # Attendance after 5 stable frames

            if (
                self.stable_count >= 5
                and candidate_id != self.attendance_handled_for
            ):

                result = process_attendance(candidate_id)

                self.last_message = result or "Attendance Error"

                self.attendance_handled_for = candidate_id

        else:

            self.previous_candidate = None
            self.stable_count = 0
            self.attendance_handled_for = None
            self.last_message = ""

        if self.last_message:

            cv2.putText(
                image,
                self.last_message,
                (20, image.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )


# ---------------------------------
# 7. Select Application Mode
# ---------------------------------

mode = st.sidebar.radio(
    "Select Option",
    [
        "Home",
        "Register Student",
        "Mark Attendance",
        "View Attendance"
    ]
)


# ---------------------------------
# 8. Home Page
# ---------------------------------

if mode == "Home":

    st.subheader("Welcome!")

    st.info(
        "Use the sidebar to register students "
        "or mark attendance."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Registered Students",
            len(get_students())
        )

    with col2:

        st.metric(
            "Registration Samples",
            MAX_FACE_IMAGES
        )


# ---------------------------------
# 9. Student Registration
# ---------------------------------

elif mode == "Register Student":

    st.subheader("Register New Student")

    name = st.text_input("Enter Student Name")

    if name:

        students_df = get_students()

        existing_names = (
            students_df["Name"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if name.strip().lower() in existing_names.values:

            st.error("Student is already registered.")

        else:

            if st.button("Start Registration"):

                st.session_state.registration_processor = (
                    FaceProcessor(
                        mode="registration",
                        name=name.strip()
                    )
                )

                st.success(
                    "Registration camera is ready. "
                    "Start the camera below."
                )

    processor = st.session_state.get(
        "registration_processor"
    )

    if processor is not None:

        ctx = webrtc_streamer(
            key="registration",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: processor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            rtc_configuration=RTC_CONFIGURATION,
            async_processing=True
        )

        with processor.lock:

            samples = len(processor.embeddings_list)

        st.progress(
            min(samples / MAX_FACE_IMAGES, 1.0)
        )

        st.write(
            f"Collected Samples: {samples}/{MAX_FACE_IMAGES}"
        )

        if samples >= MAX_FACE_IMAGES:

            st.success("All 30 face samples collected!")

            if st.button("Save Student Registration"):

                try:

                    with processor.lock:

                        embeddings_to_save = list(
                            processor.embeddings_list
                        )

                    student_id = register_student(
                        processor.name
                    )

                    save_embeddings(
                        student_id,
                        embeddings_to_save
                    )

                    st.success(
                        f"Student Registered Successfully! "
                        f"Student ID: {student_id}"
                    )

                    del st.session_state.registration_processor

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Registration Error: {error}"
                    )

        elif ctx.state.playing:

            st.info(
                "Look at the camera and move your face "
                "slightly for different samples."
            )

        if st.button("Reset Registration"):

            if "registration_processor" in st.session_state:

                del st.session_state.registration_processor

            st.rerun()


# ---------------------------------
# 10. Mark Attendance
# ---------------------------------

elif mode == "Mark Attendance":

    st.subheader("Face Recognition Attendance")

    if st.button("Start Face Recognition"):

        embeddings, ids = load_embeddings()

        if embeddings is None:

            st.error(
                "No registered face embeddings found. "
                "Please register students first."
            )

        else:

            st.session_state.recognition_processor = (
                FaceProcessor(
                    mode="recognition"
                )
            )

    processor = st.session_state.get(
        "recognition_processor"
    )

    if processor is not None:

        ctx = webrtc_streamer(
            key="recognition",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: processor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
           rtc_configuration=RTC_CONFIGURATION,
            async_processing=True
        )

        if ctx.state.playing:

            st.success(
                "Face Recognition Started!"
            )

        if st.button("Stop Recognition"):

            del st.session_state.recognition_processor

            st.rerun()


# ---------------------------------
# 11. View Attendance
# ---------------------------------

elif mode == "View Attendance":

    st.subheader("Attendance Records")

    if ATTENDANCE_FILE.exists():

        attendance_df = pd.read_csv(
            ATTENDANCE_FILE
        )

        if not attendance_df.empty:

            st.dataframe(
                attendance_df,
                use_container_width=True
            )

            csv_data = attendance_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Attendance CSV",
                data=csv_data,
                file_name="attendance.csv",
                mime="text/csv"
            )

        else:

            st.info("No attendance records available.")

    else:

        st.info("Attendance file not found.")