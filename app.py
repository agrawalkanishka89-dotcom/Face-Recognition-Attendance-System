import streamlit as st
import cv2
import av
import threading
import numpy as np
import pandas as pd
import re

from streamlit_webrtc import webrtc_streamer, WebRtcMode

from src.config import MAX_FACE_IMAGES
from src.face_embedding import FaceEmbedding

from src.database import (
    get_students,
    register_person,
    bulk_register_people,
    get_attendance,
    get_attendance_session,
    start_attendance_session,
    close_attendance_session
)

from src.embedding_database import (
    load_embeddings,
    save_embeddings,
    find_duplicate_face
)

from src.recognition import predict_student
from src.attendance import process_attendance

from src.auth import (
    authenticate_user,
    create_organization,
    get_organizations,
    update_organization_status,
    create_organization_admin
)

from src.supabase_client import get_supabase_client


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Face Recognition Attendance",
    page_icon="👤",
    layout="wide"
)


# =====================================================
# 2. WEBRTC CONFIGURATION
# =====================================================

def get_rtc_configuration():

    ice_servers = [
        {
            "urls": ["stun:stun.relay.metered.ca:80"]
        }
    ]

    for number, url in [
        (1, "turn:global.relay.metered.ca:80"),
        (2, "turn:global.relay.metered.ca:80?transport=tcp"),
        (3, "turn:global.relay.metered.ca:443"),
        (4, "turns:global.relay.metered.ca:443?transport=tcp")
    ]:

        username = st.secrets.get(
            f"TURN_USERNAME_{number}"
        )

        password = st.secrets.get(
            f"TURN_PASSWORD_{number}"
        )

        if username and password:

            ice_servers.append({
                "urls": [url],
                "username": username,
                "credential": password
            })

    return {
        "iceServers": ice_servers
    }


RTC_CONFIGURATION = get_rtc_configuration()


# =====================================================
# 3. AUTHENTICATION
# =====================================================

def show_login():

    if st.session_state.get("authenticated", False):
        return True

    st.title("🔐 Face Recognition Attendance")
    st.subheader("Admin Login")

    with st.form("login_form"):

        email = st.text_input("Email Address")

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Login",
            type="primary"
        )

        if submitted:

            if not email.strip() or not password:

                st.error(
                    "Please enter both email and password."
                )

            else:

                try:

                    user_info = authenticate_user(
                        email.strip(),
                        password
                    )

                    st.session_state["authenticated"] = True
                    st.session_state["user_id"] = user_info["user_id"]
                    st.session_state["email"] = user_info["email"]
                    st.session_state["role"] = user_info["role"]

                    if user_info["role"] == "super_admin":

                        st.session_state.pop(
                            "organization_id",
                            None
                        )

                        st.session_state.pop(
                            "organization_name",
                            None
                        )

                    else:

                        st.session_state["organization_id"] = (
                            user_info["organization_id"]
                        )

                        st.session_state["organization_name"] = (
                            user_info.get(
                                "organization_name",
                                "Organization"
                            )
                        )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Login failed: {error}"
                    )

    return False


if not show_login():
    st.stop()


# =====================================================
# 4. COMMON HELPERS
# =====================================================

def get_current_organization_type():

    supabase = get_supabase_client()

    organization_id = st.session_state.get(
        "organization_id"
    )

    response = (
        supabase.table("organizations")
        .select("organization_type")
        .eq("id", organization_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        return "college"

    return (
        response.data[0].get("organization_type")
        or "college"
    ).strip().lower()


def get_current_organization_id():

    return st.session_state.get(
        "organization_id"
    )


def get_session_data():

    result = get_attendance_session()

    if isinstance(result, dict):
        return result

    if isinstance(result, list) and result:
        return result[0]

    if hasattr(result, "data"):

        data = result.data

        if isinstance(data, list) and data:
            return data[0]

        if isinstance(data, dict):
            return data

    return None


def get_student_id_column(df):

    for column in ["ID", "id", "student_id"]:
        if column in df.columns:
            return column

    raise ValueError(
        "Student ID column was not found."
    )


def get_student_name_column(df):

    for column in ["Name", "name"]:
        if column in df.columns:
            return column

    raise ValueError(
        "Student Name column was not found."
    )


def get_registered_face_ids():

    supabase = get_supabase_client()

    organization_id = get_current_organization_id()

    response = (
        supabase.table("face_embeddings")
        .select("student_id")
        .eq("organization_id", organization_id)
        .execute()
    )

    return {
        str(row["student_id"])
        for row in (response.data or [])
    }


def normalize_column_name(column):

    column = str(column).strip().lower()

    column = re.sub(
        r"[\s\-]+",
        "_",
        column
    )

    column = re.sub(
        r"[^a-z0-9_]",
        "",
        column
    )

    return column


def prepare_bulk_records(dataframe, organization_type):

    dataframe = dataframe.copy()

    dataframe.columns = [
        normalize_column_name(column)
        for column in dataframe.columns
    ]

    aliases = {
        "student_name": "name",
        "employee_name": "name",
        "full_name": "name",
        "person_name": "name",
        "enrollment_number": "person_code",
        "enrollment_no": "person_code",
        "student_id": "person_code",
        "employee_id": "person_code",
        "id": "person_code",
        "class": "class_name",
        "department_name": "department"
    }

    dataframe = dataframe.rename(
        columns=aliases
    )

    if "name" not in dataframe.columns:

        raise ValueError(
            "Excel/CSV file must contain a Name column."
        )

    valid_columns = [
        "name",
        "person_code",
        "class_name",
        "section",
        "course",
        "branch",
        "semester",
        "department",
        "designation",
        "team",
        "batch"
    ]

    if organization_type in (
        "office",
        "company",
        "office/company"
    ):

        person_type = "employee"

    else:

        person_type = "student"

    records = []

    for _, row in dataframe.iterrows():

        name = row.get("name")

        if pd.isna(name) or not str(name).strip():
            continue

        record = {
            "name": str(name).strip(),
            "person_type": person_type
        }

        for column in valid_columns:

            if column in ["name"]:
                continue

            if column in dataframe.columns:

                value = row.get(column)

                if pd.isna(value):
                    value = None

                elif isinstance(value, float) and value.is_integer():
                    value = str(int(value))

                elif value is not None:
                    value = str(value).strip()

                record[column] = value or None

        records.append(record)

    return records


# =====================================================
# 5. SUPER ADMIN DASHBOARD
# =====================================================

def show_super_admin_dashboard():

    st.title("👑 Super Admin Dashboard")

    st.write(
        "Manage all organizations from one place."
    )

    st.info(
        "Super Admin can create organizations, "
        "manage their status and create organization admin accounts."
    )

    tab1, tab2, tab3 = st.tabs([
        "Add Organization",
        "Manage Organizations",
        "Create Organization Admin"
    ])

    # -------------------------------------------------
    # ADD ORGANIZATION
    # -------------------------------------------------

    with tab1:

        st.subheader("Create New Organization")

        with st.form("create_organization_form"):

            organization_name = st.text_input(
                "Organization Name"
            )

            organization_type = st.selectbox(
                "Organization Type",
                [
                    "College",
                    "School",
                    "Office",
                    "Coaching"
                ]
            )

            submitted = st.form_submit_button(
                "Create Organization",
                type="primary"
            )

            if submitted:

                if not organization_name.strip():

                    st.error(
                        "Please enter organization name."
                    )

                else:

                    try:

                        create_organization(
                            organization_name.strip(),
                            organization_type.lower()
                        )

                        st.success(
                            "Organization created successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Organization creation failed: {error}"
                        )

    # -------------------------------------------------
    # MANAGE ORGANIZATIONS
    # -------------------------------------------------

    with tab2:

        st.subheader("All Organizations")

        try:

            organizations = get_organizations()

            if organizations:

                org_df = pd.DataFrame(
                    organizations
                )

                st.dataframe(
                    org_df,
                    use_container_width=True
                )

                st.divider()

                org_lookup = {
                    f"{item['organization_name']} ({item['organization_type']})": item
                    for item in organizations
                }

                selected_label = st.selectbox(
                    "Select Organization",
                    list(org_lookup.keys()),
                    key="manage_org_select"
                )

                selected_org = org_lookup[
                    selected_label
                ]

                current_status = selected_org.get(
                    "status",
                    "active"
                )

                st.write(
                    f"Current Status: **{current_status}**"
                )

                if current_status == "active":

                    if st.button(
                        "Deactivate Organization"
                    ):

                        update_organization_status(
                            selected_org["id"],
                            "inactive"
                        )

                        st.success(
                            "Organization deactivated."
                        )

                        st.rerun()

                else:

                    if st.button(
                        "Activate Organization"
                    ):

                        update_organization_status(
                            selected_org["id"],
                            "active"
                        )

                        st.success(
                            "Organization activated."
                        )

                        st.rerun()

            else:

                st.info(
                    "No organizations found. Create your first organization."
                )

        except Exception as error:

            st.error(
                f"Could not load organizations: {error}"
            )

    # -------------------------------------------------
    # CREATE ORGANIZATION ADMIN
    # -------------------------------------------------

    with tab3:

        st.subheader(
            "Create Organization Admin Account"
        )

        try:

            organizations = get_organizations()

            active_organizations = [
                item
                for item in organizations
                if item.get("status") == "active"
            ]

            if not active_organizations:

                st.warning(
                    "Create and activate an organization first."
                )

            else:

                org_lookup = {
                    item["organization_name"]: item["id"]
                    for item in active_organizations
                }

                with st.form("create_org_admin_form"):

                    selected_org_name = st.selectbox(
                        "Select Organization",
                        list(org_lookup.keys())
                    )

                    admin_email = st.text_input(
                        "Admin Email"
                    )

                    admin_password = st.text_input(
                        "Temporary Password",
                        type="password"
                    )

                    submitted = st.form_submit_button(
                        "Create Admin Account",
                        type="primary"
                    )

                    if submitted:

                        if not admin_email.strip() or not admin_password:

                            st.error(
                                "Enter email and password."
                            )

                        elif len(admin_password) < 8:

                            st.error(
                                "Password must contain at least 8 characters."
                            )

                        else:

                            try:

                                create_organization_admin(
                                    org_lookup[selected_org_name],
                                    admin_email.strip(),
                                    admin_password
                                )

                                st.success(
                                    "Organization admin created successfully!"
                                )

                                st.info(
                                    "Share the login credentials securely "
                                    "with the organization admin."
                                )

                            except Exception as error:

                                st.error(
                                    f"Admin creation failed: {error}"
                                )

        except Exception as error:

            st.error(
                f"Could not load organizations: {error}"
            )

    st.divider()

    # -------------------------------------------------
    # SELECT ORGANIZATION TO MANAGE
    # -------------------------------------------------

    st.subheader("Manage an Organization")

    try:

        organizations = get_organizations()

        active_organizations = [
            item
            for item in organizations
            if item.get("status") == "active"
        ]

        if active_organizations:

            org_lookup = {
                item["organization_name"]: item
                for item in active_organizations
            }

            selected_name = st.selectbox(
                "Choose organization to open",
                list(org_lookup.keys()),
                key="open_org_select"
            )

            if st.button(
                "Open Organization Dashboard",
                type="primary"
            ):

                selected_org = org_lookup[
                    selected_name
                ]

                st.session_state["organization_id"] = (
                    selected_org["id"]
                )

                st.session_state["organization_name"] = (
                    selected_org["organization_name"]
                )

                st.rerun()

        else:

            st.info(
                "No active organization is available."
            )

    except Exception as error:

        st.error(str(error))


# =====================================================
# 6. SUPER ADMIN ROUTING
# =====================================================

if st.session_state.get("role") == "super_admin":

    st.sidebar.title("Super Admin")

    st.sidebar.caption(
        st.session_state.get("email", "")
    )

    if st.sidebar.button("Logout", key="super_admin_logout"):

        st.session_state.clear()
        st.rerun()

    if st.session_state.get("organization_id"):

        st.sidebar.success(
            "Managing: "
            + st.session_state.get(
                "organization_name",
                ""
            )
        )

        if st.sidebar.button(
            "Back to Super Admin Dashboard"
        ):

            st.session_state.pop(
                "organization_id",
                None
            )

            st.session_state.pop(
                "organization_name",
                None
            )

            st.rerun()

    else:

        show_super_admin_dashboard()
        st.stop()


# =====================================================
# 7. ORGANIZATION VALIDATION
# =====================================================

if st.session_state.get("role") not in (
    "admin",
    "organization_admin",
    "super_admin"
):

    st.error(
        "This account does not have an authorized admin role."
    )

    st.stop()


if not get_current_organization_id():

    st.error(
        "No organization is selected for this account."
    )

    st.stop()


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("Attendance Dashboard")

st.sidebar.caption(
    f"Signed in: {st.session_state.get('email', '')}"
)

st.sidebar.caption(
    f"Role: {st.session_state.get('role', '')}"
)

st.sidebar.caption(
    f"Organization: {st.session_state.get('organization_name', '')}"
)

if st.sidebar.button("Logout", key="organization_admin_logout"):

    st.session_state.clear()
    st.rerun()


mode = st.sidebar.radio(
    "Select Option",
    [
        "Home",
        "Manual Registration",
        "Bulk Registration",
        "Face Registration",
        "Mark Attendance",
        "View Attendance"
    ]
)


st.title("👤 Face Recognition Attendance System")


# =====================================================
# 9. FACE PROCESSOR
# =====================================================

class FaceProcessor:

    def __init__(self, mode, organization_id=None):
        self.mode = mode
        self.organization_id = organization_id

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

            if not students_df.empty:

                id_column = get_student_id_column(
                    students_df
                )

                name_column = get_student_name_column(
                    students_df
                )

                self.student_names = dict(
                    zip(
                        students_df[id_column].astype(str),
                        students_df[name_column].astype(str)
                    )
                )

    # -------------------------------------------------
    # RECEIVE FRAME
    # -------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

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

    # -------------------------------------------------
    # FACE REGISTRATION
    # -------------------------------------------------

    def process_registration(
        self,
        image,
        embeddings,
        faces
    ):

        if faces is not None and len(faces) == 1:

            box = faces[0]

            if box is not None:

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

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

    # -------------------------------------------------
    # FACE RECOGNITION
    # -------------------------------------------------

    def process_recognition(
        self,
        image,
        embeddings,
        faces
    ):

        candidate_id = None
        similarity = 0.0

        if (
            self.saved_embeddings is None
            or self.saved_ids is None
        ):

            cv2.putText(
                image,
                "No registered faces found",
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

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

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
                            f"{student_name} | "
                            f"Similarity: {similarity:.2f}"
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

        # Stable prediction

        if candidate_id is not None:

            if candidate_id == self.previous_candidate:

                self.stable_count += 1

            else:

                self.previous_candidate = candidate_id

                self.stable_count = 1

                self.last_message = ""

            if (
                self.stable_count >= 5
                and candidate_id != self.attendance_handled_for
            ):

                result = process_attendance(
    candidate_id,
    self.organization_id
)

                self.last_message = (
                    result or "Attendance Error"
                )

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


# =====================================================
# 10. HOME
# =====================================================

if mode == "Home":

    st.subheader("Welcome!")

    st.info(
        "Manage registrations, face enrollment "
        "and attendance from the sidebar."
    )

    students_df = get_students()

    total_students = len(students_df)

    try:

        attendance_df = get_attendance()

        today = pd.Timestamp.now(
            tz="Asia/Kolkata"
        ).date()

        if not attendance_df.empty:

            attendance_df["attendance_date"] = pd.to_datetime(
                attendance_df["attendance_date"]
            ).dt.date

            today_df = attendance_df[
                attendance_df["attendance_date"] == today
            ]

            present_count = len(
                today_df[
                    today_df["status"].str.lower() == "present"
                ]
            )

        else:

            present_count = 0

    except Exception:

        present_count = 0

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Registered People",
        total_students
    )

    col2.metric(
        "Present Today",
        present_count
    )

    col3.metric(
        "Face Samples Required",
        MAX_FACE_IMAGES
    )

    st.divider()

    st.subheader("Registration Workflow")

    st.write(
        "1. Add a person manually or import an Excel/CSV file."
    )

    st.write(
        "2. Open Face Registration and enroll that person's face."
    )

    st.write(
        "3. Start an attendance session before face recognition."
    )

    st.write(
        "4. Close the session to mark remaining registered people Absent."
    )


# =====================================================
# 11. MANUAL REGISTRATION
# =====================================================

elif mode == "Manual Registration":

    organization_type = get_current_organization_type()

    st.subheader("➕ Manual Person Registration")

    st.info(
        "First add the person's details. "
        "Face registration will be done separately."
    )

    person_type = "student"

    extra_fields = {}

    with st.form("manual_registration_form"):

        name = st.text_input(
            "Person Name"
        )

        if organization_type == "college":

            st.caption("College Details")

            person_code = st.text_input(
                "Enrollment Number"
            )

            course = st.text_input("Course")
            branch = st.text_input("Branch")
            semester = st.text_input("Semester")

            person_type = "student"

            extra_fields = {
                "course": course.strip() or None,
                "branch": branch.strip() or None,
                "semester": semester.strip() or None
            }

        elif organization_type == "school":

            st.caption("School Details")

            person_code = st.text_input(
                "Student ID"
            )

            class_name = st.text_input("Class")
            section = st.text_input("Section")

            person_type = "student"

            extra_fields = {
                "class_name": class_name.strip() or None,
                "section": section.strip() or None
            }

        elif organization_type in (
            "office",
            "company",
            "office/company"
        ):

            st.caption("Employee Details")

            person_code = st.text_input(
                "Employee ID"
            )

            department = st.text_input("Department")
            designation = st.text_input("Designation")
            team = st.text_input("Team")

            person_type = "employee"

            extra_fields = {
                "department": department.strip() or None,
                "designation": designation.strip() or None,
                "team": team.strip() or None
            }

        elif organization_type in (
            "coaching",
            "coaching institute"
        ):

            st.caption("Coaching Details")

            person_code = st.text_input(
                "Student ID"
            )

            batch = st.text_input("Batch")
            course = st.text_input("Course")

            person_type = "student"

            extra_fields = {
                "batch": batch.strip() or None,
                "course": course.strip() or None
            }

        else:

            person_code = st.text_input(
                "Person ID"
            )

        submitted = st.form_submit_button(
            "Save Person Details",
            type="primary"
        )

        if submitted:

            if not name.strip():

                st.error(
                    "Please enter the person's name."
                )

            else:

                try:

                    person_id = register_person(
                        name=name.strip(),
                        person_type=person_type,
                        person_code=person_code.strip() or None,
                        **extra_fields
                    )

                    st.success(
                        f"Person registered successfully! "
                        f"Person ID: {person_id}"
                    )

                    st.info(
                        "Now open Face Registration "
                        "to register this person's face."
                    )

                except Exception as error:

                    st.error(
                        f"Registration Error: {error}"
                    )


# =====================================================
# 12. BULK REGISTRATION
# =====================================================


elif mode == "Bulk Registration":

    st.subheader("📂 Excel / CSV Bulk Registration")

    st.info(
        "Upload an Excel or CSV file to register multiple people. "
        "Face registration will remain a separate step."
    )

    uploaded_file = st.file_uploader(
        "Upload Excel or CSV File",
        type=["xlsx", "xls", "csv"],
        key="bulk_registration_uploader"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                uploaded_df = pd.read_csv(uploaded_file)

            else:

                uploaded_df = pd.read_excel(uploaded_file)

            st.subheader("File Preview")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            organization_type = get_current_organization_type()

            records = prepare_bulk_records(
                uploaded_df,
                organization_type
            )

            st.write(
                f"Valid records found: **{len(records)}**"
            )

            if not records:

                st.warning(
                    "No valid records found in this file."
                )

            else:

                if st.button(
                    "Import People",
                    type="primary",
                    key="bulk_import_button"
                ):

                    try:

                        result = bulk_register_people(records)

                        st.success(
                            "Bulk import process completed."
                        )

                        if isinstance(result, dict):

                            success_count = result.get(
                                "success_count", 0
                            )

                            failed_count = result.get(
                                "failed_count", 0
                            )

                            failures = result.get(
                                "failed", []
                            )

                            col1, col2 = st.columns(2)

                            with col1:

                                st.metric(
                                    "Successfully Imported",
                                    success_count
                                )

                            with col2:

                                st.metric(
                                    "Failed Records",
                                    failed_count
                                )

                            if failures:

                                st.subheader(
                                    "Failed Records"
                                )

                                st.dataframe(
                                    pd.DataFrame(failures),
                                    use_container_width=True
                                )

                        else:

                            st.write(result)

                        st.info(
                            "Imported people do not automatically become Present. "
                            "Enroll their faces separately."
                        )

                    except Exception as error:

                        st.error(
                            f"Bulk Import Error: {error}"
                        )

        except Exception as error:

            st.error(
                f"Could not read file: {error}"
            )

# =====================================================
# 13. FACE REGISTRATION
# =====================================================

elif mode == "Face Registration":

    st.subheader("📸 Face Registration")

    students_df = get_students()

    if students_df.empty:

        st.warning(
            "No people registered yet. "
            "Please use Manual Registration or Bulk Registration first."
        )

    else:

        try:

            id_column = get_student_id_column(
                students_df
            )

            name_column = get_student_name_column(
                students_df
            )

            registered_face_ids = get_registered_face_ids()

            students_df["_id_string"] = (
                students_df[id_column].astype(str)
            )

            pending_df = students_df[
                ~students_df["_id_string"].isin(
                    registered_face_ids
                )
            ]

            if pending_df.empty:

                st.success(
                    "All registered people already have face embeddings."
                )

            else:

                st.write(
                    "Select a person whose face is not registered yet."
                )

                person_lookup = {}

                for _, row in pending_df.iterrows():

                    label = (
                        f"{row[name_column]} "
                        f"(ID: {row[id_column]})"
                    )

                    person_lookup[label] = row[id_column]

                selected_person = st.selectbox(
                    "Select Person",
                    list(person_lookup.keys())
                )

                selected_person_id = person_lookup[
                    selected_person
                ]

                st.info(
                    f"Selected Person ID: {selected_person_id}"
                )

                if st.button(
                    "Start Face Registration",
                    type="primary"
                ):

                    st.session_state.face_registration_processor = (
                        FaceProcessor(
                            mode="registration"
                        )
                    )

                    st.session_state.face_registration_person_id = (
                        selected_person_id
                    )

                    st.rerun()

        except Exception as error:

            st.error(
                f"Could not load people: {error}"
            )

    processor = st.session_state.get(
        "face_registration_processor"
    )

    if processor is not None:

        person_id = st.session_state.get(
            "face_registration_person_id"
        )

        st.divider()

        st.write(
            f"Face enrollment for Person ID: {person_id}"
        )

        ctx = webrtc_streamer(
            key="face_registration",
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

            samples = len(
                processor.embeddings_list
            )

        st.progress(
            min(samples / MAX_FACE_IMAGES, 1.0)
        )

        st.write(
            f"Collected Samples: {samples}/{MAX_FACE_IMAGES}"
        )

        if samples >= MAX_FACE_IMAGES:

            st.success(
                "All face samples collected!"
            )

            if st.button(
                "Save Face Registration",
                type="primary"
            ):

                try:

                    with processor.lock:

                        embeddings_to_save = list(
                            processor.embeddings_list
                        )

                    duplicate = find_duplicate_face(
                        embeddings_to_save
                    )

                    if duplicate is not None:

                        st.error(
                            "This face is already registered!"
                        )

                        st.warning(
                            f"Existing Person: {duplicate['name']}"
                        )

                        st.info(
                            f"Matching Samples: "
                            f"{duplicate['matched_samples']}/"
                            f"{duplicate['total_samples']}"
                        )

                        st.write(
                            f"Average Similarity: "
                            f"{duplicate['average_similarity']:.2f}"
                        )

                    else:

                        save_embeddings(
                            person_id,
                            embeddings_to_save
                        )

                        st.success(
                            "Face registered successfully!"
                        )

                        st.session_state.pop(
                            "face_registration_processor",
                            None
                        )

                        st.session_state.pop(
                            "face_registration_person_id",
                            None
                        )

                        st.rerun()

                except Exception as error:

                    st.error(
                        f"Face Registration Error: {error}"
                    )

        elif ctx.state.playing:

            st.info(
                "Look at the camera and move your face slightly "
                "to collect different samples."
            )

        if st.button(
            "Reset Face Registration"
        ):

            st.session_state.pop(
                "face_registration_processor",
                None
            )

            st.session_state.pop(
                "face_registration_person_id",
                None
            )

            st.rerun()


# =====================================================
# 14. MARK ATTENDANCE
# =====================================================

elif mode == "Mark Attendance":

    st.subheader("📅 Attendance Management")

    session = get_session_data()

    if session:

        session_status = session.get(
            "status",
            "unknown"
        )

        st.write(
            f"Attendance Session Status: **{session_status.upper()}**"
        )

    else:

        session_status = "not_started"

        st.info(
            "Today's attendance session has not been started."
        )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "▶ Start Attendance Session",
            type="primary",
            disabled=(session_status == "open")
        ):

            try:

                start_attendance_session()

                st.success(
                    "Attendance session started successfully!"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not start session: {error}"
                )

    with col2:

        if st.button(
            "⏹ Close Attendance Session",
            disabled=(session_status != "open")
        ):

            try:

                close_attendance_session()

                st.success(
                    "Attendance session closed. "
                    "Remaining registered people have been marked Absent."
                )

                st.session_state.pop(
                    "recognition_processor",
                    None
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not close session: {error}"
                )

    st.divider()

    st.subheader("Face Recognition")

    if session_status != "open":

        st.warning(
            "Start the attendance session before starting face recognition."
        )

    else:

        if st.button(
            "Start Face Recognition",
            type="primary"
        ):

            embeddings, ids = load_embeddings()

            if embeddings is None:

                st.error(
                    "No registered face embeddings found. "
                    "Please complete Face Registration first."
                )

            else:

                st.session_state.recognition_processor = (
    FaceProcessor(
        mode="recognition",
        organization_id=get_current_organization_id()
    )
)

                st.rerun()

    processor = st.session_state.get(
        "recognition_processor"
    )

    if processor is not None:

        if session_status == "open":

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
                    "Face Recognition is running."
                )

            if st.button(
                "Stop Recognition"
            ):

                st.session_state.pop(
                    "recognition_processor",
                    None
                )

                st.rerun()

        else:

            st.warning(
                "The attendance session is not open. "
                "Stop recognition before continuing."
            )

            if st.button(
                "Remove Recognition Processor"
            ):

                st.session_state.pop(
                    "recognition_processor",
                    None
                )

                st.rerun()


# =====================================================
# 15. VIEW ATTENDANCE / REPORTS
# =====================================================

elif mode == "View Attendance":

    st.subheader("📊 Attendance Reports")

    attendance_df = get_attendance()


    students_df = get_students()

    if attendance_df.empty:

        st.info(
            "No attendance records available."
        )

    else:

        attendance_df = attendance_df.copy()

        attendance_df = attendance_df.rename(columns={
    "ID": "student_id",
    "Name": "name",
    "Date": "attendance_date",
    "Time": "attendance_time",
    "Status": "status"
})

        attendance_df["attendance_date"] = pd.to_datetime(
            attendance_df["attendance_date"]
        ).dt.date

        st.subheader("Filters")

        col1, col2 = st.columns(2)

        with col1:

            selected_date = st.date_input(
                "Select Attendance Date",
                value=pd.Timestamp.now(
                    tz="Asia/Kolkata"
                ).date()
            )

        with col2:

            status_options = [
                "All",
                "Present",
                "Absent"
            ]

            selected_status = st.selectbox(
                "Attendance Status",
                status_options
            )

        filtered_df = attendance_df[
            attendance_df["attendance_date"] == selected_date
        ]

        if selected_status != "All":

            filtered_df = filtered_df[
                filtered_df["status"].str.lower()
                == selected_status.lower()
            ]

        total_people = len(students_df)

        today_records = attendance_df[
            attendance_df["attendance_date"] == selected_date
        ]

        present_count = len(
            today_records[
                today_records["status"].str.lower() == "present"
            ]
        )

        absent_count = len(
            today_records[
                today_records["status"].str.lower() == "absent"
            ]
        )

        percentage = (
            present_count / total_people * 100
            if total_people > 0
            else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Registered",
            total_people
        )

        col2.metric(
            "Present",
            present_count
        )

        col3.metric(
            "Absent",
            absent_count
        )

        col4.metric(
            "Attendance Percentage",
            f"{percentage:.2f}%"
        )

        st.divider()

        st.subheader("Attendance Records")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Attendance CSV",
            data=csv_data,
            file_name=f"attendance_{selected_date}.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Organization-wise Details")

        if not students_df.empty:

            detail_columns = [
                column
                for column in [
                    "Name",
                    "person_type",
                    "person_code",
                    "class_name",
                    "section",
                    "course",
                    "branch",
                    "semester",
                    "department",
                    "designation",
                    "team",
                    "batch"
                ]
                if column in students_df.columns
            ]

            st.dataframe(
                students_df[detail_columns],
                use_container_width=True
            )