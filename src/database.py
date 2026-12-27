import streamlit as st
import pandas as pd

from datetime import datetime
from zoneinfo import ZoneInfo

from src.supabase_client import get_supabase_client


TIMEZONE = ZoneInfo("Asia/Kolkata")


# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

def get_db():
    return get_supabase_client()


def get_organization_id():

    organization_id = st.session_state.get("organization_id")

    if not organization_id:
        raise PermissionError(
            "No organization assigned to the logged-in user."
        )

    return organization_id


def get_current_datetime():

    return datetime.now(TIMEZONE)


def get_today():

    return get_current_datetime().date().isoformat()


# ==========================================
# 2. GET REGISTERED PEOPLE
# ==========================================

def get_students():

    supabase = get_db()
    organization_id = get_organization_id()

    response = (
        supabase.table("students")
        .select("*")
        .eq("organization_id", organization_id)
        .order("id")
        .execute()
    )

    students_df = pd.DataFrame(response.data or [])

    if students_df.empty:

        return pd.DataFrame(
            columns=["ID", "Name"]
        )

    students_df = students_df.rename(
        columns={
            "id": "ID",
            "name": "Name"
        }
    )

    return students_df


# ==========================================
# 3. MANUAL PERSON REGISTRATION
# ==========================================

def register_person(
    name,
    person_type,
    person_code=None,
    class_name=None,
    section=None,
    course=None,
    branch=None,
    semester=None,
    department=None,
    designation=None,
    team=None,
    batch=None
):

    def clean(value):
        if value is None:
            return None

        value = str(value).strip()

        return value.casefold() if value else None

    name = str(name).strip()

    if not name:
        raise ValueError("Name cannot be empty.")

    if not person_type:
        raise ValueError("Person type is required.")

    supabase = get_db()
    organization_id = get_organization_id()

    fields = {
        "name": name,
        "person_type": person_type,
        "person_code": person_code,
        "class_name": class_name,
        "section": section,
        "course": course,
        "branch": branch,
        "semester": semester,
        "department": department,
        "designation": designation,
        "team": team,
        "batch": batch
    }

    # Normalize empty values.
    for key, value in fields.items():

        if value is not None:
            value = str(value).strip()

        fields[key] = value if value else None

    # Check complete duplicate details in same organization.
    existing_response = (
        supabase.table("students")
        .select(
            "id, name, person_type, person_code, "
            "class_name, section, course, branch, semester, "
            "department, designation, team, batch"
        )
        .eq("organization_id", organization_id)
        .execute()
    )

    for existing in existing_response.data or []:

        all_details_match = all(
            clean(existing.get(key)) == clean(value)
            for key, value in fields.items()
        )

        if all_details_match:

            raise ValueError(
                "Already Registered! "
                "A person with exactly the same details "
                "already exists in this organization."
            )

    # Person code must remain unique within an organization.
    person_code = fields["person_code"]

    if person_code:

        existing_code = (
            supabase.table("students")
            .select("id")
            .eq("organization_id", organization_id)
            .eq("person_code", person_code)
            .limit(1)
            .execute()
        )

        if existing_code.data:

            raise ValueError(
                f"Person Code '{person_code}' is already registered."
            )

    record = {
        **fields,
        "organization_id": organization_id
    }

    response = (
        supabase.table("students")
        .insert(record)
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Person registration failed."
        )

    return int(response.data[0]["id"])

# ==========================================
# 4. EXCEL / CSV BULK REGISTRATION
# ==========================================

def bulk_register_people(records):

    """
    Creates person records from Excel/CSV data.

    Face embeddings are NOT created here.
    Face registration remains a separate process.
    """

    if not records:
        raise ValueError(
            "No registration records provided."
        )

    successful = []
    failed = []

    for index, record in enumerate(records, start=1):

        try:

            if not isinstance(record, dict):
                raise ValueError(
                    "Invalid registration row."
                )

            person_data = {

                "name": record.get("name"),

                "person_type": (
                    record.get("person_type") or "student"
                ),

                "person_code": record.get("person_code"),

                "class_name": record.get("class_name"),
                "section": record.get("section"),

                "course": record.get("course"),
                "branch": record.get("branch"),
                "semester": record.get("semester"),

                "department": record.get("department"),
                "designation": record.get("designation"),
                "team": record.get("team"),

                "batch": record.get("batch")
            }

            person_id = register_person(
                **person_data
            )

            successful.append({
                "row": index,
                "name": person_data["name"],
                "person_id": person_id
            })

        except Exception as error:

            failed.append({
                "row": index,
                "name": record.get("name", ""),
                "reason": str(error)
            })

    return {
        "successful": successful,
        "failed": failed,
        "total": len(records),
        "success_count": len(successful),
        "failed_count": len(failed)
    }


# ==========================================
# 5. GET TODAY'S ATTENDANCE SESSION
# ==========================================

def get_attendance_session(organization_id=None):

    supabase = get_db()

    if organization_id is None:
        organization_id = get_organization_id()

    response = (
        supabase.table("attendance_sessions")
        .select("*")
        .eq("organization_id", organization_id)
        .eq("attendance_date", get_today())
        .limit(1)
        .execute()
    )

    if not response.data:
        return None

    return response.data[0]


# ==========================================
# 6. START ATTENDANCE SESSION
# ==========================================

def start_attendance_session():

    supabase = get_db()
    organization_id = get_organization_id()

    existing_session = get_attendance_session()

    if existing_session:

        if existing_session["status"] == "open":

            return {
                "success": True,
                "message": "Attendance session is already open.",
                "session": existing_session
            }

        raise ValueError(
            "Today's attendance session is already closed. "
            "A second session cannot be started today."
        )

    user_id = st.session_state.get("user_id")

    record = {

        "organization_id": organization_id,

        "attendance_date": get_today(),

        "status": "open",

        "opened_by": user_id
    }

    response = (
        supabase.table("attendance_sessions")
        .insert(record)
        .execute()
    )

    if not response.data:

        raise RuntimeError(
            "Could not start attendance session."
        )

    return {
        "success": True,
        "message": "Attendance session started successfully.",
        "session": response.data[0]
    }


# ==========================================
# 7. MARK PRESENT ATTENDANCE
# ==========================================
def mark_attendance(student_id, organization_id=None):

    supabase = get_db()

    if organization_id is None:
        organization_id = get_organization_id()

    # Attendance must have an open session.
    session = get_attendance_session(organization_id)

    if not session:
        raise ValueError(
            "No attendance session is open. "
            "Please start attendance first."
        )

    if session["status"] != "open":
        raise ValueError("Attendance session is closed.")

    # Verify student belongs to current organization.
    student_response = (
        supabase.table("students")
        .select("id, name")
        .eq("id", int(student_id))
        .eq("organization_id", organization_id)
        .limit(1)
        .execute()
    )

    if not student_response.data:
        raise ValueError(
            "Person not found in this organization."
        )

    student = student_response.data[0]

    now = get_current_datetime()
    today = now.date().isoformat()
    current_time = now.strftime("%H:%M:%S")

    existing_record = (
        supabase.table("attendance")
        .select("id, status")
        .eq("student_id", int(student_id))
        .eq("organization_id", organization_id)
        .eq("attendance_date", today)
        .limit(1)
        .execute()
    )

    if existing_record.data:
        return "Already Marked"

    attendance_record = {
        "student_id": int(student_id),
        "name": student["name"],
        "attendance_date": today,
        "attendance_time": current_time,
        "status": "Present",
        "organization_id": organization_id,
        "session_id": session["id"]
    }

    supabase.table("attendance").insert(
        attendance_record
    ).execute()

    return "Attendance Marked Successfully"


# ==========================================
# 8. CLOSE ATTENDANCE SESSION
# ==========================================

def close_attendance_session():

    supabase = get_db()
    organization_id = get_organization_id()

    session = get_attendance_session()

    if not session:

        raise ValueError(
            "No attendance session found for today."
        )

    if session["status"] == "closed":

        return {
            "success": True,
            "message": "Attendance session is already closed.",
            "absent_count": 0
        }

    today = get_today()

    ## Get only people whose face registration is completed.
    face_response = (
    supabase.table("face_embeddings")
    .select("student_id")
    .eq("organization_id", organization_id)
    .execute()
)

    registered_face_ids = {
    int(record["student_id"])
    for record in (face_response.data or [])
}

# Fetch only people with registered faces.
    students_response = (
    supabase.table("students")
    .select("id, name")
    .eq("organization_id", organization_id)
    .in_("id", list(registered_face_ids))
    .execute()
)

    students = students_response.data or []

    # Get all attendance records for today.
    attendance_response = (
        supabase.table("attendance")
        .select("student_id")
        .eq("organization_id", organization_id)
        .eq("attendance_date", today)
        .execute()
    )

    already_marked_ids = {

        int(record["student_id"])

        for record in (attendance_response.data or [])

    }

    now = get_current_datetime()

    current_time = now.strftime("%H:%M:%S")

    absent_records = []

    for student in students:

        student_id = int(student["id"])

        if student_id not in already_marked_ids:

            absent_records.append({

                "student_id": student_id,

                "name": student["name"],

                "attendance_date": today,

                "attendance_time": current_time,

                "status": "Absent",

                "organization_id": organization_id,

                "session_id": session["id"]

            })

    # Insert absent records.
    if absent_records:

        supabase.table("attendance").insert(
            absent_records
        ).execute()

    # Finally close the session.
    user_id = st.session_state.get("user_id")

    supabase.table("attendance_sessions").update({

        "status": "closed",

        "closed_at": now.isoformat(),

        "closed_by": user_id

    }).eq(
        "id",
        session["id"]
    ).eq(
        "organization_id",
        organization_id
    ).execute()

    return {

        "success": True,

        "message": "Attendance session closed successfully.",

        "absent_count": len(absent_records)

    }


# ==========================================
# 9. GET ATTENDANCE RECORDS
# ==========================================

def get_attendance():

    supabase = get_db()
    organization_id = get_organization_id()

    response = (
        supabase.table("attendance")
        .select("*")
        .eq("organization_id", organization_id)
        .order("attendance_date", desc=True)
        .execute()
    )

    attendance_df = pd.DataFrame(response.data or [])

    if attendance_df.empty:

        return pd.DataFrame(
            columns=[
                "ID",
                "Name",
                "Person Code",
                "Date",
                "Time",
                "Status"
            ]
        )

    # Get student IDs from attendance records
    student_ids = attendance_df["student_id"].unique().tolist()

    # Fetch corresponding person codes
    students_response = (
        supabase.table("students")
        .select("id, person_code")
        .eq("organization_id", organization_id)
        .in_("id", student_ids)
        .execute()
    )

    person_code_map = {
        student["id"]: student["person_code"]
        for student in (students_response.data or [])
    }

    attendance_df["Person Code"] = (
        attendance_df["student_id"].map(person_code_map)
    )

    attendance_df = attendance_df.rename(
        columns={
            "student_id": "ID",
            "name": "Name",
            "attendance_date": "Date",
            "attendance_time": "Time",
            "status": "Status"
        }
    )

    columns = [
        "ID",
        "Name",
        "Person Code",
        "Date",
        "Time",
        "Status"
    ]

    return attendance_df[columns]


# ==========================================
# 10. ATTENDANCE SUMMARY
# ==========================================

def get_attendance_summary():

    supabase = get_db()
    organization_id = get_organization_id()

    today = get_today()

    total_students = (
        supabase.table("students")
        .select("id", count="exact")
        .eq("organization_id", organization_id)
        .execute()
    )

    attendance_response = (
        supabase.table("attendance")
        .select("status")
        .eq("organization_id", organization_id)
        .eq("attendance_date", today)
        .execute()
    )

    total = total_students.count or 0

    records = attendance_response.data or []

    present = sum(
        1 for record in records
        if record["status"].lower() == "present"
    )

    absent = sum(
        1 for record in records
        if record["status"].lower() == "absent"
    )

    percentage = (
        (present / total) * 100
        if total > 0
        else 0
    )

    return {

        "total": total,

        "present": present,

        "absent": absent,

        "percentage": round(percentage, 2)

    }