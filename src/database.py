import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
from src.supabase_client import get_supabase_client


# ---------------------------------
# 1. Get Supabase Client
# ---------------------------------

def get_db():
    return get_supabase_client()


# ---------------------------------
# 2. Get All Students
# ---------------------------------

def get_students():

    supabase = get_db()

    response = (
        supabase.table("students")
        .select("id, name")
        .order("id")
        .execute()
    )

    students_df = pd.DataFrame(response.data)

    if students_df.empty:
        return pd.DataFrame(columns=["ID", "Name"])

    students_df = students_df.rename(
        columns={
            "id": "ID",
            "name": "Name"
        }
    )

    return students_df


# ---------------------------------
# 3. Register New Student
# ---------------------------------

def register_student(name):

    name = name.strip()

    if not name:
        raise ValueError("Student name cannot be empty.")

    supabase = get_db()

    students_df = get_students()

    existing_names = (
        students_df["Name"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if name.lower() in existing_names.values:
        raise ValueError("Student is already registered.")

    response = (
        supabase.table("students")
        .insert({"name": name})
        .execute()
    )

    return int(response.data[0]["id"])


# ---------------------------------
# 4. Mark Attendance
# ---------------------------------

def mark_attendance(student_id):

    supabase = get_db()

    students_df = get_students()

    student = students_df[
        students_df["ID"].astype(str) == str(student_id)
    ]

    if student.empty:
        raise ValueError("Student not found.")

    student_name = student.iloc[0]["Name"]

    now = datetime.now(ZoneInfo("Asia/Kolkata"))

    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    existing_record = (
        supabase.table("attendance")
        .select("id")
        .eq("student_id", int(student_id))
        .eq("attendance_date", today)
        .execute()
    )

    if existing_record.data:
        return "Already Marked"

    supabase.table("attendance").insert({
        "student_id": int(student_id),
        "name": student_name,
        "attendance_date": today,
        "attendance_time": current_time,
        "status": "Present"
    }).execute()

    return "Attendance Marked Successfully"


# ---------------------------------
# 5. Get Attendance Records
# ---------------------------------

def get_attendance():

    supabase = get_db()

    response = (
        supabase.table("attendance")
        .select("*")
        .order("attendance_date", desc=True)
        .execute()
    )

    attendance_df = pd.DataFrame(response.data)

    if attendance_df.empty:

        return pd.DataFrame(
            columns=[
                "ID",
                "Name",
                "Date",
                "Time",
                "Status"
            ]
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

    return attendance_df[
        ["ID", "Name", "Date", "Time", "Status"]
    ]