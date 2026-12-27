from src.database import mark_attendance


def process_attendance(student_id, organization_id=None):

    try:
        result = mark_attendance(
            student_id,
            organization_id
        )

        if result == "Already Marked":
            print("Already Marked!")

        elif result == "Attendance Marked Successfully":
            print("Attendance Marked Successfully!")

        return result

    except ValueError as error:

        message = str(error)
        print("Attendance Error:", message)

        return message

    except Exception as error:

        message = f"Unexpected Attendance Error: {error}"
        print(message)

        return message