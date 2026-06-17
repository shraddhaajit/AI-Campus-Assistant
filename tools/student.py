from langchain_core.tools import tool
from data.students import STUDENT_REGISTRY

@tool
def student_info(student_id: str) -> str:
    """
    Looks up student details from the official Database files (S101-S104 logs).
    Returns complete dictionary payload if matching record exists.

    Args:
        student_id (str): The unique student identifier key (e.g. 'S101', 'S102', 'S103', 'S104').
    """

    student_id = student_id.upper().strip()
    if student_id not in STUDENT_REGISTRY:
        supported_ids = ", ".join(STUDENT_REGISTRY.keys())
        return f"Error: Student ID '{student_id}' not found in registrar dictionary ledger. Supported IDs: {supported_ids}"
        
    info = STUDENT_REGISTRY[student_id]
    return (
        f"Official Student File [{student_id}]:\n"
        f" - Name: {info['name']}\n"
        f" - Branch: {info['branch']}\n"
        f" - Batch Year: {info['batch']}\n"
        f" - Hostel Resident: {'Yes' if info['hostel_resident'] else 'No'}\n"
        f" - Attendance Baseline: {info['base_attendance']}\n"
        f" - Cumulative Dues: ₹{info['pending_fee']:,}"
    )
