from langchain_core.tools import tool

@tool
def attendance_calculator(total_classes: int, attended_classes: int) -> str:
    """
    Calculates the student's attendance percentage and eligibility for examinations.
    The minimum threshold for exam entry is set strictly at 75%.

    Args:
        total_classes (int): The total number of classes conducted (e.g. 90).
        attended_classes (int): The number of classes attended by the student (e.g. 72).
    """

    if total_classes <= 0:
        return "Error: Total classes must be greater than zero."
    if attended_classes < 0 or attended_classes > total_classes:
        return f"Error: Attended classes must be between 0 and {total_classes}."
    
    percentage = (attended_classes / total_classes) * 100
    eligible = percentage >= 75.0
    
    return (
        f"Attendance Summary:\n"
        f" - Total Classes: {total_classes}\n"
        f" - Attended Classes: {attended_classes}\n"
        f" - Attendance Percentage: {percentage:.2f}%\n"
        f" - Eligible for Examinations: {'YES' if eligible else 'NO (Requires >= 75%)'}"
    )
