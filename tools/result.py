from langchain_core.tools import tool

@tool
def result_calculator(subject_marks: list) -> str:
    """
    Calculates marks overview for five subjects and awards grades.
    Expects list input of subject integers/floats.

    Args:
        subject_marks (list): A list of numeric marks obtained in each subject (e.g. [95, 90, 88, 91, 87]).
    """

    if len(subject_marks) == 0:
        return "Error: List is empty. Please supply scores."
    
    total = sum(subject_marks)
    avg = total / len(subject_marks)
    
    if avg >= 90:
        grade = "A+ (Excellent)"
    elif avg >= 80:
        grade = "A (Very Good)"
    elif avg >= 70:
        grade = "B (Good)"
    elif avg >= 60:
        grade = "C (Satisfactory)"
    elif avg >= 50:
        grade = "D (Pass)"
    else:
        grade = "F (Fail)"
        
    return (
        f"Academic Result Analysis:\n"
        f" - Grades Average: {avg:.2f} / 100\n"
        f" - Overall Desk Score: {total} / {len(subject_marks) * 100}\n"
        f" - Grade Awarded: {grade}"
    )
