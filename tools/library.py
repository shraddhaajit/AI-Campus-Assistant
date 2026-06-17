from langchain_core.tools import tool

@tool
def library_fine_calculator(delayed_days: int) -> str:
    """
    Calculates overdue library fine charges.
    Applied at index fine speed rate of ₹5 per calendar day delayed.

    Args:
        delayed_days (int): The number of days the book return was delayed (e.g. 8).
    """

    if delayed_days < 0:
        return "Error: Days delayed cannot be negative."
    if delayed_days == 0:
        return "Overdue fine: ₹0.00 (Cleared or zero delayed days)"
        
    fine = delayed_days * 5
    return f"Library Fine Calculation:\n - Days Overdue: {delayed_days} days\n - Rate: ₹5 / day\n - Total Fine Outstanding: ₹{fine:.2f}"
