from langchain_core.tools import tool

@tool
def hostel_fee_calculator(monthly_rent: float, months: int) -> str:
    """
    Calculates total hostel accommodation charges.
    Multiplies monthly room rent rates by duration stay.

    Args:
        monthly_rent (float): The monthly rent rate or monthly rate of the hostel stay (e.g. 6000).
        months (int): The duration of stay in months (e.g. 5).
    """
    if monthly_rent < 0:
        return "Error: Monthly rent rate cannot be negative."
    if months < 0:
        return "Error: Months stayed cannot be negative."
        
    total_charges = monthly_rent * months
    return f"Hostel Accommodation Assessment:\n - Month stay: {months}\n - Base rent rate: ₹{monthly_rent:,.2f}\n - Cumulative Hostel Dues: ₹{total_charges:,.2f}"

