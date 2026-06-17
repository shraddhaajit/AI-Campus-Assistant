from langchain_core.tools import tool

@tool
def fee_balance_calculator(total_fee: float, paid_fee: float) -> str:
    """
    Calculates the pending balance fee for a student.
    Returns outstanding dues or confirming fully cleared status.

    Args:
        total_fee (float): The total course fee amount (e.g. 50000).
        paid_fee (float): The fee amount already paid (e.g. 35000).
    """

    if total_fee < 0 or paid_fee < 0:
        return "Error: Fee numbers must be positive numbers."
        
    pending = total_fee - paid_fee
    
    if pending <= 0:
        return f"Fee Balance: ₹0.00 (All fees are fully paid and cleared!)"
    else:
        return f"Fee Balance: Pending dues amount of ₹{pending:,.2f}. Must be settled prior to next semester."
