COMMISSION_RATES = {
    "stock": 0.0005,
    "etf": 0.0005,
    "bond": 0.0001,
    "futures": 1.0,
    "fx": 0.00003,
}

MIN_COMMISSIONS = {
    "stock": 0.04,
    "futures": 1.0,
}

def calculate_commission(price: float, quantity: int, instrument_type: str = "stock") -> float:
    rate = COMMISSION_RATES.get(instrument_type, 0.0005)
    min_comm = MIN_COMMISSIONS.get(instrument_type, 0.04)
    amount = price * quantity
    commission = amount * rate
    return round(max(commission, min_comm), 2)
