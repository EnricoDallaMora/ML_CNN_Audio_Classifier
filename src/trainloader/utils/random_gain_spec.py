import random

def random_gain_logspec(x, gain_db=6.0):
    """
    In log domain, gain is approximately an additive offset.
    gain_db=6 means +/-6 dB range.
    """
    if gain_db <= 0:
        return x
    g = random.uniform(-gain_db, gain_db)
    # If your log-mel is in dB already, add directly:
    return x + g