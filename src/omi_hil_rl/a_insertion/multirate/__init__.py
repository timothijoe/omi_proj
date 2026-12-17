"""Offline 10 Hz A-frame policy with camera history and native-rate feedback."""
SCHEMA = "omi-a-multirate-bc-v1"
WINDOW = 10
PERIOD_NS = 100_000_000
STATE_DIM = 25
