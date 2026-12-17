"""Causal host timestamp checks; no inference or device dependencies."""
def check_host_timing(*,anchor_ns,camera_ns,feedback_ns,camera_valid,grasp_version,expected_grasp_version):
    """Causal host-receive gate, NOT a claim of exposure synchronization."""
    if grasp_version!=expected_grasp_version:raise ValueError('grasp version changed; discard pending transition')
    if len(camera_ns)!=3 or len(camera_valid)!=3 or not all(camera_valid):raise ValueError('three valid cameras required')
    ages=[anchor_ns-t for t in camera_ns]
    if min(ages)<0 or max(ages)>150_000_000:raise ValueError('future/stale camera frame')
    if max(camera_ns)-min(camera_ns)>75_000_000:raise ValueError('camera receive skew too large')
    if not 0<=anchor_ns-feedback_ns<=50_000_000:raise ValueError('future/stale robot feedback')
