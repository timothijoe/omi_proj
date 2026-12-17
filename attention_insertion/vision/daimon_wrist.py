"""Raw full-resolution frames from the Daimon wrist camera (MJPG over gRPC + UDP).

Uses the repo's own wire implementation (ros2/omi_sensors/omi_sensors/wrist_wire.py) without
ROS. Camera access only; the camera serves one client at a time, so stop other wrist
streams (wrist_live, the calibration preview) first.
"""
import importlib.util
import socket
import threading
import time
from pathlib import Path

import numpy as np

HOST, PORT = '192.168.14.11', 50088
WIRE = Path(__file__).resolve().parents[2] / 'ros2/omi_sensors/omi_sensors/wrist_wire.py'


def _wire():
    spec = importlib.util.spec_from_file_location('_attention_wrist_wire', WIRE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WristCapture:
    def __init__(self, host=HOST, port=PORT, width=1920, height=1080, fps=30, warmup_s=2.):
        import grpc
        wire = _wire()
        self.host, self.types = host, wire.message_types()
        self.channel = grpc.insecure_channel(f'{host}:{port}', options=(('grpc.enable_http_proxy', 0),))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect((host, port))
            client = route.getsockname()[0]
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 ** 2)
        self.udp.bind((client, 0))
        self.udp.settimeout(.2)
        self.session, self.error, self.ready = '', '', threading.Event()
        grpc.channel_ready_future(self.channel).result(timeout=5)
        request = self.types['StreamRequest'](codec='MJPG', width=width, height=height, fps=fps,
                                              udp_port=self.udp.getsockname()[1], client_ip=client, max_datagram=1200)
        self.call = self._rpc('OpenStream', 'StreamRequest', 'StreamEvent', True)(request)
        threading.Thread(target=self._events, daemon=True).start()
        if not self.ready.wait(8) or not self.session:
            self.close()
            raise RuntimeError(self.error or 'wrist camera OpenStream timed out (is another client streaming?)')
        self.reassembler = wire.Reassembler(self.session)
        deadline = time.monotonic() + warmup_s
        while time.monotonic() < deadline:
            self._next_jpeg(1.)

    def _rpc(self, name, request, response, streaming=False):
        method = self.channel.unary_stream if streaming else self.channel.unary_unary
        return method('/fish_camera.grpc_test.CameraProxy/' + name,
                      request_serializer=self.types[request].SerializeToString,
                      response_deserializer=self.types[response].FromString)

    def _events(self):
        try:
            for event in self.call:
                if event.type == 1:
                    self.session = event.session_id
                    self.ready.set()
                elif event.type in (3, 4):
                    self.error = event.message or 'server stopped stream'
                    self.ready.set()
        except Exception as exc:      # cancelled on close
            self.error = self.error or str(exc)
        finally:
            self.ready.set()

    def _next_jpeg(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                packet, peer = self.udp.recvfrom(65535)
            except socket.timeout:
                self.reassembler.expire()
                continue
            if peer[0] != self.host:
                continue
            try:
                frame = self.reassembler.push(packet)
            except ValueError:
                continue
            if frame is not None:
                return frame
        return None

    def read(self, timeout=2.):
        """(raw BGR 1080x1920, host receive time ns) of the next complete frame."""
        import cv2
        frame = self._next_jpeg(timeout)
        if frame is None:
            raise RuntimeError('no wrist frame within %.1f s' % timeout)
        stamp = time.time_ns()
        image = cv2.imdecode(np.frombuffer(frame[2], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError('wrist JPEG decode failed')
        return image, stamp

    def close(self):
        if self.session:
            try:
                self._rpc('StopStream', 'StopStreamRequest', 'StopStreamResponse')(
                    self.types['StopStreamRequest'](session_id=self.session), timeout=2)
            except Exception:
                pass
        try:
            self.call.cancel()
        except Exception:
            pass
        self.udp.close()
        self.channel.close()
