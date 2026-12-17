"""Queue native spacenav events while servicing device-name queries.

libspnav 1.1's synchronous requests discard pending packets and assume the next
packet is their response. A motion/button packet can race that response. Keep
libspnav for connection negotiation, but own all subsequent framed reads.
Protocol: https://github.com/FreeSpacenav/libspnav/tree/v1.1/src
No robot/ROS interfaces; unknown, late or broken input fails closed.
"""
from collections import deque
import ctypes as C
import select
import socket
import struct
import time


TAG = 0x7faa0000
NAME = 0x2000
CLIENT_NAME = 0x1000
PACKET = struct.Struct('=8i')


class QueuedNativeLibrary:
    def __init__(self, native, event_type, *, clock=time.monotonic, query_timeout=.02):
        if not 0 < query_timeout <= .1:raise ValueError('bounded device-query deadline required')
        self.native=native;self.event_type=event_type;self.clock=clock;self.timeout=query_timeout
        self.sock=None;self.opened=False;self.broken=False
        self.buffer=bytearray();self.events=deque();self.replies=deque()
        self.last_error='';self.last_query_ms=0.;self.last_query_return=None

    def spnav_open(self):
        result=self.native.spnav_open()
        if result<0:return result
        self.opened=True
        try:
            if self.native.spnav_protocol()!=1:raise OSError('native spacenav protocol v1 required')
            self.sock=socket.fromfd(self.native.spnav_fd(),socket.AF_UNIX,socket.SOCK_STREAM)
            self.sock.setblocking(False)
            self.broken=False;self.buffer.clear();self.events.clear();self.replies.clear()
            self.last_error=''
            return result
        except OSError as exc:
            self.last_error=str(exc);self.spnav_close();return -1

    def spnav_close(self):
        if self.sock is not None:self.sock.close();self.sock=None
        result=self.native.spnav_close() if self.opened else 0
        self.opened=False;self.broken=False
        self.buffer.clear();self.events.clear();self.replies.clear()
        return result

    def spnav_fd(self):
        return self.sock.fileno() if self.sock is not None and not self.broken else -1

    def _break(self,exc):
        if not self.broken or not self.last_error:self.last_error=str(exc)
        self.broken=True

    def _send(self,data,deadline):
        if self.sock is None or self.broken:raise OSError('spacenav connection unavailable')
        view=memoryview(data)
        while view:
            remaining=deadline-self.clock()
            if remaining<=0:raise OSError('spacenav query send deadline exceeded')
            try:n=self.sock.send(view)
            except BlockingIOError:
                if not select.select([], [self.sock], [], remaining)[1]:raise OSError('spacenav query send timeout')
                continue
            if n<=0:raise OSError('spacenav daemon disconnected')
            view=view[n:]

    def _pump(self):
        if self.sock is None or self.broken:raise OSError('spacenav connection unavailable')
        # Bounded work even if an invalid peer floods the stream.
        for _ in range(8):
            try:data=self.sock.recv(4096)
            except BlockingIOError:break
            if not data:raise OSError('spacenav daemon disconnected')
            self.buffer.extend(data)
            while len(self.buffer)>=PACKET.size:
                data=bytes(self.buffer[:PACKET.size]);del self.buffer[:PACKET.size]
                words=PACKET.unpack(data);kind=words[0]
                if (kind&0xffff0000)==TAG or 0x1000<=kind<=0xffff:
                    self.replies.append(data)
                    if len(self.replies)>128:raise OSError('spacenav response queue overflow')
                elif 0<=kind<=6:
                    self.events.append(words)
                    if len(self.events)>512:raise OSError('spacenav event queue overflow')
                else:raise OSError('spacenav malformed packet type')

    def spnav_client_name(self,name):
        value=bytes(name)
        if len(value)>4096:raise ValueError('client name too long')
        deadline=self.clock()+self.timeout
        try:
            for offset in range(0,max(1,len(value)),24):
                remaining=len(value)-offset
                flags=remaining|(0x10000 if offset else 0)
                packet=struct.pack('=i',CLIENT_NAME)+value[offset:offset+24].ljust(24,b'\0')+struct.pack('=i',flags)
                self._send(packet,deadline)
            return 0
        except OSError as exc:self._break(exc);return -1

    def spnav_dev_name(self,buf,size):
        started=self.clock();deadline=started+self.timeout
        try:
            self._pump()
            # Discard only old control replies, never input events. A timed-out
            # query breaks the connection, so late replies cannot be reused.
            self.replies.clear()
            self._send(PACKET.pack(TAG|NAME,0,0,0,0,0,0,0),deadline)
            result=bytearray();expected=None
            while True:
                self._pump()
                while self.replies:
                    packet=self.replies.popleft();words=PACKET.unpack(packet)
                    if words[0]&0xffff!=NAME:continue
                    flags=words[7]
                    if flags<0:
                        self.last_error='spacenav device-name query rejected';self.last_query_return=-1;return -1
                    remaining=flags&0xffff;continuation=bool(flags&0x10000)
                    if expected is None:
                        if continuation or remaining>4096:raise OSError('invalid spacenav name response')
                        expected=remaining
                    elif not continuation:raise OSError('duplicate spacenav name response')
                    if remaining!=expected:raise OSError('inconsistent spacenav name response')
                    n=min(24,remaining);result.extend(packet[4:4+n]);expected-=n
                    if expected==0:
                        if self.clock()>deadline:raise OSError('spacenav device query deadline exceeded')
                        if size>0:buf.value=bytes(result[:size-1])
                        self.last_error='';self.last_query_return=len(result);return len(result)
                remaining=deadline-self.clock()
                if remaining<=0 or not select.select([self.sock],[],[],remaining)[0]:
                    raise OSError('spacenav device query deadline exceeded')
        except OSError as exc:
            self._break(exc);self.last_query_return=-1;return -1
        finally:self.last_query_ms=(self.clock()-started)*1000

    def spnav_poll_event(self,pointer):
        try:self._pump()
        except OSError as exc:self._break(exc);return 0
        if not self.events:return 0
        words=self.events.popleft();event=C.cast(pointer,C.POINTER(self.event_type)).contents
        if words[0]==0:
            event.type=1
            for field,value in zip(('x','y','z','rx','ry','rz'),words[1:7]):setattr(event.motion,field,value)
            event.motion.period=words[7]
            event.motion.data=C.cast(C.addressof(event)+C.sizeof(C.c_int),C.POINTER(C.c_int))
        elif words[0] in (1,2):
            event.type=2;event.button.press=int(words[0]==1);event.button.bnum=words[1]
        else:
            for i,value in enumerate(words):event.buffer[i]=value
        return event.type
