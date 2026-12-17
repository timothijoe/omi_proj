"""Run real publisher loop with fake camera/ROS; never opens devices or sockets."""
import json
import sys
from types import ModuleType, SimpleNamespace
import cv2
import numpy as np
from attention_insertion.vision import head_stereo_node as head


def test_truncated_camera_bytes_are_archived_but_not_published_as_policy_frames(monkeypatch):
    good=cv2.imencode('.jpg',np.zeros((16,16,3),np.uint8))[1].tobytes()
    frames=[good[:-2],good];clock=[0.];released=[];messages={}
    class Capture:
        index=0
        def read(self):
            value=frames[self.index];self.index+=1;clock[0]+=1.
            return True,np.frombuffer(value,np.uint8)
        def release(self):released.append(True)
    cap=Capture();monkeypatch.setattr(head,'open_raw',lambda *a,**k:cap)
    monkeypatch.setattr(head.time,'monotonic',lambda:clock[0])
    class Message:
        def __init__(self,**kwargs):
            self.__dict__.update(kwargs)
            self.header=SimpleNamespace(frame_id='',stamp=SimpleNamespace(sec=0,nanosec=0))
    class Publisher:
        def __init__(self,topic):self.topic=topic
        def publish(self,message):messages.setdefault(self.topic,[]).append(message)
    class Node:
        def create_publisher(self,kind,topic,qos):return Publisher(topic)
        def destroy_node(self):pass
    ros=ModuleType('rclpy');ros.init=lambda **k:None;ros.ok=lambda:cap.index<len(frames)
    ros.create_node=lambda name:Node();ros.try_shutdown=lambda:None
    qos=ModuleType('rclpy.qos');qos.QoSProfile=lambda **k:k;qos.ReliabilityPolicy=SimpleNamespace(RELIABLE=1)
    sensor=ModuleType('sensor_msgs.msg');sensor.CompressedImage=Message
    std=ModuleType('std_msgs.msg');std.String=Message
    for name,module in [('rclpy',ros),('rclpy.qos',qos),('sensor_msgs.msg',sensor),('std_msgs.msg',std)]:monkeypatch.setitem(sys.modules,name,module)
    head.main([])
    assert released
    assert [m.data for m in messages[head.TOPIC]]==[good]
    assert [m.data for m in messages['/omi/head_stereo/rejected_jpeg']]==[good[:-2]]
    assert json.loads(messages['/omi/head_stereo/status'][-1].data)['dropped_incomplete']==1
