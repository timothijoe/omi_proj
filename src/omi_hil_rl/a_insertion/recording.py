"""Acknowledged rosbag pause/resume gate. No SDK or motion access."""
import time


class EpisodeRecorder:
    def __init__(self, call, *, warmup_s=1., timeout_s=3., clock=time.monotonic, wall=time.time_ns):
        self.call=call;self.clock=clock;self.wall=wall;self.warmup_s=warmup_s;self.timeout_s=timeout_s
        self.desired_paused=True;self.paused=None;self.future=None;self.operation=None
        self.sent_at=0.;self.checked_at=None;self.active_since=None;self.active_since_ns=None
        self.next_query=0.;self.error=None;self.loss_generation=0;self.pause_requested_at=self.clock()

    def want_recording(self, enabled):
        desired=not bool(enabled)
        if desired!=self.desired_paused:
            self.desired_paused=desired;self.next_query=0.
            if desired:self.pause_requested_at=self.clock()

    def poll(self):
        now=self.clock()
        if self.future is not None:
            if self.future.done():
                try:
                    result=self.future.result()
                    if result is None:raise RuntimeError('empty recorder service response')
                    if self.operation=='is_paused':
                        paused=bool(result.paused)
                        if paused and self.paused is False:self.loss_generation+=1
                        if not paused and self.paused is not False:
                            self.active_since=now;self.active_since_ns=self.wall()
                        if paused:self.active_since=self.active_since_ns=None
                        self.paused=paused;self.checked_at=now;self.error=None;self.next_query=now+.1
                    else:
                        self.next_query=0.
                except Exception as exc:
                    self.error=str(exc);self.loss_generation+=1;self.checked_at=None;self.next_query=now+.2
                self.future=None
            elif now-self.sent_at>self.timeout_s:
                self.future.cancel();self.future=None;self.error='recorder service timed out'
                self.loss_generation+=1;self.checked_at=None;self.next_query=now+.2
        if self.future is not None:return
        if self.error is None and self.checked_at is not None and self.paused!=self.desired_paused:
            op='pause' if self.desired_paused else 'resume'
            # A command acknowledgement does not prove the recorder state.
            self.checked_at=None
        elif now>=self.next_query:op='is_paused'
        else:return
        try:
            future=self.call(op)
            if future is None:
                self.error='recorder service unavailable';self.next_query=now+.2;return
            self.operation=op;self.future=future;self.sent_at=now
        except Exception as exc:
            self.error=str(exc);self.checked_at=None;self.next_query=now+.2

    def status(self):
        now=self.clock();confirmed=self.checked_at is not None and now-self.checked_at<=.6 and self.error is None
        recording=confirmed and self.paused is False
        ready=recording and not self.desired_paused and self.active_since is not None and now-self.active_since>=self.warmup_s
        return dict(mode='episode_window',paused=self.paused,confirmed=confirmed,recording=recording,
                    start_ready=ready,desired_paused=self.desired_paused,error=self.error,
                    pause_overdue=self.desired_paused and not (confirmed and self.paused) and now-self.pause_requested_at>6.,
                    recording_since_ns=self.active_since_ns,loss_generation=self.loss_generation)


def ros_recorder(node, service_root):
    from rosbag2_interfaces.srv import IsPaused,Pause,Resume
    types={'is_paused':IsPaused,'pause':Pause,'resume':Resume}
    clients={name:node.create_client(kind,service_root+'/'+name) for name,kind in types.items()}
    def call(name):
        client=clients[name]
        if not client.service_is_ready():return None
        return client.call_async(types[name].Request())
    return EpisodeRecorder(call)
