"""Always-on stereo observation assembly, independent of human/policy authority.

Base camera histories retain the original 100ms capture lattice. A complete
stereo state is timestamped when its geometry actually becomes available; both
times are audited. No timestamps of historical records are rewritten. Manual
control stays responsive with explicit missing-geometry observations, which
are excluded from replay. Only the existing routed transport sends actions.
"""
from collections import OrderedDict
from copy import deepcopy
import time
import threading

import numpy as np

from .live import StereoPipeline


class StereoObservationBridge:
    def __init__(self,transport,pairs,backend,calibration,features,roi):
        self.transport=transport;self.original_pump=transport._pump
        self.original_callback_budget=getattr(transport,'ros_callback_budget_ms',0.)
        transport.ros_callback_budget_ms=3.
        self.base_latest=None;self.base_status={};self.base_eef=None
        self.full_latest=None;self.full_status={};self.full_eef=None
        self.fallback_latest=None;self.fallback_status={};self.last_fallback_capture=None
        self.last_selected_reference=-1
        self.statuses=OrderedDict();self.epoch=None;self.complete_count=0;self.ready_statuses=OrderedDict()
        self.stopped_policy_stamp=-1
        self.policy_lock=threading.Lock();self.policy_generation=0;self.policy_infer=None
        self.policy_actions=OrderedDict()
        self.size=features.output_size
        self.geometry=StereoPipeline(pairs,backend,calibration,features,roi,self._infer_policy,
            lambda stamp:self.base_status.get('history_source_headers') if self.base_latest is not None and self.base_latest[1]==stamp else None,
            lambda:transport.node.get_clock().now().nanoseconds)
        transport._pump=self.pump

    def attach_policy(self,infer):
        with self.policy_lock:
            self.policy_generation+=1;self.policy_infer=infer
            return self.policy_generation

    def detach_policy(self,generation):
        with self.policy_lock:
            if generation==self.policy_generation:
                self.policy_generation+=1;self.policy_infer=None

    def _infer_policy(self,observation):
        # Same geometry->Actor worker as fixed BC. A second worker would queue
        # Actor inference after an already late geometry result, losing most
        # candidates at the unchanged capture-age deadline.
        with self.policy_lock:generation,infer=self.policy_generation,self.policy_infer
        began=time.monotonic()
        action=np.zeros(6,np.float32) if infer is None else infer(observation)
        observation['_stereo_actor_generation']=np.asarray(generation,np.int64)
        observation['_stereo_actor_ms']=np.asarray((time.monotonic()-began)*1000,np.float64)
        return action

    def _status(self,base,capture,ready,available):
        status=deepcopy(base)
        status.update(reference_ns=ready,expires_ns=ready+100_000_000,camera_window_reference_ns=capture,
            stereo_available=available,stereo_reference_basis='actual perception availability',
            stereo_ready_delay_ms=(ready-capture)/1e6)
        status['source_receive_age_ms']={k:(ready-v)/1e6 for k,v in status.get('source_receive_ns',{}).items()}
        return status

    def pump(self):
        tr=self.transport;policy=getattr(tr,'policy_pipeline',None);hook=getattr(tr,'observation_hook',None)
        monitor=getattr(tr,'telemetry',None)
        tr.policy_pipeline=None;tr.observation_hook=None;tr.telemetry=None
        tr.latest,tr.latest_status=self.base_latest,self.base_status
        try:
            self.original_pump()
            self.base_latest,self.base_status=tr.latest,tr.latest_status
            self.base_eef=getattr(tr,'latest_eef_time',None)
        finally:
            tr.policy_pipeline=policy;tr.observation_hook=hook;tr.telemetry=monitor
        now=tr.node.get_clock().now().nanoseconds
        epoch=self.base_status.get('epoch')
        if epoch!=self.epoch:
            self.epoch=epoch;self.geometry.invalidate();self.full_latest=None;self.fallback_latest=None
            self.last_fallback_capture=None
        if self.base_latest is not None:
            observation,capture=self.base_latest
            self.statuses[capture]=(deepcopy(self.base_status),self.base_eef)
            while len(self.statuses)>128:self.statuses.popitem(last=False)
            self.geometry.offer(observation,capture)
        self.geometry.check();result=self.geometry.take();new_full=False
        if result is not None:
            observation,capture,action,elapsed=result;ready=tr.node.get_clock().now().nanoseconds
            generation=int(observation.pop('_stereo_actor_generation',-1))
            inference_ms=float(observation.pop('_stereo_actor_ms',elapsed))
            self.policy_actions[ready]=(generation,action.copy(),inference_ms)
            while len(self.policy_actions)>128:self.policy_actions.popitem(last=False)
            original,eef=self.statuses[capture]
            self.full_latest=(observation,ready);self.full_status=self._status(original,capture,ready,True)
            with self.geometry.lock:info=deepcopy(self.geometry.windows.get(capture,{}))
            self.full_status['stereo_history_header_ns']=info.get('stereo_stamps')
            self.full_status['stereo_computation_ms']=elapsed
            self.full_eef=eef;self.complete_count+=1;new_full=True
        valid_full=(self.full_latest is not None and
            0<=now-self.full_status['camera_window_reference_ns']<=200_000_000)
        publish_observation=False
        if valid_full:
            tr.latest,tr.latest_status=self.full_latest,self.full_status;tr.latest_eef_time=self.full_eef
            publish_observation=new_full
        elif self.base_latest is not None:
            observation,capture=self.base_latest
            if (capture!=self.last_fallback_capture or self.fallback_latest is None or
                    self.fallback_latest[1]<self.last_selected_reference):
                fallback=dict(observation,stereo_geometry=np.zeros((10,2,self.size,self.size),np.float32))
                self.fallback_latest=(fallback,now);self.fallback_status=self._status(self.base_status,capture,now,False)
                self.last_fallback_capture=capture;publish_observation=True
            tr.latest,tr.latest_status=self.fallback_latest,self.fallback_status;tr.latest_eef_time=self.base_eef
        else:
            tr.latest=None;tr.latest_status=self.base_status
        self.stop_expired_policy()
        if hook is not None and publish_observation and tr.latest is not None:
            hook(tr.latest[1],tr.latest,deepcopy(tr.latest_status))
        if tr.latest is not None:
            self.last_selected_reference=tr.latest[1]
            self.ready_statuses[tr.latest[1]]=deepcopy(tr.latest_status)
            while len(self.ready_statuses)>128:self.ready_statuses.popitem(last=False)
        tr._pump_policy();tr._update_monitor()

    def status_for(self,stamp):
        return self.ready_statuses.get(stamp)

    def stop_expired_policy(self,reason=None):
        """Freshness gates issuance; an accepted 10Hz command owns its 100ms.

        Never cut a fresh accepted command to 10ms merely because its original
        camera reference reaches 200ms after sending. Stop at the nominal end
        if no subsequent command replaces it. Operator/event stops remain on
        the existing immediate path.
        """
        tr=self.transport
        if not getattr(tr,'tag_follow_episode_active',False) or getattr(tr,'last_owner',None)!='policy':return
        trace=getattr(tr,'last_command_trace',{})
        sent=trace.get('command_send_ns')
        if trace.get('action_source') in ('stop','human','human_home','manual_reset'):return
        action=trace.get('action_m_rad')
        if action is not None and not any(action):return
        now=tr.node.get_clock().now().nanoseconds
        if sent is not None and 0<=now-sent<100_000_000:return
        if sent==self.stopped_policy_stamp:return
        self.stopped_policy_stamp=sent
        tr.stop()

    def summary(self):
        summary=self.geometry.summary();summary['geometry_candidates']=summary.pop('policy_candidates')
        action_pipeline=getattr(self.transport,'policy_pipeline',None)
        if action_pipeline is not None and hasattr(action_pipeline,'summary'):
            self.last_policy_summary=action_pipeline.summary()
        if hasattr(self,'last_policy_summary'):summary['policy']=self.last_policy_summary
        return dict(complete_observations=self.complete_count,**summary)

    def close(self):
        self.transport._pump=self.original_pump
        self.transport.ros_callback_budget_ms=self.original_callback_budget
        self.geometry.close()


class StereoActionPipeline:
    """Deliver the action computed with geometry; no second inference queue."""
    def __init__(self,infer,bridge,on_unavailable):
        self.bridge=bridge;self.on_unavailable=on_unavailable
        self.generation=bridge.attach_policy(infer)
        self.metadata=OrderedDict();self.result=None;self.last_offered=None;self.closed=False
        self.offered=self.delivered=self.expired=0
        self.last_inference_ms=None

    def offer(self,observation,stamp):
        if self.closed or stamp==self.last_offered:return
        status=self.bridge.status_for(stamp)
        if status is None or not status.get('stereo_available'):
            self.invalidate();self.on_unavailable('missing_stereo_state');return
        computed=self.bridge.policy_actions.get(stamp)
        if computed is None or computed[0]!=self.generation:
            self.invalidate();return
        if stamp not in self.metadata:self.offered+=1
        self.metadata[stamp]=deepcopy(status)
        while len(self.metadata)>128:self.metadata.popitem(last=False)
        self.last_offered=stamp
        self.result=(observation,stamp,computed[1].copy(),computed[2])

    def _fresh(self,stamp):
        status=self.metadata.get(stamp);now=self.bridge.transport.node.get_clock().now().nanoseconds
        return status is not None and 0<=now-stamp<100_000_000 and 0<=now-status['camera_window_reference_ns']<=200_000_000

    def take(self):
        self.check();result=self.result;self.result=None
        if result is not None:
            self.last_inference_ms=result[3]
            if not self._fresh(result[1]):
                self.expired+=1;self.on_unavailable('expired_stereo_action');return None
            self.delivered+=1
        return result

    def get(self,stamp):
        self.check()
        if self.result is not None and self.result[1]==stamp and self._fresh(stamp):
            return self.result[2].copy(),self.result[3]
        return None
    def check(self):self.bridge.geometry.check()
    def invalidate(self):self.result=None
    def summary(self):
        return dict(offered=self.offered,delivered=self.delivered,expired=self.expired,last_inference_ms=self.last_inference_ms)
    def close(self):
        self.closed=True;self.result=None
        self.bridge.last_policy_summary=self.summary();self.bridge.detach_policy(self.generation)
