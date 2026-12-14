"""Opt-in timing adapter; original pinned broker, runtime and I/O stay unchanged."""
import json
from pathlib import Path
def broker_class(original, audit_path=None):
    class PhaseBroker(original):
        def __init__(self,policy,action_horizon,chunk_sleep=0.):
            super().__init__(policy,action_horizon,chunk_sleep)
            self._native_prefix=action_horizon
        def infer(self,obs):
            if self._last_results is None:
                self._action_horizon=6001  # Hold first response until its contract is checked.
            request=dict(obs)
            request["_phase_topp_native_prefix"]=self._native_prefix
            result=super().infer(request)
            if result.get('_chunk_step')==0:
                self._action_horizon=self._native_prefix
                timing=result.get('timing',{})
                if timing.get('topp_applied'):
                    n=timing.get('execution_points')
                    full=result.get('_chunk_actions_full')
                    if (timing.get('prefix_mode')!='native_phase_preserved'
                        or timing.get('native_action_prefix')!=self._native_prefix
                        or type(n) is not int or not 1<=n<=6000
                        or full is None or len(full)!=n):
                        raise ValueError('TOPP phase contract mismatch; no action returned')
                    self._action_horizon=n
                if self._action_horizon==1:self._last_results=None
                decision=dict(chunk=result['_chunk_id'],native_prefix=self._native_prefix,
                    execution_points=self._action_horizon,topp_applied=bool(timing.get('topp_applied')))
                if audit_path:
                    with Path(audit_path).open('a') as f:f.write(json.dumps(decision)+'\n')
                print('PHASE_EXECUTION '+json.dumps(decision),flush=True)
            return result
    return PhaseBroker
