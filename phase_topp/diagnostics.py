"""Bounded, opt-in exact inference snapshots. No robot I/O or extra inference."""
import json,os,time,sys
from pathlib import Path
import numpy as np
class Recorder:
    def __init__(self,root,metadata,max_requests=200):
        self.root=Path(root)/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()))
        self.root.mkdir(parents=True,exist_ok=False)
        self.count=0;self.max_requests=max_requests
        (self.root/'manifest.json').write_text(json.dumps(dict(metadata=metadata,max_requests=max_requests,
            note='Exact raw and retimed outputs from one inference, not repeated inference. Images preserve stored channels.'),indent=2))
    def save(self,state,images,raw,wire,timing,settings):
        if self.count>=self.max_requests:return
        self.count+=1
        try:
            path=self.root/('request-%06d.npz'%self.count)
            with path.open('xb') as f:
                np.savez_compressed(f,state=np.array(state,copy=True),raw_right_actions=np.array(raw,copy=True),
                    returned_actions=np.array(wire,copy=True),**{k:np.array(v,copy=True) for k,v in images.items()},
                    timing_json=np.array(json.dumps(timing)),settings_json=np.array(json.dumps(settings)))
            print('INFERENCE_DIAGNOSTIC='+str(path),flush=True)
        except OSError as exc:
            print('DIAGNOSTIC_WRITE_FAILED '+repr(exc),file=sys.stderr,flush=True)
