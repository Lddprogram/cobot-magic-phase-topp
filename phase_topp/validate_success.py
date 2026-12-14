"""CPU-only replay of exact native predictions from operator-labelled success."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from optional_topp import retime,load_settings
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('capture',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 manifest=json.loads(a.input.read_text());n=manifest['meta']['action_horizon'];assert n==27
 index={}
 for f in a.capture.glob('request-*.npz'):
  d=np.load(f);k=(hashlib.sha256(d['state'].tobytes()).hexdigest(),hashlib.sha256(d['returned_actions'].tobytes()).hexdigest());index.setdefault(k,[]).append(f)
 settings=load_settings(Path(__file__).with_name('topp.json'));rows=[]
 for r in manifest['rows']:
  fs=index[(r['state_hash'],r['actions_hash'])];assert len(fs)==1
  d=np.load(fs[0]);raw=d['raw_right_actions'];assert np.array_equal(raw,d['returned_actions'][:,7:])
  out,metrics=retime(raw[:n],d['state'][7:],settings)
  error=float(abs(out[-1]-raw[n-1]).max());assert error<1e-6
  rows.append(dict(source=r['file'],capture=str(fs[0]),endpoint_error=error,**metrics))
 result=dict(operator_label='successful grasp/place run',source=manifest['source'],native_prefix=n,rows=rows,count=len(rows),max_endpoint_error=max(x['endpoint_error'] for x in rows),robot_commands=0,new_model_inferences=0,physical_validation='not_executed')
 a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
 print('POINTS',min(x['output_points'] for x in rows),max(x['output_points'] for x in rows))
if __name__=='__main__':main()
