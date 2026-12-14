import json
import numpy as np
import pytest
from phase_broker import broker_class
from serve import CobotPolicy,CAMS
from upstream_client import install_vendor
# Load the actual pinned original broker, rather than a mirrored test implementation.
install_vendor()
from openpi_client.action_chunk_broker import ActionChunkBroker as Original
class Sequence:
 def __init__(self,phase):self.calls=0;self.phase=phase
 def reset(self):pass
 def infer(self,obs):
  n=35+self.calls;self.calls+=1
  timing=dict(topp_applied=self.phase,native_action_prefix=27,prefix_mode='native_phase_preserved',execution_points=n)
  return dict(actions=np.full((n,14),self.calls,dtype=np.float32),timing=timing)
def test_dynamic_consumes_all_retimed_points():
 p=Sequence(True);b=broker_class(Original)(p,27)
 for _ in range(35):assert b.infer({})['actions'][0]==1
 assert p.calls==1
 assert b.infer({})['actions'][0]==2 and p.calls==2
def test_native_exact_original_broker():
 x=Original(Sequence(False),27);y=broker_class(Original)(Sequence(False),27)
 for _ in range(85):
  a=x.infer({});b=y.infer({})
  np.testing.assert_array_equal(a['actions'],b['actions']);assert a['_chunk_step']==b['_chunk_step']
@pytest.mark.parametrize('broken',[dict(native_action_prefix=25),dict(execution_points=6001),dict(prefix_mode='native'),dict(execution_points=27)])
def test_invalid_contract_before_return(broken):
 class Bad(Sequence):
  def infer(self,obs):
   r=super().infer(obs);r['timing'].update(broken);return r
 b=broker_class(Original)(Bad(True),27)
 with pytest.raises(ValueError):b.infer({})
class Model:
 def infer(self,obs):
  return dict(actions=np.outer(np.linspace(0,1,30),[.2,.1,-.2,.1,.1,-.1,.08]).astype(np.float32))
def observation():
 return dict(_phase_topp_native_prefix=27,state=np.zeros(14,np.float32),images={k:np.zeros((3,224,224),np.uint8) for k in CAMS})
def test_end_to_end_native_phase_endpoint(tmp_path):
 config=tmp_path/'topp.json';settings=dict(enabled=True,velocity_limits_rad_s=[.8]*6,acceleration_limits_rad_s2=[4.]*6);config.write_text(json.dumps(settings))
 p=CobotPolicy(Model(),config,native_prefix=27);r=p.infer(observation());n=r['timing']['execution_points']
 np.testing.assert_allclose(r['actions'][-1,7:],Model().infer(None)['actions'][26],atol=1e-7)
 assert n==len(r['actions'])>=30 and r['timing']['native_action_prefix']==27
 assert np.all(r['actions'][:,:7]==0)
 class Fixed:
  def infer(self,obs):return r
  def reset(self):pass
 b=broker_class(Original)(Fixed(),27);seen=np.stack([b.infer({})['actions'] for _ in range(n)])
 np.testing.assert_array_equal(seen,r['actions'])
 settings['enabled']=False;config.write_text(json.dumps(settings));r=p.infer(observation())
 np.testing.assert_array_equal(r['actions'][:,7:],Model().infer(None)['actions'])
def test_stationary_gripper_prefix(tmp_path):
 class Grip:
  def infer(self,obs):
   a=np.zeros((30,7),np.float32);a[:,6]=np.linspace(0,.08,30);return dict(actions=a)
 path=tmp_path/'topp.json';path.write_text(json.dumps(dict(enabled=True,velocity_limits_rad_s=[.8]*6,acceleration_limits_rad_s2=[4.]*6)))
 r=CobotPolicy(Grip(),path,native_prefix=27).infer(observation())
 assert len(r['actions'])>=30
 np.testing.assert_allclose(r['actions'][-1,13],Grip().infer(None)['actions'][26,6])

def test_legacy_client_rejected_when_topp_on(tmp_path):
 path=tmp_path/'topp.json';path.write_text(json.dumps(dict(enabled=True,velocity_limits_rad_s=[.8]*6,acceleration_limits_rad_s2=[4.]*6)))
 ob=observation();ob.pop('_phase_topp_native_prefix')
 with pytest.raises(ValueError,match='phase-TOPP robot profile'):
  CobotPolicy(Model(),path).infer(ob)
