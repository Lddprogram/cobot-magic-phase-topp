"""Serve right-only best8999 through the unchanged executor's14-D wire protocol."""
import argparse,json,os,pathlib
import numpy as np
CONFIG="pi05_cobot_right21_niaf_right_only_es15_v1"
CAMS=("cam_high","cam_right_wrist")
class CobotPolicy:
    def __init__(self,policy,settings_path=None,recorder=None,native_prefix=27,checkpoint_id="right-only-8999"):
        if not 1 <= native_prefix <= 30: raise ValueError("native_prefix must be1..30")
        self.native_prefix=native_prefix
        self.policy=policy
        self.settings_path=settings_path
        self.recorder=recorder
        self.metadata=dict(niaf_cobot_protocol=2,config=CONFIG,checkpoint=checkpoint_id,
            state_dim=14,action_dim=14,camera_names=["cam_high","cam_left_wrist","cam_right_wrist"],
            camera_shape=[3,224,224],camera_layout="CHW",camera_dtype="uint8",
            image_transport="msgpack_numpy",camera_channel_order="ros_native_passthrough",
            action_representation="absolute_joint_absolute_gripper",joint_unit="rad",
            model_action_horizon=30,native_action_horizon=30,execution_horizon=30,
            control_hz=30.,timing_mode="per_response",denoising_steps=10,supports_siren_topp=False,
            model_state_dim=7,model_action_dim=7,model_camera_names=list(CAMS),
            supports_phase_preserving_topp=True,native_action_prefix=native_prefix,supports_sampled_right_topp=True,left_inputs_ignored=True,left_wire_output="constant_zero")
    def infer(self,observation):
        state=np.asarray(observation["state"],dtype=np.float32)
        if state.shape!=(14,) or not np.isfinite(state[7:14]).all():raise ValueError("Expected finite right state")
        images={name:np.asarray(observation["images"][name]) for name in CAMS}
        if any(x.shape!=(3,224,224) or x.dtype!=np.uint8 for x in images.values()):
            raise ValueError("Expected two CHW uint8 model cameras")
        clean_state=np.zeros(14,np.float32);clean_state[7:14]=state[7:14]
        right=np.asarray(self.policy.infer({"state":clean_state,"images":images})["actions"],dtype=np.float32)
        if right.shape!=(30,7) or not np.isfinite(right).all():raise ValueError("Invalid right-only action")
        raw_right=right.copy()
        settings=None
        details={}
        if self.settings_path is not None:
            from optional_topp import load_settings,retime
            settings=load_settings(self.settings_path)
            if settings["enabled"]:
                if observation.get("_phase_topp_native_prefix")!=self.native_prefix:
                    raise ValueError("Use phase-TOPP robot profile with matching native prefix")
                right,details=retime(right[:self.native_prefix],state[7:14],settings)
                details.update(native_action_prefix=self.native_prefix,execution_points=len(right),
                    prefix_mode="native_phase_preserved",native_endpoint_error=float(np.max(abs(right[-1]-raw_right[self.native_prefix-1]))) if raw_right is not None else None)
                print("RIGHT_TOPP "+json.dumps(details),flush=True)
        wire=np.zeros((len(right),14),np.float32);wire[:,7:14]=right
        result=dict(actions=wire,timing=dict(mode="topp" if details else "native",control_hz=30.,steps=len(right),
            denoising_steps=10,resampled=bool(details),**(details or {"topp_applied":False})))
        if self.recorder is not None:
            self.recorder.save(state,images,raw_right,wire,result["timing"],settings)
        return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8004)
    p.add_argument("--topp-config",default=str(pathlib.Path(__file__).with_name("topp.json")))
    p.add_argument("--native-action-prefix",type=int,default=27)
    p.add_argument("--diagnostics-dir",default=None)
    p.add_argument("--run-dir",type=pathlib.Path,required=True)
    p.add_argument("--checkpoint",type=pathlib.Path,required=True)
    p.add_argument("--checkpoint-id",default=os.environ.get("COBOT_CHECKPOINT_ID","right-only-8999"))
    p.add_argument("--smoke-only",action="store_true");a=p.parse_args()
    from optional_topp import load_settings
    settings=load_settings(a.topp_config)
    from cobot_right21_per_step_fresh10k import config
    from openpi.policies import policy_config
    from openpi.training.cobot_magic_hdf5_dataset import CobotMagicHDF5Dataset
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    manifest=json.loads((a.run_dir/"manifest.json").read_text());setup=config(a.run_dir,manifest)
    assert setup.name==CONFIG and setup.model.right_only
    assert a.checkpoint.is_dir()
    policy=CobotPolicy(policy_config.create_trained_policy(setup,a.checkpoint,sample_kwargs={"num_steps":10}),a.topp_config,native_prefix=a.native_action_prefix,checkpoint_id=a.checkpoint_id)
    ds=CobotMagicHDF5Dataset(manifest["dataset"],action_horizon=30,episode_indices=[0],cameras=CAMS)
    sample=ds[0];obs={"state":sample["observation.state"],"images":{k:sample["observation.images."+k] for k in CAMS}}
    from openpi_client.image_tools import resize_with_pad
    obs["images"]={k:resize_with_pad(v.transpose(1,2,0),224,224).transpose(2,0,1) for k,v in obs["images"].items()}
    obs["_phase_topp_native_prefix"]=a.native_action_prefix
    result=policy.infer(obs);ds.close()
    assert result["actions"].ndim==2 and result["actions"].shape[0]>=30 and result["actions"].shape[1]==14 and np.all(result["actions"][:,:7]==0)
    receipt={"checkpoint":a.checkpoint_id,"model_shape":[30,7],"wire_shape":list(result["actions"].shape),"timing":result["timing"],
             "left_wire_zero":True,"all_finite":True,"robot_commands":0}
    if a.diagnostics_dir:
        from diagnostics import Recorder
        policy.recorder=Recorder(a.diagnostics_dir,policy.metadata)
    print(json.dumps(receipt),flush=True)
    print("RIGHT-ONLY BEST8999 READY port="+str(a.port)+" model=30x7 TOPP="+str(settings["enabled"])+" settings="+a.topp_config,flush=True)
    if not a.smoke_only:WebsocketPolicyServer(policy,host="127.0.0.1",port=a.port,metadata=policy.metadata).serve_forever()
if __name__=="__main__":main()
