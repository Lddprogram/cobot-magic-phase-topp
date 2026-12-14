# Cobot Magic right-arm Phase-TOPP deployment

This source snapshot contains the robot-side ROS executor and the inference-server adapter for an AgileX Cobot Magic right-arm deployment. The adapter accepts the right-only NIAF/Per-step policy's 30 targets, preserves the endpoint of the first 27 native targets when retiming is enabled, and passes all retimed samples to the robot at 30 Hz. The server and the client validate the native-prefix agreement.

| Entry point | Role |
| --- | --- |
| [Robot launcher](phase_topp/run_foreground.sh) | Loads the local ROS workspaces and starts the robot client. |
| [Robot executor](phase_topp/upstream_client.py) | Reads observations and publishes right-arm position commands. |
| [Phase broker](phase_topp/phase_broker.py) | Consumes complete retimed action chunks. |
| [Inference server](phase_topp/serve.py) | Adapts the right-arm policy to the 14-D wire format. |
| [Retiming and profile](phase_topp/optional_topp.py) | Applies the six-axis limits in [topp.json](phase_topp/topp.json). |

## Offline verification

Use Python 3.11. The following checks use a synthetic policy and require no ROS, GPU, robot, or checkpoint.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/undefeatedsoul/mobile-aloha-agilex.git ../mobile-aloha-agilex
git -C ../mobile-aloha-agilex checkout 57554b89cbc555aac2637aa626f190994a58b9ce
python phase_topp/prepare_vendor.py ../mobile-aloha-agilex
python -m pytest -q phase_topp/test_phase.py
```

The setup script verifies the upstream files and the Python 3.8 annotations patch against the existing deployment lock. The upstream client is obtained separately from the linked repository.

## Runtime inputs

For inference, use a compatible OpenPI/NIAF checkout with `cobot_right21_per_step_fresh10k.py`, the configuration `pi05_cobot_right21_niaf_right_only_es15_v1`, and a matching trained checkpoint. The run directory supplies `manifest.json` and access to its local sample data for the startup smoke check. The launcher checks the specified GPU and binds the service to loopback on port 8004 by default.

```bash
OPENPI_ROOT=/path/to/openpi bash phase_topp/serve_foreground.sh 0 \
  --run-dir /path/to/run --checkpoint /path/to/checkpoint --smoke-only
```

For the robot client, prepare the pinned upstream files on that host. Supply ROS Noetic camera and Piper driver setups through `COBOT_CAMERA_SETUP` and `COBOT_DRIVER_SETUP`. Set `COBOT_LEGACY_ROOT` to an existing robot-support workspace with `deploy/cobot_magic_niaf_topp`, which provides the ROS contract, right-arm feedback, and pose helper modules. Supply the calibrated local files through `COBOT_LEFT_REFERENCE` and `COBOT_RETURN_POSE`. Use `COBOT_ROBOT_PYTHON` for the ROS-compatible interpreter and `COBOT_POLICY_PORT` for the robot-side tunnel endpoint (default 18014). The server and client use the same `COBOT_CHECKPOINT_ID` (default `right-only-8999`) and native prefix (default 27). A live launch requires `--operator-confirmed`. A normal stop or an operator Ctrl+C may issue a saved-pose return after policy motion.

The device-specific robot driver workspace, calibration and pose files, checkpoint, training data, and live session logs are supplied separately. The included tests cover the execution protocol and retiming behavior with synthetic inputs.
