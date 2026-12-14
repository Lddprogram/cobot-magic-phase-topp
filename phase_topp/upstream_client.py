"""Pinned upstream pi Runtime/position execution, with right-only I/O and return.

Hardware imports are lazy. Running --help or importing this module creates no
ROS node, publisher, SDK object, CAN socket or policy connection.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKPOINT = 'right-only-8999'
CONFIG = 'pi05_cobot_right21_niaf_right_only_es15_v1'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def install_vendor(root=ROOT):
    root = Path(root)
    package = root / 'vendor' / 'mobile_aloha_agilex'
    lock = json.loads((root / 'upstream-lock.json').read_text())
    for item in lock['files']:
        path = package / item['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['deployed_sha256']:
            raise RuntimeError('Pinned upstream file changed: ' + str(path))
    client = package / 'packages' / 'openpi-client' / 'src'
    sys.path[:0] = [str(client), str(package.parent)]
    for name, expected in [('openpi_client', client), ('mobile_aloha_agilex', package.parent)]:
        loaded = sys.modules.get(name)
        if loaded is not None and expected not in Path(loaded.__file__).resolve().parents:
            raise RuntimeError('Another copy was imported before the pinned package: ' + name)
    return lock


def validate_metadata(metadata, action_horizon):
    required = dict(config=CONFIG, checkpoint=CHECKPOINT, state_dim=14, action_dim=14,
                    model_action_horizon=30, action_representation='absolute_joint_absolute_gripper')
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError('Unexpected pi05 server {}: {!r}'.format(key, metadata.get(key)))
    available = metadata.get('execution_horizon', metadata.get('native_action_horizon', 30))
    if not isinstance(available, int) or not 1 <= action_horizon <= available:
        raise ValueError('action_horizon must fit the returned server chunk ({} points)'.format(available))
    return available


class OperatorStop(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__('operator signal {}'.format(signum))
        self.signum = signum


def interrupt(signum, frame):
    raise OperatorStop(signum)


class RecordingPolicy:
    """Record the complete response; upstream Broker alone selects its prefix."""
    def __init__(self, policy, output, horizon, evidence):
        self.policy, self.output, self.horizon, self.evidence = policy, Path(output), horizon, evidence
        self.requests = 0

    def reset(self):
        self.policy.reset()

    def infer(self, observation):
        self.requests += 1
        self.evidence['policy_requests_started'] = self.requests
        started = time.monotonic()
        result = self.policy.infer(observation)
        actions = np.asarray(result['actions'])
        if (actions.ndim != 2 or actions.shape[1] != 14 or len(actions) < self.horizon
                or not np.isfinite(actions).all()):
            raise ValueError('Expected finite actions[H,14] with H >= action_horizon')
        arrays = dict(state=np.asarray(observation['state']), actions=actions)
        arrays.update({name: np.asarray(observation['images'][name]) for name in CAMERAS})
        path = self.output / ('request-{:06d}.npz'.format(self.requests))
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        self.evidence['policy_responses_saved'] = self.requests
        self.evidence['last_response_shape'] = list(actions.shape)
        self.evidence['last_request_seconds'] = time.monotonic() - started
        print('PI05_REPO_REQUEST {} response={} execute={}'.format(
            self.requests, list(actions.shape), self.horizon), flush=True)
        return result


def io_class():
    """Use the original image callbacks, image decoder and publisher method."""
    from mobile_aloha_agilex.robot_utils import RosOperator, get_arguments

    class NoLeftOutput:
        def publish(self, message):
            # The original paired publish function reaches this in-memory sink.
            # No ROS publisher, left subscriber, left SDK or left CAN is created.
            pass

    class CheckedRightPublisher:
        def __init__(self, actual, owner):
            self.actual, self.owner = actual, owner

        def publish(self, message):
            owner = self.owner
            measured, status, _ = owner.feedback.read()
            if self.actual.get_num_connections() != 1:
                raise RuntimeError('Right command connection lost or duplicated')
            owner.evidence['publish_attempts'] += 1
            self.actual.publish(message)
            key = 'policy_actions_sent' if owner.phase == 'policy' else 'return_actions_sent'
            owner.evidence[key] += 1
            owner.trace.write(json.dumps(dict(wall_time=time.time(), phase=owner.phase,
                target=list(message.position), measured=measured.tolist(), status=status)) + '\n')

    class RightOnlyIO(RosOperator):
        def __init__(self, rospy, feedback, left, evidence, trace):
            from sensor_msgs.msg import Image, JointState
            self.rospy, self.feedback, self.left = rospy, feedback, np.asarray(left).copy()
            self.evidence, self.trace, self.phase = evidence, trace, 'policy'
            self.args = get_arguments()
            self.init()  # Original queue/CvBridge initialization; no init_ros().
            self.handles = []
            self.actual = None
            try:
                self.puppet_arm_left_publisher = NoLeftOutput()
                self.actual = rospy.Publisher(self.args.puppet_arm_right_cmd_topic, JointState, queue_size=10)
                self.puppet_arm_right_publisher = CheckedRightPublisher(self.actual, self)
                for topic, callback in [(self.args.img_front_topic, self.img_front_callback),
                                        (self.args.img_left_topic, self.img_left_callback),
                                        (self.args.img_right_topic, self.img_right_callback)]:
                    self.handles.append(rospy.Subscriber(topic, Image, callback, queue_size=1,
                                                       tcp_nodelay=True, buff_size=16*1024*1024))
                deadline = time.monotonic() + 5
                while not rospy.is_shutdown():
                    feedback.read()
                    if (self.actual.get_num_connections() == 1 and self.img_front_deque
                            and self.img_left_deque and self.img_right_deque):
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Waiting for existing right driver and three cameras')
                    time.sleep(.01)
                if rospy.is_shutdown():
                    raise RuntimeError('ROS shutdown')
            except BaseException:
                self.close()
                raise

        def observation(self):
            if self.rospy.is_shutdown():
                raise RuntimeError('ROS shutdown')
            right, _, _ = self.feedback.read()
            images = self.get_images_only()  # Unmodified upstream passthrough decoding.
            if images is None:
                raise RuntimeError('Three camera images unavailable')
            return dict(qpos=np.r_[self.left, right].astype(np.float32),
                        images=dict(zip(CAMERAS, images)))

        def close(self):
            for handle in self.handles:
                handle.unregister()
            self.handles = []
            if self.actual is not None:
                self.actual.unregister()
                self.actual = None

    return RightOnlyIO


def environment(io):
    import dm_env
    from mobile_aloha_agilex.real_env import RealEnv
    from mobile_aloha_agilex.env import AlohaRealEnvironment

    class RightOnlyRealEnv(RealEnv):
        def __init__(self):
            # Skip the dual-arm constructor; retain the original step method.
            self.ros_operator = io
            self._control_mode = 'position'
            self._mit_controller = None
            self._timeline_recording_enabled = False

        def get_observation(self):
            return io.observation()

        def get_reward(self):
            return 0

        def reset(self):
            # Runtime calls reset at episode boundaries. Startup is observation
            # only; the operator's physical return is handled once in finally.
            return dm_env.TimeStep(dm_env.StepType.FIRST, 0, None, self.get_observation())

        def close(self):
            io.close()

    class RightOnlyEnvironment(AlohaRealEnvironment):
        def __init__(self):
            self._env = RightOnlyRealEnv()
            self._render_height = self._render_width = 224
            self._control_mode = 'position'
            self._ts = None

    return RightOnlyEnvironment()


def return_saved_pose(io, target_arm, seconds, evidence):
    # A finite return trajectory, never a filter on model targets.
    io.feedback.allow_standby = False
    current, _, _ = io.feedback.read()
    target = np.r_[target_arm, current[6]]
    io.phase = 'return'
    evidence['return_attempted'] = True
    evidence['return_target'] = target.tolist()
    rate = io.rospy.Rate(30)
    print('RETURNING_SAVED_RIGHT_POSE; Ctrl+C stops return', flush=True)
    for point in np.linspace(current, target, int(round(seconds * 30)) + 1):
        io.puppet_arm_publish(io.left.tolist(), point.tolist())
        rate.sleep()
    for _ in range(15):
        io.puppet_arm_publish(io.left.tolist(), target.tolist())
        rate.sleep()
    final, _, _ = io.feedback.read()
    error = float(np.max(np.abs(final[:6] - target_arm)))
    evidence.update(return_commands_completed=True, return_error_rad=error,
                    return_completed=error <= .05, return_acceptance_is_diagnostic_only=True)


def run(args, *, policy_factory=None):
    lock = install_vendor()
    sys.path.append(str(Path(args.legacy_root) / 'deploy' / 'cobot_magic_niaf_topp'))
    sdk_imports = Path(args.legacy_root) / 'runtime/piper-sdk-062-uv/lib/python3.8/site-packages'
    if sdk_imports.is_dir():
        # Reuse the existing SDK only for upstream's optional MIT import.
        # Position mode never constructs it; do not alter either uv environment.
        sys.path.append(str(sdk_imports))
    from openpi_client.action_chunk_broker import ActionChunkBroker
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    from openpi_client.runtime.runtime import Runtime
    from openpi_client.runtime.agents.policy_agent import PolicyAgent
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    evidence = dict(started_at=datetime.now().astimezone().isoformat(),
        mode='pi05_upstream_right_position', upstream_commit=lock['commit'], action_horizon=args.action_horizon,
        policy_actions_sent=0, return_actions_sent=0, publish_attempts=0, left_commands_sent=0,
        left_can_opened=False, policy_requests_started=0, policy_responses_saved=0,
        session_time_limit=None, inference_count_limit=None, startup_pose_matching=False,
        return_attempted=False, return_completed=False, checkpoint_modified=False,
        task_success='operator_evaluation_required')
    policy = feedback = io = env = None
    interrupted_by_operator = False
    rc = 0
    trace = (output / 'trace.jsonl').open('x', buffering=1)
    numbers = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, 'SIGHUP'):
        numbers.append(signal.SIGHUP)
    old_handlers = {number: signal.signal(number, interrupt) for number in numbers}
    try:
        factory = WebsocketClientPolicy if policy_factory is None else policy_factory
        policy = factory(args.host, args.port)
        metadata = policy.get_server_metadata()
        available = validate_metadata(metadata, args.action_horizon)
        evidence['server_metadata'] = metadata
        if available != 30:
            print('Server currently exposes {} points; start the full30 server for all model points'.format(available), flush=True)
        import rospy
        import robot_motion_session as session
        import right_only_core as core
        from right_only_robot import Feedback
        left, left_record = core.load_reference(args.left_reference)
        saved = json.loads(Path(args.return_pose).read_text())
        target = np.asarray(saved['right_joint_targets_mdeg'], dtype=np.float64) / core.FACTOR
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError('Expected six finite saved right-arm joint positions')
        evidence.update(left_state_reference=left_record, return_pose_file=str(args.return_pose),
                        saved_return_arm_rad=target.tolist())
        rospy.init_node('pi05_upstream_right', anonymous=True, disable_signals=True)
        node = core.validate_contract(session.read_command_contract(), rospy.get_param, recovery=False)
        feedback = Feedback(node, recovery=False, guard_external_can=False, allow_standby=True)
        feedback.read()
        io = io_class()(rospy, feedback, left, evidence, trace)
        env = environment(io)
        recording = RecordingPolicy(policy, output, args.action_horizon, evidence)
        broker = ActionChunkBroker(recording, action_horizon=args.action_horizon, chunk_sleep=0)
        runner = Runtime(environment=env, agent=PolicyAgent(broker), subscribers=[],
                         max_hz=30, num_episodes=1, max_episode_steps=0)
        print('UPSTREAM POSITION READY: first {} points per request; no startup motion or run limit'.format(args.action_horizon), flush=True)
        runner.run()
    except BaseException as exc:
        interrupted_by_operator = isinstance(exc, OperatorStop) and exc.signum == signal.SIGINT
        evidence.update(error_type=type(exc).__name__, error=str(exc))
        rc = 130 if isinstance(exc, KeyboardInterrupt) else 2
    finally:
        if io is not None and evidence['policy_actions_sent'] and (rc == 0 or interrupted_by_operator):
            evidence['return_trigger'] = 'ctrl_c' if interrupted_by_operator else 'completed'
            try:
                return_saved_pose(io, target, args.return_seconds, evidence)
            except (Exception, KeyboardInterrupt) as exc:
                evidence['return_error'] = '{}: {}'.format(type(exc).__name__, exc)
                rc = rc or (130 if isinstance(exc, KeyboardInterrupt) else 2)
        for resource in (env if env is not None else io, feedback):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    evidence.setdefault('cleanup_errors', []).append(str(exc))
        if policy is not None and hasattr(policy, '_ws'):
            try:
                policy._ws.close()
            except Exception as exc:
                evidence.setdefault('cleanup_errors', []).append(str(exc))
        trace.close()
        for number, handler in old_handlers.items():
            signal.signal(number, handler)
        evidence['finished_at'] = datetime.now().astimezone().isoformat()
        (output / 'session.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
        print('PI05_UPSTREAM_RESULT=' + str((output / 'session.json').resolve()), flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operator-confirmed', action='store_true', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18013)
    parser.add_argument('--action-horizon', type=int, default=7)
    parser.add_argument('--return-seconds', type=float, default=3.)
    parser.add_argument('--legacy-root', required=True)
    parser.add_argument('--left-reference', required=True)
    parser.add_argument('--return-pose', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    if args.action_horizon < 1 or not math.isfinite(args.return_seconds) or args.return_seconds <= 0:
        parser.error('Expected positive action count and finite return duration')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
