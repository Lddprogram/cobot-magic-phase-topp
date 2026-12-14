"""Optional sampled right-arm TOPP. CPU only; no robot or model imports."""
import json
from pathlib import Path
import numpy as np


def load_settings(path):
    data = json.loads(Path(path).read_text())
    if set(data) != {'enabled', 'velocity_limits_rad_s', 'acceleration_limits_rad_s2'}:
        raise ValueError('Unknown or missing TOPP setting')
    if type(data['enabled']) is not bool:
        raise ValueError('enabled must be a JSON boolean')
    for key in ('velocity_limits_rad_s', 'acceleration_limits_rad_s2'):
        x = np.asarray(data[key], dtype=float)
        if x.shape != (6,) or not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError(key + ' requires six finite positive values')
    return data


def retime(right, state, settings):
    import toppra as ta
    from scipy.interpolate import PchipInterpolator
    from toppra.interpolator import AbstractGeometricPath
    right = np.asarray(right, dtype=float)
    state = np.asarray(state, dtype=float)
    if right.ndim != 2 or right.shape[1] != 7 or not 1 <= len(right) <= 30 or state.shape != (7,) or not np.isfinite(right).all() or not np.isfinite(state).all():
        raise ValueError('TOPP expects finite [1..30,7] actions and [7] measured state')
    q = np.vstack([state, right])
    s = np.linspace(0, 1, len(q))
    curve = PchipInterpolator(s, q, axis=0)

    class JointPath(AbstractGeometricPath):
        dof = property(lambda self: 7)
        path_interval = property(lambda self: np.array([0., 1.]))
        waypoints = property(lambda self: (s, np.column_stack([q[:, :6], s])))

        def __call__(self, x, order=0):
            x = np.asarray(x)
            phase = x if order == 0 else (np.ones_like(x) if order == 1 else np.zeros_like(x))
            return np.concatenate([curve(x, nu=order)[..., :6], phase[..., None]], axis=-1)

    v = np.asarray(settings['velocity_limits_rad_s'], dtype=float)
    a = np.asarray(settings['acceleration_limits_rad_s2'], dtype=float)
    if np.max(np.abs(np.diff(q[:, :6], axis=0))) < 1e-12:
        # No joint path to optimize; preserve gripper progression on native time.
        out=np.vstack([right,np.repeat(right[-1:],max(0,30-len(right)),axis=0)])
        return out.astype(np.float32), dict(topp_applied=True, stationary_joints=True,
                                              duration_seconds=len(right)/30., output_points=len(out))
    grid = np.linspace(0, 1, (len(q)-1)*30+1)
    constraints = [ta.constraint.JointVelocityConstraint(np.r_[v, 1.]),
                   ta.constraint.JointAccelerationConstraint(np.r_[a, 10.], discretization_scheme=ta.constraint.DiscretizationType.Interpolation)]
    # Virtual phase coordinate caps phase speed at native 1/s and acceleration at
    # 10/s2; avoids unbounded scalar speed on flat joint segments. Not a joint.
    problem = ta.algorithm.TOPPRA(constraints, JointPath(), gridpoints=grid, solver_wrapper='seidel',
                                 parametrizer='ParametrizeConstAccel')
    trajectory = problem.compute_trajectory(0, 0)
    if trajectory is None:
        raise ValueError('TOPP infeasible; no native-action fallback')
    duration = float(trajectory.duration)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid TOPP duration')
    # Reconstruct the public scalar speed solution so gripper uses identical phase.
    sd = np.asarray(problem.problem_data.sd_vec)
    dt = 2 * np.diff(grid) / np.maximum(sd[:-1] + sd[1:], 1e-15)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError('Invalid phase timing')
    t = np.r_[0., np.cumsum(dt)]
    acc = np.diff(sd) / dt

    def evaluate(times, scale):
        z = np.minimum(np.asarray(times) / scale, t[-1])
        i = np.clip(np.searchsorted(t, z, side='right')-1, 0, len(dt)-1)
        elapsed = z - t[i]
        phase = np.clip(grid[i] + sd[i]*elapsed + .5*acc[i]*elapsed**2, 0, 1)
        speed = (sd[i]+acc[i]*elapsed) / scale
        acceleration = acc[i] / scale**2
        return (curve(phase), curve(phase, 1)[..., :6]*speed[..., None],
                curve(phase, 2)[..., :6]*speed[..., None]**2 + curve(phase, 1)[..., :6]*acceleration[..., None])

    # Verify both sides of each solver segment; uniformly dilate time if needed.
    dense = np.unique(np.r_[np.linspace(0, t[-1], 24001), t,
                              np.clip(t-1e-9, 0, t[-1]), np.clip(t+1e-9, 0, t[-1])])
    _, vel, acl = evaluate(dense, 1.)
    scale = max(1., float(np.max(abs(vel)/v)), float(np.sqrt(np.max(abs(acl)/a)))) * 1.02
    duration = float(t[-1]*scale)
    n = max(30, int(np.ceil(duration*30))+1)
    if n > 6000:
        raise ValueError('TOPP exceeds 6000 fixed-clock samples')
    times = np.arange(n)/30.
    out, _, _ = evaluate(times, scale)
    out[times >= duration] = q[-1]
    # Include the held endpoint when checking discrete acceleration.
    check = np.vstack([q[0, :6], out[:, :6], out[-1:, :6]])
    sv = float(np.max(abs(np.diff(check, axis=0)*30)/v))
    sa = float(np.max(abs(np.diff(check, n=2, axis=0)*900)/a))
    _, vel, acl = evaluate(dense*scale, scale)
    vr = float(np.max(abs(vel)/v)); ar = float(np.max(abs(acl)/a))
    if not np.isfinite(out).all() or max(vr, ar, sv, sa) > 1.001:
        raise ValueError(f'TOPP numeric check failed: {vr}, {ar}, {sv}, {sa}')
    return out.astype(np.float32), dict(topp_applied=True, duration_seconds=duration,
        output_points=n, velocity_ratio=vr, acceleration_ratio=ar,
        sampled_velocity_ratio=sv, sampled_acceleration_ratio=sa,
        interpolation='pchip', boundary='stop', current_state_anchor=True,
        gripper='same_phase_unconstrained', time_dilation=scale)
