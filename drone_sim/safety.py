"""Safety layer (22/12/2026). It sits AFTER the mission logic and may change or replace its command.
It trusts raw sensors (ToF, attitude, time stamps) more than the estimator, so that one wrong estimate is not
enough to break the drone. All rules are off with --no-safety.

  rule            what it protects from
  floor           never lower than h_min above whatever is below, unless a landing on the pad is in progress
  robot           no low flight beside the GO2 (legs, head): climb first
  ceiling / blind too high, or no ToF at all in the air: come down slowly
  leash           never further than 2.5 m from where the robot was last seen
  link            no camera frames: hover, then land
  budget          battery: before the time runs out, land by itself on the floor
  go-arounds      after n failed touchdowns do not insist: land on the floor
  tumble / impact motors off at once
LAND = move away from the robot, stop, descend on the ToF, cut the motors at touchdown.
Heights here are ToF heights (above the surface under the drone)."""
import numpy as np


class ToFCheck:
    """A live laser sensor always jitters by some mm. The same value for 0.15 s = frozen sensor -> treat as dead
    (and the estimator forgets those samples, see rollback)."""

    def __init__(self, n=15, eps=5e-4):
        self.n, self.eps, self.buf, self.dead = n, eps, [], False

    def __call__(self, tof):
        self.buf = (self.buf + [np.nan if tof is None else tof])[-self.n:]
        a = np.array(self.buf)
        self.dead = len(a) == self.n and bool(np.isfinite(a).all()) and float(np.ptp(a)) < self.eps
        return None if self.dead else tof


class Descent:
    """Blind vertical descent on the ToF (the same few lines run on the PC and in the onboard app). If the floor
    suddenly comes > 15 cm closer, the robot has walked under us: climb a little and LEAVE sideways. Waiting does not
    work: over its back the flow camera sees the back standing still, so we would travel along with it."""

    def __init__(self, jump=0.15, t_wait=10.0):
        self.jump, self.t_wait, self.buf, self.t_block, self.n = jump, t_wait, [], None, 0
        self.h_ok, self.t_ok, self.t_free = None, -1.0, -9.0

    def sideways(self, t, u=None, v=0.5):
        """Horizontal velocity: leave while the robot is under us and for 0.8 s after its edge; try another direction
        every 2.5 s (the robot may be walking the same way)."""
        if self.t_block is None and t - self.t_free > 0.8:
            return np.zeros(2)
        u = np.array([1.0, 0.0]) if u is None or not np.any(u) else np.asarray(u, float)
        k = 0 if self.t_block is None else int((t - self.t_block) / 2.5) % 4
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[k]
        return v * np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])

    @property
    def blocked(self):
        """The robot is right under us: whatever the ToF says, this is not a touchdown."""
        return self.t_block is not None

    def __call__(self, t, h, v_slow=-0.15, v_fast=-0.3, v_blind=-0.25):
        if h is None:
            if self.h_ok is not None and t - self.t_ok < 0.3 and self.h_ok > 0.10:
                h = 0.0                                # 30 cm, then nothing: something is closer than the 3 cm limit
            elif self.t_block is not None and t - self.t_block < 1.0:
                return 0.3
            else:
                self.buf = []
                return v_blind
        else:
            self.h_ok, self.t_ok = h, t
        old = self.buf[0] if self.buf else h
        self.buf = (self.buf + [h])[-4:]
        if old - h > self.jump and self.n < 4:
            self.t_block, self.buf, self.n = t, [h], self.n + 1
        elif h - old > self.jump and self.t_block is not None:
            self.t_block, self.buf, self.t_free = None, [h], t
        if self.t_block is None and t - self.t_free < 0.8:
            return 0.0
        if self.t_block is not None:
            if t - self.t_block < self.t_wait:
                return 0.3 if h < 0.5 else 0.0
            self.t_block = None
        return v_fast if h > 0.5 else v_slow


def exit_direction(rel, v_rob):
    """Horizontal unit vector that leaves the robot: away from it and behind its motion."""
    d = float(np.linalg.norm(rel))
    u = rel / max(d, 1e-3)
    if v_rob is not None and np.linalg.norm(v_rob) > 0.1:
        u = u - 1.5 * v_rob / np.linalg.norm(v_rob)
    n = np.linalg.norm(u)
    return u / n if n > 0.1 else np.array([1.0, 0.0])


class Safety:
    def __init__(self, h_min=0.35, ceiling=2.7, leash=2.5, t_link_hold=1.5, t_link_land=5.0, t_budget=165.0,
                 max_goaround=4, clear_robot=1.0, v_clear=0.45, tilt_max_deg=60.0):
        self.h_min, self.ceiling, self.leash = h_min, ceiling, leash
        self.home, self.exit, self.exit_cam, self.retreated = None, None, None, False
        self.t_link_hold, self.t_link_land, self.t_budget = t_link_hold, t_link_land, t_budget
        self.max_goaround, self.clear_robot, self.v_clear = max_goaround, clear_robot, v_clear
        self.c_tilt = np.cos(np.radians(tilt_max_deg))
        self.mode, self.reason, self.t_mode = "OK", None, 0.0
        self.t_tof = 0.0; self.h_last = 0.0; self.n_tilt = 0; self.airborne = False
        self.counts = {}
        self.dir, self.descent = None, Descent()
        self.n_low, self.press, self.t_press, self.n_firm = 0, None, 0.0, 0

    def _note(self, k):
        self.counts[k] = self.counts.get(k, 0) + 1

    def _land(self, t, why):
        if self.mode == "OK":
            self.mode, self.reason, self.t_mode = "CLEAR", why, t

    def step(self, t, v, yaw_rate, m, pos, h, r22, t_frame, impact=False, on_ground=False, support=0.0):
        """v: commanded velocity (3,), m: LandingMission, pos: own estimate, h: ToF height or None, r22: cos(tilt),
        t_frame: time of the last camera frame. Returns (v, yaw_rate, cut)."""
        v = np.array(v, float)
        if h is not None:
            self.t_tof, self.h_last = t, h
            self.airborne |= h > 0.25
        if self.mode == "CUT":
            return np.zeros(3), 0.0, True
        # ---- tumble: motors off (the firmware waits 1 s at > 60 deg; the propellers break before that)
        self.n_tilt = self.n_tilt + 1 if r22 < self.c_tilt else 0
        if self.airborne and self.n_tilt >= 5:
            self.mode, self.reason = "CUT", "tumble"
            return np.zeros(3), 0.0, True
        if m.state == "TAKEOFF" or not self.airborne:
            return v, yaw_rate, False

        rel, near = None, False                         # robot, if we have a recent idea where it is
        lost = t - m.t_last_meas
        if m.kf.ready and lost < 8.0:
            pr, vr = m.kf.predict(t)
            rel, h_pad, v_rob = pos[:2] - pr[:2], pos[2] - pr[2], np.asarray(vr[:2], float)
            d = float(np.linalg.norm(rel))
            near = lost < 3.0
        # sent along with every setpoint, for the onboard app: which way to leave if the radio dies now
        self.exit = exit_direction(rel, v_rob) if rel is not None and d < 1.0 else None
        if self.exit is None and m.coarse is not None and t - m.t_coarse < 3.0:      # seen by the CNN only
            rc = pos[:2] - np.asarray(m.coarse, float)[:2]
            if np.linalg.norm(rc) < 1.5:
                self.exit = exit_direction(rc, None)
        landing = near and d < 0.20 and m.state in ("TRACK", "BLIND", "GOAROUND")

        gap = t - t_frame
        if gap < 0.7:                                   # the last direction that we still trust
            self.exit_cam, self.retreated = self.exit, False

        # ---- reasons to give up the mission
        final = m.state == "BLIND" or (landing and h_pad < 0.3)
        if t > self.t_budget and not final:
            self._land(t, "budget")
        if m.n_goaround >= self.max_goaround and m.state != "GOAROUND" and not final:
            self._land(t, "go-arounds")
        if gap > self.t_link_land:
            self._land(t, "camera link")
        if h is None and t - self.t_tof > 0.5 and not (landing and self.h_last < 0.06):
            self._land(t, "ToF dead")
        if self.mode != "OK":
            self.light, self.support, self.bump = on_ground and t - self.t_tof > 0.5 and t - self.t_mode > 0.8, support, impact
            over = near and d < 0.6 and h_pad < 0.9
            return self._landing(t, v, pos, h, rel if near or lost < 8.0 else None, v_rob if rel is not None else None, over)

        hold = max(self.t_link_hold, 4.5 * getattr(m, "T_frame", 0.1))      # a slow stream is not a dead one
        if gap > hold:                      # blind: do not follow a guess, wait higher up
            self._note("link hold")
            # over the robot "hover" means riding along on its back (flow), so first step aside for 2.5 s
            away = self.exit_cam is not None and gap < hold + 2.5
            v[:2] = self.v_clear * self.exit_cam if away else 0.0
            v[2] = 0.3 if (h is not None and h < 0.8) else 0.0
            yaw_rate = 0.0
            self.retreated |= away

        # ---- continuous limits
        if h is not None and not landing:
            if h < self.h_min:
                self._note("floor")
                v[2] = max(v[2], 0.3)
            elif v[2] < 0:
                v[2] = max(v[2], -1.5 * (h - self.h_min))
        if near and not landing and 0.15 < d < 0.6 and h_pad < 0.25:
            self._note("robot")
            v[2] = max(v[2], 0.3)
        if h is not None and h > self.ceiling and self.h_last > self.ceiling:
            self._note("ceiling")
            v[2] = min(v[2], -0.2)
        if h is None and t - self.t_tof > 0.1 and not (landing and self.h_last < 0.06):
            self._note("no ToF")                      # stop, wait half a second for it to come back, then land
            v[:] = 0.0
        # leash: the odometry drifts by metres in a minute (over the robot the camera of the Flow deck sees the robot,
        # not the floor), so a fence in odometry coordinates is meaningless. What we do know is how far we have flown
        # since we last saw the robot, which itself stays in the flying area.
        if lost < 0.5 or m.coarse is not None and t - m.t_coarse < 0.5:
            self.home = pos[:2].copy()
        if self.home is None:
            self.home = pos[:2].copy()
        e = pos[:2] - self.home
        d_h = float(np.linalg.norm(e))
        if m.state != "FREE" and d_h > self.leash and v[:2] @ e > 0:
            self._note("leash")
            v[:2] -= (v[:2] @ e) * e / d_h ** 2
        return v, yaw_rate, False

    def _landing(self, t, v, pos, h, rel, v_rob, over=False):
        """CLEAR: away from the robot, at a safe height -> DOWN: straight down on the ToF -> CUT."""
        if self.mode == "CLEAR":
            d = np.inf if rel is None or self.retreated else float(np.linalg.norm(rel))
            if self.dir is None:
                self.dir = exit_direction(rel, v_rob) if rel is not None else np.zeros(2)
            blind = h is None and t - self.t_tof > 0.3
            if d > (0.5 if blind else self.clear_robot) or t - self.t_mode > (2.0 if blind else 6.0):
                self.mode, self.t_mode = "DOWN", t
            else:
                up = (0.3 if over else 0.0) if blind else (0.4 if (h is None or h < 0.8) else 0.0)
                fast = self.v_clear if h is None or h > 0.3 else 0.15
                return np.r_[fast * self.dir, up], 0.0, False
        # touchdown: ToF under its 3 cm limit for 0.1 s after having been low; without a ToF, low thrust and no motion
        vz = self.descent(t, h, v_blind=-0.15 if self.h_last < 0.1 else -0.25)
        self.n_low = self.n_low + 1 if not self.descent.blocked and ((h is None and self.h_last < 0.06) or (h is not None and h < 0.03)) else 0
        if self.press is None and self.light and t > self.t_press + 1.0:
            self.press, self.n_firm = t, 0             # maybe down: press gently and see if we move
        hit = False
        if self.press is not None:
            self.n_firm = self.n_firm + 1 if self.support > 1.0 else 0
            hit = self.n_firm >= 15
            if t - self.press > 1.0:
                self.press, self.t_press = None, t       # we did move: still in the air
        if self.n_low >= 10 or hit or (self.h_last < 0.06 and self.bump and not self.descent.blocked):
            self.mode = "CUT"
            return np.zeros(3), 0.0, True
        return np.r_[self.descent.sideways(t, self.dir), vz if self.press is None else -0.6], 0.0, False
