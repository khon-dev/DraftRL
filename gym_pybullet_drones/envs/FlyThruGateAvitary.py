import os
import numpy as np
import pybullet as p
import pkg_resources

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class FlyThruGateAvitary(BaseRLAviary):
    """Single agent RL problem: fly through gates.

    Qo'shimcha bayroqlar (hammasi standart holatda ASL xatti-harakatni beradi):
      x_scale   : gate larning yon (x) siljishi, 0 = to'g'ri chiziq, 1 = to'liq trassa
      gate_w/h  : o'tish oynasining kengligi/balandligi (asl 2.0 x 1.0, haqiqiy teshik 1.0 x 0.5)
      obs_v2    : kengaytirilgan kuzatuv (54 ta son)
      n_gates   : nechta gate dan o'tgach epizod tugaydi (asl = 3, hammasi = 4)
      reward_v2 : yangi mukofot (x-xato potensiali, qiyshayish va o'tkazib yuborish jarimasi)
    reset(options={'start_gate': k}) epizodni k-gate oldidan boshlaydi (curriculum).
    """

    ################################################################################

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int=240,
                 ctrl_freq: int=30,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM,
                 x_scale: float=1.0,
                 gate_w: float=2.0,
                 gate_h: float=1.0,
                 obs_v2: bool=False,
                 reward_v2: bool=False,
                 n_gates: int=3
                 ):
        # super().__init__ dan OLDIN o'rnatilishi shart (BaseRLAviary ularni o'qiydi)
        self.EPISODE_LEN_SEC = 10
        self.x_scale = x_scale
        self.gate_w = gate_w
        self.gate_h = gate_h
        self.obs_v2 = obs_v2
        self.reward_v2 = reward_v2
        self.n_gates = n_gates          # nechta gate o'tilganda epizod muvaffaqiyatli tugaydi (1-4)
        super().__init__(drone_model=drone_model,
                         num_drones = 1,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act
                         )
        self.collide = False
        self.missed = False

    ################################################################################

    def _addObstacles(self):
        """Gate larni qo'shadi (joylashuvi x_scale ga bog'liq)."""
        super()._addObstacles()
        ys = [1, 3, 5, 6]
        xs = [0.0, 0.5, -0.5, -0.5]
        path = pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf')
        quat = p.getQuaternionFromEuler([0, 0, np.pi/2])
        ids = [p.loadURDF(path, [xs[k] * self.x_scale, ys[k], 0], quat,
                          physicsClientId=self.CLIENT) for k in range(4)]
        self.GATE_IDs = np.array(ids)

    ################################################################################

    def reset(self, seed=None, options=None):
        """options={'start_gate': k} -> epizod k-gate oldidan, tasodifiy tezlik bilan boshlanadi."""
        if not hasattr(self, '_START_XYZS'):
            self._START_XYZS = self.INIT_XYZS.copy()
        start_gate = (options or {}).get('start_gate', 0)
        if start_gate > 0:
            prev = self.racing_setup[start_gate - 1][0]        # oldingi gate markazi
            self.INIT_XYZS = np.array([[prev[0] + np.random.uniform(-0.2, 0.2),
                                        prev[1] + 0.2,
                                        self.h / 2 + self.offset + np.random.uniform(-0.05, 0.05)]])
        else:
            self.INIT_XYZS = self._START_XYZS.copy()

        obs, info = super().reset(seed=seed, options=options)
        self.collide = False
        self.missed = False
        if start_gate > 0:
            self.passing_flag = [i < start_gate for i in range(4)]
            vel = [np.random.uniform(-1.0, 1.5), np.random.uniform(1.0, 3.0), 0.0]
            p.resetBaseVelocity(self.DRONE_IDS[0], linearVelocity=vel, physicsClientId=self.CLIENT)
            self._updateAndStoreKinematicInformation()
        # asl BaseAviary.reset() boshlang'ich kuzatuvni eski passing_flag bilan hisoblaydi va
        # prev_pos ni yangilamaydi: ikkalasi shu yerda tuzatiladi
        self.prev_pos = self._getDroneStateVector(0)[:3]
        return self._computeObs(), info

    ################################################################################

    def _computeReward(self):
        return self._rewardV2() if self.reward_v2 else self._rewardOriginal()

    def _rewardOriginal(self):
        """Computes the current reward value.

        Returns
        -------
        float
            The reward.

        """
        state = self._getDroneStateVector(0)
        rpy = state[7:10]
        ang_vel=state[13:16]
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            cur_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - state[:3])
            prev_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - self.prev_pos)
            break
        self.prev_pos = state[:3]
        on_way_reward = prev_dist - cur_dist - 0.001 * np.linalg.norm(ang_vel)
        passing = False
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            if self.racing_setup[key][1][0] < state[0] < self.racing_setup[key][2][0] and \
                self.racing_setup[key][1][1] < state[1] < self.racing_setup[key][1][1] + 2*self.offset and \
                self.offset < state[2] < self.offset + self.h:
                passing = True
                self.passing_flag[i] = True
                break
        self.collide = False
        for i in range(4):
            contact_points = p.getContactPoints(bodyA=self.DRONE_IDS[0],
                       bodyB=self.GATE_IDs[i],
                       physicsClientId=self.CLIENT
                       )
            if len(contact_points) != 0:
                self.collide = True
                break
        if passing:
            print("passing")
            print(state[:3])
            print(self.passing_flag)
            reward = 10
        elif self.collide:
            print("collide")
            print(state[:3])
            reward = -10
        else:
            reward = on_way_reward

        return reward


    def _rewardV2(self):
        state = self._getDroneStateVector(0)
        pos, rpy = state[:3], state[7:10]
        vel, ang_vel = state[10:13], state[13:16]

        target = next((k for k in self.racing_setup if not self.passing_flag[k]), 3)
        gate_c = np.array(self.racing_setup[target][0])

        progress = np.linalg.norm(gate_c - self.prev_pos) - np.linalg.norm(gate_c - pos)
        lateral = abs(gate_c[0] - self.prev_pos[0]) - abs(gate_c[0] - pos[0])
        speed = np.linalg.norm(vel)
        shaping = (progress + 0.5 * lateral
                   - 0.001 * np.linalg.norm(ang_vel)
                   - 0.05 * max(0.0, speed - 2.5))
        self.prev_pos = pos

        passing = False
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            g = self.racing_setup[key]
            if g[1][0] < pos[0] < g[2][0] and \
               g[1][1] < pos[1] < g[1][1] + 2 * self.offset and \
               self.offset < pos[2] < self.offset + self.h:
                passing = True
                self.passing_flag[i] = True
                break

        self.missed = False
        if not passing and pos[1] > self.racing_setup[target][1][1] + 2 * self.offset:
            self.missed = True

        self.collide = False
        for i in range(4):
            if len(p.getContactPoints(bodyA=self.DRONE_IDS[0], bodyB=self.GATE_IDs[i],
                                      physicsClientId=self.CLIENT)) != 0:
                self.collide = True
                break

        if passing:
            print("passing")
            print(pos)
            print(self.passing_flag)
            return 10
        if self.collide:
            print("collide")
            print(pos)
            return -10
        if abs(rpy[0]) > 0.78 or abs(rpy[1]) > 0.78:
            return -10
        if self.missed:
            return -5
        return shaping

    ################################################################################
    def _computeTruncated(self):
        """Truncated: chegaradan chiqish, qiyshayish yoki vaqt tugashi.
        (asl koddagi state[3] xatosi state[2] ga tuzatilgan)"""
        state = self._getDroneStateVector(0)
        if (abs(state[0]) > self.w/2 + 0.5 + 2*self.offset or state[1] > [1, 3, 5, 6][self.n_gates - 1] + 1 or state[1] < -2 * self.offset \
        or state[2] > self.h + 2 * self.offset  # Truncate when the drone is too far away
        ):
            if self.passing_flag[0]:
                print('trucated')
                print(state[:3])
            return True
        if abs(state[7]) > 0.78 or abs(state[8]) > 0.78: # Truncate when the drone is too tilted
            if self.passing_flag[0]:
                print('trucated by tilted')
                print(state[:3])
            return True
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    def _computeTerminated(self):
        """Terminated: 3-gate o'tildi, to'qnashuv yoki (reward_v2 da) gate o'tkazib yuborildi."""
        if self.passing_flag[self.n_gates - 1] == True or self.collide == True or self.missed == True:
            return True
        else:
            return False

    ################################################################################

    def _computeInfo(self):
        """Computes the current info dict(s).

        Unused.

        Returns
        -------
        dict[str, int]
            Dummy value.

        """
        return {"answer": 42} #### Calculated by the Deep Thought supercomputer in 7.5M years

    ################################################################################

    def _clipAndNormalizeState(self,
                               state
                               ):
        """Normalizes a drone's state to the [-1,1] range.

        Parameters
        ----------
        state : ndarray
            (20,)-shaped array of floats containing the non-normalized state of a single drone.

        Returns
        -------
        ndarray
            (20,)-shaped array of floats containing the normalized state of a single drone.

        """
        MAX_LIN_VEL_XY = 3
        MAX_LIN_VEL_Z = 1

        MAX_XY = MAX_LIN_VEL_XY*self.EPISODE_LEN_SEC
        MAX_Z = MAX_LIN_VEL_Z*self.EPISODE_LEN_SEC

        MAX_PITCH_ROLL = np.pi # Full range

        clipped_pos_xy = np.clip(state[0:2], -MAX_XY, MAX_XY)
        clipped_pos_z = np.clip(state[2], 0, MAX_Z)
        clipped_rp = np.clip(state[7:9], -MAX_PITCH_ROLL, MAX_PITCH_ROLL)
        clipped_vel_xy = np.clip(state[10:12], -MAX_LIN_VEL_XY, MAX_LIN_VEL_XY)
        clipped_vel_z = np.clip(state[12], -MAX_LIN_VEL_Z, MAX_LIN_VEL_Z)

        if self.GUI:
            self._clipAndNormalizeStateWarning(state,
                                               clipped_pos_xy,
                                               clipped_pos_z,
                                               clipped_rp,
                                               clipped_vel_xy,
                                               clipped_vel_z
                                               )

        normalized_pos_xy = clipped_pos_xy / MAX_XY
        normalized_pos_z = clipped_pos_z / MAX_Z
        normalized_rp = clipped_rp / MAX_PITCH_ROLL
        normalized_y = state[9] / np.pi # No reason to clip
        normalized_vel_xy = clipped_vel_xy / MAX_LIN_VEL_XY
        normalized_vel_z = clipped_vel_z / MAX_LIN_VEL_XY
        normalized_ang_vel = state[13:16]/np.linalg.norm(state[13:16]) if np.linalg.norm(state[13:16]) != 0 else state[13:16]

        norm_and_clipped = np.hstack([normalized_pos_xy,
                                      normalized_pos_z,
                                      state[3:7],
                                      normalized_rp,
                                      normalized_y,
                                      normalized_vel_xy,
                                      normalized_vel_z,
                                      normalized_ang_vel,
                                      state[16:20]
                                      ]).reshape(20,)

        return norm_and_clipped

    ################################################################################

    def _clipAndNormalizeStateWarning(self,
                                      state,
                                      clipped_pos_xy,
                                      clipped_pos_z,
                                      clipped_rp,
                                      clipped_vel_xy,
                                      clipped_vel_z,
                                      ):
        """Debugging printouts associated to `_clipAndNormalizeState`.

        Print a warning if values in a state vector is out of the clipping range.

        """
        if not(clipped_pos_xy == np.array(state[0:2])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped xy position [{:.2f} {:.2f}]".format(state[0], state[1]))
        if not(clipped_pos_z == np.array(state[2])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped z position [{:.2f}]".format(state[2]))
        if not(clipped_rp == np.array(state[7:9])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped roll/pitch [{:.2f} {:.2f}]".format(state[7], state[8]))
        if not(clipped_vel_xy == np.array(state[10:12])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped xy velocity [{:.2f} {:.2f}]".format(state[10], state[11]))
        if not(clipped_vel_z == np.array(state[12])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped z velocity [{:.2f}]".format(state[12]))