"""
Muhit tekshiruvi: policy ko'radigan gate'lar haqiqiy gate'lar bilan mos keladimi?
 
    python check_env.py                 # x_scale=1.0
    python check_env.py --x_scale 0.0
"""
import argparse
 
import numpy as np
import pybullet as p
 
from gym_pybullet_drones.envs.FlyThruGateAvitary import FlyThruGateAvitary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType
 
ap = argparse.ArgumentParser()
ap.add_argument('--x_scale', type=float, default=1.0)
ap.add_argument('--gate_w', type=float, default=1.0)
ap.add_argument('--gate_h', type=float, default=0.5)
args = ap.parse_args()
 
env = FlyThruGateAvitary(gui=False, x_scale=args.x_scale, gate_w=args.gate_w, gate_h=args.gate_h,
                         obs=ObservationType('kin'), act=ActionType('rpm'))
obs, _ = env.reset(seed=42, options={})
print('obs shape:', np.asarray(obs).shape)
 
# 1) policy ko'radigan gate markazi (racing_setup) va PyBullet dagi haqiqiy joy
print('\n[1] Gate markazlari: racing_setup (policy) vs PyBullet (haqiqiy)')
all_ok = True
for k in range(4):
    c = env.racing_setup[k][0]
    pb = p.getBasePositionAndOrientation(int(env.GATE_IDs[k]), physicsClientId=env.CLIENT)[0]
    ok = abs(c[0] - pb[0]) < 1e-3 and abs(c[1] - pb[1]) < 1e-3
    all_ok &= ok
    aabb = p.getAABB(int(env.GATE_IDs[k]), physicsClientId=env.CLIENT)
    print(f'  gate {k}: policy=({c[0]:+.2f}, {c[1]:.2f})  pybullet=({pb[0]:+.2f}, {pb[1]:.2f})  '
          f'{"OK" if ok else "<-- MOS EMAS"}  | haqiqiy o\'lcham x:[{aabb[0][0]:+.2f},{aabb[1][0]:+.2f}] '
          f'y:[{aabb[0][1]:.2f},{aabb[1][1]:.2f}] z:[{aabb[0][2]:.2f},{aabb[1][2]:.2f}]')
print('  =>', 'hammasi mos' if all_ok else 'MOS EMAS: racing_setup va _addObstacles bir xil x ishlatmayapti')
 
 
# 1b) policy o'ylagan teshik o'lchami vs haqiqiy teshik (tinker.obj dan: 1.0 x 0.5, z 0.1-0.6)
REAL_W, REAL_H, REAL_OFF = 1.0, 0.5, 0.1
print('\n[1b] Teshik o\'lchami: policy vs haqiqiy')
print(f'  policy: w={env.w}, h={env.h}, offset={env.offset}  -> kenglik {env.w} m, z: {env.offset}..{env.offset + env.h}')
print(f'  haqiqiy: w={REAL_W}, h={REAL_H}, offset={REAL_OFF} -> kenglik {REAL_W} m, z: {REAL_OFF}..{REAL_OFF + REAL_H}')
size_ok = abs(env.w - REAL_W) < 1e-6 and abs(env.h - REAL_H) < 1e-6 and abs(env.offset - REAL_OFF) < 1e-6
print('  =>', 'OK' if size_ok else 'MOS EMAS: BaseRLAviary.py da self.w = 1.0 va self.h = 0.5 qiling')
 
# 2) kuzatuvdagi ikki "slot" qaysi gate'larni ko'rsatadi
def slots(obs):
    o = np.asarray(obs).reshape(-1)
    pos = env._getDroneStateVector(0)[:3]
    res = []
    for s in (12, 24):
        center = o[s:s + 12].reshape(4, 3).mean(axis=0) + pos
        d = [np.linalg.norm(np.array(env.racing_setup[k][0]) - center) for k in range(4)]
        k = int(np.argmin(d))
        res.append((k, d[k]))
    return res
 
 
print('\n[2] Kuzatuvdagi slotlar (qaysi gate ko\'rinyapti)')
for flags in ([False] * 4, [True, False, False, False], [True, True, False, False]):
    env.passing_flag = list(flags)
    (ka, ea), (kb, eb) = slots(env._computeObs())
    print(f'  o\'tilgan={flags[:3]} -> slot A = gate {ka} (xato {ea:.3f}), slot B = gate {kb} (xato {eb:.3f})')
 
env.close()
 