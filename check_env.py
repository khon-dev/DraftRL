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
ap.add_argument('--gate_w', type=float, default=2.0)
ap.add_argument('--gate_h', type=float, default=1.0)
ap.add_argument('--n_gates', type=int, default=3)
ap.add_argument('--obs_v2', action='store_true')
ap.add_argument('--reward_v2', action='store_true')
args = ap.parse_args()

env = FlyThruGateAvitary(gui=False, x_scale=args.x_scale, gate_w=args.gate_w, gate_h=args.gate_h,
                         obs_v2=args.obs_v2, reward_v2=args.reward_v2, n_gates=args.n_gates,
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


# 1b) o'tish oynasi o'lchami (haqiqiy teshik: 1.0 x 0.5, z 0.1-0.6)
print('\n[1b] O\'tish oynasi')
print(f'  w={env.w}, h={env.h}, offset={env.offset}  -> kenglik {env.w} m, z: {env.offset}..{env.offset + env.h}')
if abs(env.w - 2.0) < 1e-6 and abs(env.h - 1.0) < 1e-6:
    print('  => asl (keng) oyna')
elif abs(env.w - 1.0) < 1e-6 and abs(env.h - 0.5) < 1e-6:
    print('  => haqiqiy teshik o\'lchami')
else:
    print('  => oraliq o\'lcham')

# 2) kuzatuvdagi "slot"lar qaysi gate'larni ko'rsatadi
dim = np.asarray(obs).size
START, NSLOT = (15, 3) if dim == 54 else (12, 2)       # 54 = yangi kuzatuv (3 gate), 36 = eski (2 gate)


def slots(obs):
    o = np.asarray(obs).reshape(-1)
    pos = env._getDroneStateVector(0)[:3]
    res = []
    for s in range(START, START + 12 * NSLOT, 12):
        center = o[s:s + 12].reshape(4, 3).mean(axis=0) + pos
        d = [np.linalg.norm(np.array(env.racing_setup[k][0]) - center) for k in range(4)]
        k = int(np.argmin(d))
        res.append((k, d[k]))
    return res


print(f'\n[2] Kuzatuvdagi slotlar (o\'lcham {dim}, {NSLOT} ta gate ko\'rinadi)')
for flags in ([False] * 4, [True, False, False, False], [True, True, False, False]):
    env.passing_flag = list(flags)
    res = slots(env._computeObs())
    txt = ', '.join(f'slot {chr(65 + n)} = gate {k} (xato {e:.3f})' for n, (k, e) in enumerate(res))
    print(f'  o\'tilgan={flags[:3]} -> {txt}')

env.close()