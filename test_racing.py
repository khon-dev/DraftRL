"""
Drone racing PPO — sinov skripti.

Ishga tushirish:
    python test_racing.py                                   # log_dir/racing3/best.pth, GUI bilan, 5 epizod
    python test_racing.py --ckpt log_dir/racing2/98135_ppo_drone.pth   # eski formatdagi checkpoint ham ishlaydi
    python test_racing.py --no_gui --episodes 50            # tez statistik baholash
    python test_racing.py --stochastic                      # deterministik emas, namuna olib
"""
import argparse
import time

import numpy as np

from ppo import PPO
from gym_pybullet_drones.envs.FlyThruGateAvitary import FlyThruGateAvitary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType
from gym_pybullet_drones.utils.utils import sync


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, default='log_dir/racing3/best.pth')
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--no_gui', action='store_true')
    p.add_argument('--stochastic', action='store_true')
    p.add_argument('--gate_w', type=float, default=2.0, help='o\'qitishdagi bilan bir xil bo\'lsin')
    p.add_argument('--gate_h', type=float, default=1.0,
                   help="o'qitishdagi bilan bir xil bo'lsin")
    p.add_argument('--n_gates', type=int, default=3, help="o'qitishdagi bilan bir xil bo'lsin")
    p.add_argument('--obs_v2', action='store_true', help="o'qitishdagi bilan bir xil bo'lsin")
    p.add_argument('--reward_v2', action='store_true', help="o'qitishdagi bilan bir xil bo'lsin")
    p.add_argument('--x_scale', type=float, default=1.0, help='o\'qitishdagi bilan bir xil bo\'lsin')
    p.add_argument('--hold', action='store_true', help='oxirida oyna yopilmasdan kutadi')
    args = p.parse_args()

    gui = not args.no_gui
    env = FlyThruGateAvitary(gui=gui, x_scale=args.x_scale, gate_w=args.gate_w, gate_h=args.gate_h,
                             obs_v2=args.obs_v2, reward_v2=args.reward_v2, n_gates=args.n_gates, obs=ObservationType('kin'), act=ActionType('rpm'))
    max_steps = int(env.EPISODE_LEN_SEC * env.CTRL_FREQ)

    # Faqat yuklash uchun; giperparametrlarning ahamiyati yo'q
    state_dim = int(np.asarray(env.reset(seed=42, options={})[0]).size)
    agent = PPO(state_dim, 4, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=10, eps_clip=0.2)
    agent.load(args.ckpt)
    print('Yuklandi:', args.ckpt)

    rewards, gates_list, successes = [], [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=42, options={})
        ep_reward, ended_by = 0.0, 'timeout'
        start = time.time()
        for i in range(max_steps):
            action = agent.select_action(obs, deterministic=not args.stochastic)
            obs, reward, terminated, truncated, _ = env.step(np.expand_dims(action, 0))
            ep_reward += reward
            if gui:
                env.render()
                sync(i, start, env.CTRL_TIMESTEP)
            if terminated or truncated:
                ended_by = 'success' if env.passing_flag[args.n_gates - 1] else \
                           'collide' if env.collide else 'missed' if env.missed else 'out/tilt'
                st = env._getDroneStateVector(0)
                x, y, z, roll, pitch = st[0], st[1], st[2], st[7], st[8]
                why = []
                if abs(x) > env.w / 2 + 0.5 + 2 * env.offset: why.append(f'|x|={abs(x):.2f} > {env.w / 2 + 0.5 + 2 * env.offset:.2f}')
                y_max = [1, 3, 5, 6][args.n_gates - 1] + 1
                if y > y_max: why.append(f'y={y:.2f} > {y_max}')
                if y < -2 * env.offset: why.append(f'y={y:.2f} < {-2 * env.offset:.2f}')
                if z > env.h + 2 * env.offset: why.append(f'z={z:.2f} > {env.h + 2 * env.offset:.2f}')
                if abs(roll) > 0.78 or abs(pitch) > 0.78: why.append(f'roll={np.degrees(roll):.0f}deg pitch={np.degrees(pitch):.0f}deg (limit 45deg)')
                print(f'   oxirgi holat: x={x:.2f} y={y:.2f} z={z:.2f} | sabab: '
                      + (', '.join(why) if why else ('collide' if env.collide else 'missed (gate o\'tkazib yuborildi)' if env.missed else 'success')))
                break
        gates = int(sum(env.passing_flag))
        rewards.append(ep_reward)
        gates_list.append(gates)
        successes.append(ended_by == 'success')
        print(f'Epizod {ep + 1:3d} | mukofot {ep_reward:7.2f} | gate {gates}/{args.n_gates} | '
              f'qadam {i + 1:3d} | tugash: {ended_by}')

    if gui and args.hold:
        input('Oyna ochiq. Yopish uchun Enter bosing...')
    print('-' * 70)
    print(f'O\'rtacha mukofot : {np.mean(rewards):.2f} (+-{np.std(rewards):.2f})')
    print(f'O\'rtacha gate    : {np.mean(gates_list):.2f} / {args.n_gates}')
    print(f'Muvaffaqiyat     : {np.mean(successes):.0%}')
    env.close()


if __name__ == '__main__':
    main()