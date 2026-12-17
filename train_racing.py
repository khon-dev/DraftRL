"""
Drone racing PPO — o'qitish skripti (yangi ppo.py uchun).

Ishga tushirish:
    python train_racing.py                       # 3M qadam, GUI siz
    python train_racing.py --steps 500000        # qisqa sinov
    python train_racing.py --run exp1 --seed 1
    python train_racing.py --resume log_dir/exp1/latest.pth --run exp1

Natijalar log_dir/<run>/ papkasiga yoziladi:
    PPO_log.csv   - o'qitish grafigi uchun metrikalar
    latest.pth    - oxirgi checkpoint
    best.pth      - eng yaxshi (harakatlanuvchi o'rtacha mukofot bo'yicha)
    step_*.pth    - har --save_freq qadamda
"""
import argparse
import os
import random
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch

from ppo import PPO
from gym_pybullet_drones.envs.FlyThruGateAvitary import FlyThruGateAvitary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=int(3e6), help='jami o\'qitish qadamlari')
    p.add_argument('--run', type=str, default='racing3', help='log_dir ichidagi papka nomi')
    p.add_argument('--log_dir', type=str, default='log_dir')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gate_w', type=float, default=2.0, help='o\'tish oynasi kengligi (asl 2.0, haqiqiy teshik 1.0)')
    p.add_argument('--gate_h', type=float, default=1.0, help='o\'tish oynasi balandligi (asl 1.0, haqiqiy teshik 0.5)')
    p.add_argument('--n_gates', type=int, default=3, help='nechta gate o\'tilganda epizod tugaydi (3 = asl, 4 = hammasi)')
    p.add_argument('--obs_v2', action='store_true', help='kengaytirilgan kuzatuv (54 ta son)')
    p.add_argument('--reward_v2', action='store_true', help='yangi mukofot (x-xato, qiyshayish va o\'tkazib yuborish jarimasi)')
    p.add_argument('--x_scale', type=float, default=1.0,
                   help='gate larning yon siljishi: 0 = to\'g\'ri chiziq, 1 = to\'liq trassa')
    p.add_argument('--gui', action='store_true', help='PyBullet oynasini ko\'rsatish (sekinlashtiradi)')
    p.add_argument('--resume', type=str, default=None, help='davom ettirish uchun checkpoint')
    p.add_argument('--reset_std', action='store_true', help='resume paytida std ni --std_init ga qaytaradi (qayta izlanish uchun)')

    # PPO giperparametrlari
    p.add_argument('--update_steps', type=int, default=2400, help='har yangilashdan oldin yig\'iladigan qadamlar')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--lr_actor', type=float, default=3e-4)
    p.add_argument('--lr_critic', type=float, default=1e-3)
    p.add_argument('--std_init', type=float, default=0.6)
    p.add_argument('--target_kl', type=float, default=0.02)
    p.add_argument('--ent_coef', type=float, default=0.001)

    p.add_argument('--p_start0', type=float, default=1.0,
                   help='epizod 1-gate dan boshlanish ehtimoli (1.0 = curriculum o\'chiq); qolganlari 2- yoki 3-gate oldidan boshlanadi')
    p.add_argument('--log_every', type=int, default=20, help='har necha epizodda konsolga chiqarish')
    p.add_argument('--save_freq', type=int, default=int(2e5))
    return p.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = os.path.join(args.log_dir, args.run)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, 'PPO_log.csv')

    env = FlyThruGateAvitary(gui=args.gui, x_scale=args.x_scale,
                             gate_w=args.gate_w, gate_h=args.gate_h,
                             obs_v2=args.obs_v2, reward_v2=args.reward_v2, n_gates=args.n_gates,
                             obs=ObservationType('kin'),
                             act=ActionType('rpm'))
    max_ep_steps = int(env.EPISODE_LEN_SEC * env.CTRL_FREQ)   # 10 s * 30 Hz = 300

    state_dim = int(np.asarray(env.reset(seed=42, options={})[0]).size)   # kuzatuv o'lchami muhitdan olinadi
    action_dim = 4
    agent = PPO(state_dim, action_dim,
                lr_actor=args.lr_actor, lr_critic=args.lr_critic,
                gamma=args.gamma, K_epochs=args.epochs, eps_clip=args.clip,
                action_std_init=args.std_init, gae_lambda=args.lam,
                minibatch_size=args.minibatch, target_kl=args.target_kl,
                ent_coef=args.ent_coef)
    if args.resume:
        agent.load(args.resume)
        if args.reset_std:
            agent.set_action_std(args.std_init)
            print('std qayta tiklandi:', args.std_init)
        print('Davom ettirilmoqda:', args.resume)

    print('run papkasi      :', run_dir)
    print('kuzatuv o\'lchami :', state_dim)
    print('x_scale          :', args.x_scale)
    print('n_gates          :', args.n_gates)
    print('gate w x h       :', args.gate_w, 'x', args.gate_h)
    print('obs_v2/reward_v2 :', args.obs_v2, '/', args.reward_v2)
    print('epizod uzunligi  :', max_ep_steps, 'qadam')
    print('yangilash        :', args.update_steps, 'qadamda bir marta')

    log_exists = os.path.exists(log_path) and args.resume
    log_f = open(log_path, 'a' if log_exists else 'w')
    if not log_exists:
        log_f.write('episode,timestep,avg_reward,avg_gates,success_rate,'
                    'pg_loss,v_loss,kl,clipfrac,entropy,explained_var,std\n')

    # so'nggi 50 epizod bo'yicha harakatlanuvchi statistika
    win = 50
    rew_hist, gate_hist, succ_hist = deque(maxlen=win), deque(maxlen=win), deque(maxlen=win)
    best_avg = -np.inf
    last_stats = {}

    timestep, episode = 0, 0
    next_save = args.save_freq
    t0 = time.time()
    print('O\'qitish boshlandi:', datetime.now().replace(microsecond=0))

    while timestep < args.steps:
        start_gate = 0 if random.random() < args.p_start0 else random.randint(1, 2)
        obs, _ = env.reset(seed=42, options={'start_gate': start_gate})
        ep_reward = 0.0
        ended_by = 'timeout'

        for i in range(max_ep_steps):
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, _ = env.step(np.expand_dims(action, 0))
            timestep += 1
            ep_reward += reward

            # Muhit "truncated" ni ham halokat (chegaradan chiqish, qiyshayish) uchun
            # ishlatadi, shuning uchun uni HAQIQIY tugash deb hisoblaymiz.
            # Faqat 300 qadam to'lib, hech narsa bo'lmasa -> timeout (bootstrap).
            done = terminated or truncated
            last_step = (i == max_ep_steps - 1)
            timeout = (not done) and last_step
            agent.store(reward, done, timeout=timeout, next_obs=obs)

            if done:
                ended_by = 'success' if env.passing_flag[args.n_gates - 1] else \
                           'collide' if env.collide else 'missed' if env.missed else 'out/tilt'
                break

        gates = int(sum(env.passing_flag))
        success = (ended_by == 'success')
        if start_gate == 0:          # statistika faqat haqiqiy (boshidan boshlangan) epizodlar bo'yicha
            rew_hist.append(ep_reward)
            gate_hist.append(gates)
            succ_hist.append(float(success))
        episode += 1

        # Epizod tugagach bufer yetarli bo'lsa yangilaymiz (epizod o'rtasida emas)
        if len(agent.buffer) >= args.update_steps:
            last_stats = agent.update()

        if episode % args.log_every == 0 and rew_hist:
            avg_r, avg_g, sr = np.mean(rew_hist), np.mean(gate_hist), np.mean(succ_hist)
            fps = timestep / (time.time() - t0)
            s = last_stats
            print(f'ep {episode:6d} | step {timestep:8d} | R {avg_r:7.2f} | gates {avg_g:4.2f} | '
                  f'success {sr:5.1%} | kl {s.get("kl", float("nan")):.4f} | '
                  f'std {s.get("mean_std", float("nan")):.3f} | '
                  f'EV {s.get("explained_var", float("nan")):5.2f} | {fps:5.0f} step/s')
            log_f.write(f'{episode},{timestep},{avg_r:.4f},{avg_g:.4f},{sr:.4f},'
                        f'{s.get("pg_loss", 0):.5f},{s.get("v_loss", 0):.5f},{s.get("kl", 0):.5f},'
                        f'{s.get("clipfrac", 0):.4f},{s.get("entropy", 0):.4f},'
                        f'{s.get("explained_var", 0):.4f},{s.get("mean_std", 0):.4f}\n')
            log_f.flush()

            agent.save(os.path.join(run_dir, 'latest.pth'))
            if len(rew_hist) == win and avg_r > best_avg:
                best_avg = avg_r
                agent.save(os.path.join(run_dir, 'best.pth'))

        if timestep >= next_save:
            path = os.path.join(run_dir, f'step_{timestep}.pth')
            agent.save(path)
            print('checkpoint saqlandi:', path)
            next_save += args.save_freq

    agent.save(os.path.join(run_dir, 'latest.pth'))
    log_f.close()
    env.close()
    print('Tugadi. Jami vaqt:', round((time.time() - t0) / 60, 1), 'daqiqa. Eng yaxshi o\'rtacha mukofot:',
          round(float(best_avg), 2))


if __name__ == '__main__':
    main()