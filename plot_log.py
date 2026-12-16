"""
O'qitish grafigini chizish.
 
    python plot_log.py log_dir/racing3/PPO_log.csv
    python plot_log.py log_dir/racing2/PPO_log.csv log_dir/racing3/PPO_log.csv   # solishtirish
"""
import sys
 
import matplotlib.pyplot as plt
import pandas as pd
 
 
def main(paths):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for path in paths:
        df = pd.read_csv(path, skipinitialspace=True)
        label = path.split('/')[-2]
        axes[0].plot(df['timestep'], df['avg_reward'], label=label)
        if 'avg_gates' in df:                       # eski log faylda bu ustunlar yo'q
            axes[1].plot(df['timestep'], df['avg_gates'], label=label)
            axes[2].plot(df['timestep'], df['success_rate'], label=label)
 
    for ax, title in zip(axes, ['O\'rtacha mukofot', 'O\'tilgan gate soni (0-3)', 'Muvaffaqiyat ulushi']):
        ax.set_title(title)
        ax.set_xlabel('timestep')
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    out = 'training_curves.png'
    plt.savefig(out, dpi=120)
    print('Saqlandi:', out)
    plt.show()
 
 
if __name__ == '__main__':
    main(sys.argv[1:] or ['log_dir/racing3/PPO_log.csv'])
 