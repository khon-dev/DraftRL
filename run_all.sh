#!/usr/bin/env bash
# Hamma (4 ta) gate'dan o'tishga o'rgatish: 5 bosqichli to'liq pipeline.
#
# Ishga tushirish (fonda):   nohup bash run_all.sh > run_all.out 2>&1 &
# Kuzatish:                  tail -f run_all.out | grep -E "^ep|BOSQICH|YAKUN"
# To'xtatish:                pkill -f run_all.sh; pkill -f train_racing.py
#
# Qayta ishga tushirilsa, tugagan bosqichlar (DONE belgisi bor) o'tkazib yuboriladi.
# To'xtab qolgan bosqich o'zining oldingi bosqichidan qaytadan boshlanadi.
set -e

# yakuniy sozlamalar boshidan yoqiladi (kuzatuv o'lchami bosqichlar orasida o'zgarmasligi uchun)
COMMON="--obs_v2 --reward_v2 --n_gates 4 --p_start0 0.5 --update_steps 8192"

stage() {   # stage <nom> <oldingi nom yoki -> <qadamlar> [qo'shimcha bayroqlar...]
    name=$1; prev=$2; steps=$3; shift 3
    if [ -f "log_dir/$name/DONE" ]; then
        echo "[BOSQICH $name] oldin tugagan, o'tkazib yuborildi"
        return
    fi
    echo "[BOSQICH $name] boshlandi: $(date)"
    resume=""
    if [ "$prev" != "-" ]; then
        resume="--resume log_dir/$prev/latest.pth --std_init 0.4 --reset_std"
    fi
    python train_racing.py --run "$name" --steps "$steps" $COMMON $resume "$@"
    touch "log_dir/$name/DONE"
    echo "[BOSQICH $name] tugadi: $(date)"
    echo "oxirgi log qatori (episode,timestep,avg_reward,avg_gates,success_rate,...):"
    tail -n 1 "log_dir/$name/PPO_log.csv"
    rm -rf "log_dir/${name}_backup"
    cp -r "log_dir/$name" "log_dir/${name}_backup"
}

#     nom   oldingi  qadamlar   bayroqlar
stage all0  -        1000000    --x_scale 0.0
stage all1  all0     1500000    --x_scale 0.5
stage all2  all1     3000000    --x_scale 1.0
stage all3  all2     1500000    --x_scale 1.0 --gate_w 1.5 --gate_h 0.75
stage all4  all3     2000000    --x_scale 1.0 --gate_w 1.0 --gate_h 0.5

echo "[YAKUN] hammasi tugadi: $(date)"
echo "Sinash:"
echo "python test_racing.py --ckpt log_dir/all4/latest.pth --obs_v2 --reward_v2 --n_gates 4 --gate_w 1.0 --gate_h 0.5 --episodes 3 --hold"