#!/bin/bash
cd "$(dirname "$0")"

seeds=(42 123 777 2024 99)
datasets="GAIA,AIOps22,OB,TT"

for seed in "${seeds[@]}"; do
    echo "=========================================="
    echo "开始运行 Seed: $seed"
    echo "=========================================="
    
    python3 run_rq2_multimodal_repro.py \
        --datasets $datasets \
        --seed $seed \
        --work_dir ./rq1_final_results_seed$seed \
        --train_ratio 0.8 \
        --force_rebuild
    
    if [ $? -eq 0 ]; then
        echo "✓ Seed $seed 运行完成"
    else
        echo "✗ Seed $seed 运行失败"
    fi
    
    echo ""
done

echo "=========================================="
echo "所有种子运行完成！"
echo "=========================================="
