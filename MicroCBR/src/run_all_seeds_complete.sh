#!/bin/bash
cd "$(dirname "$0")"

seeds=(42 123 777 2024 99)
datasets=("GAIA" "AIOps22" "OB" "TT")

for seed in "${seeds[@]}"; do
    echo "=========================================="
    echo "开始运行 Seed: $seed"
    echo "=========================================="
    
    for ds in "${datasets[@]}"; do
        echo "  -> 运行数据集: $ds"
        python3 run_rq2_multimodal_repro.py \
            --datasets $ds \
            --seed $seed \
            --work_dir ./rq1_final_results_seed$seed \
            --train_ratio 0.8 \
            --force_rebuild
        
        if [ $? -eq 0 ]; then
            echo "  ✓ $ds 完成"
        else
            echo "  ✗ $ds 失败"
        fi
    done
    
    echo "✓ Seed $seed 全部完成"
    echo ""
done

echo "=========================================="
echo "所有种子运行完成！"
echo "=========================================="
