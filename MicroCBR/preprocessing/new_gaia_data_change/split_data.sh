#!/bin/bash

# --- 配置 ---
# 源目录：您刚刚生成的指纹文件所在的位置
SOURCE_DIR="${1:-./three-golden_fingerprints}"

# 目标目录：脚本会自动创建这两个子目录
TRAIN_DIR="${SOURCE_DIR}/train"
TEST_DIR="${SOURCE_DIR}/test"

# 分割比例：80% 的数据用于训练，20% 用于测试
SPLIT_RATIO=0.8

# --- 脚本主体 ---

echo "--- 开始分割数据集 ---"

# 1. 检查源目录是否存在
if [ ! -d "$SOURCE_DIR" ]; then
    echo "❌ 错误：源目录 '$SOURCE_DIR' 不存在！"
    exit 1
fi

# 2. 创建目标目录
echo "创建目标目录..."
mkdir -p "$TRAIN_DIR"
mkdir -p "$TEST_DIR"

# 3. 获取所有文件并进行随机打乱 (这是非常关键的一步!)
echo "正在获取并随机打乱文件列表..."
# 使用 find 命令，比 ls 更安全，可以处理大量文件
ALL_FILES=$(find "$SOURCE_DIR" -maxdepth 1 -type f -name "*.yaml")
if [ -z "$ALL_FILES" ]; then
    echo "❌ 错误：在源目录中未找到任何 .yaml 文件！"
    exit 1
fi

SHUFFLED_FILES=$(echo "$ALL_FILES" | shuf)

# 4. 计算分割点
TOTAL_FILES=$(echo "$SHUFFLED_FILES" | wc -l)
TRAIN_COUNT=$(awk -v total="$TOTAL_FILES" -v ratio="$SPLIT_RATIO" 'BEGIN{printf "%.0f\n", total*ratio}')
TEST_COUNT=$((TOTAL_FILES - TRAIN_COUNT))

echo "总文件数: $TOTAL_FILES"
echo "训练集文件数: $TRAIN_COUNT"
echo "测试集文件数: $TEST_COUNT"

# 5. 移动文件到对应目录
echo "正在移动文件到 train/ 目录..."
echo "$SHUFFLED_FILES" | head -n "$TRAIN_COUNT" | xargs -I {} mv {} "$TRAIN_DIR"

echo "正在移动文件到 test/ 目录..."
echo "$SHUFFLED_FILES" | tail -n "$TEST_COUNT" | xargs -I {} mv {} "$TEST_DIR"

# 6. 验证结果
echo "--- 分割完成 ---"
TRAIN_FILES_MOVED=$(ls -1 "$TRAIN_DIR" | wc -l)
TEST_FILES_MOVED=$(ls -1 "$TEST_DIR" | wc -l)
echo "✅ 验证：'$TRAIN_DIR' 中现在有 $TRAIN_FILES_MOVED 个文件。"
echo "✅ 验证：'$TEST_DIR' 中现在有 $TEST_FILES_MOVED 个文件。"
echo "-------------------"