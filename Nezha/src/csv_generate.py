import pandas as pd

# 定义列名
columns = ["source", "target", "score", "deepth","pod"]

# 创建空的 DataFrame
df = pd.DataFrame(columns=columns)

# 保存为 CSV 文件
df.to_csv("output.csv", index=False)
