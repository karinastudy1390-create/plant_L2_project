import csv
import math
from pathlib import Path

# 1. 設定檔案路徑
raw_path = Path("../abm_mesa/sunlight.csv")               # 原始台南日照資料（相對路徑往上一層）
out_path = Path("data/Sunlight_scene_01.csv")             # 轉換後寫進 data/

# 2. 讀取原始 sunlight 數值
sun_values = []
with raw_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        v = float(row["sunlight"])
        sun_values.append(v)

if not sun_values:
    raise RuntimeError("sunlight.csv 裡沒有資料，請確認欄位名稱是否為 'sunlight'")

max_v = max(sun_values) or 1.0

# 3. 固定一個太陽方向（與 L1 的 light_direction3d 相同）
dir_vec = (1.0, 0.8, 0.6)
L = math.sqrt(dir_vec[0]**2 + dir_vec[1]**2 + dir_vec[2]**2)
dir_norm = (dir_vec[0]/L, dir_vec[1]/L, dir_vec[2]/L)

# 4. 寫出 Sunlight_scene_01.csv
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["dir_x", "dir_y", "dir_z", "intensity"])
    for v in sun_values:
        I = v / max_v
        writer.writerow([dir_norm[0], dir_norm[1], dir_norm[2], I])

print(f"[OK] 已將 {raw_path} 轉成 {out_path}")