import csv
from pathlib import Path

base_path = Path("data/Sunlight_scene_01.csv")
out_02 = Path("data/Sunlight_scene_02.csv")
out_03 = Path("data/Sunlight_scene_03.csv")

# 係數設定（你可以之後調）：02 比 01 暗一些，03 更暗
scale_02 = 0.6   # 遮陽場景
scale_03 = 0.3   # 巷道場景

rows = []
with base_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

if not rows:
    raise RuntimeError("Sunlight_scene_01.csv 裡沒有資料，請確認檔案內容。")

fieldnames = ["dir_x", "dir_y", "dir_z", "intensity"]

def write_scaled(path: Path, scale: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            I = float(r["intensity"]) * scale
            writer.writerow({
                "dir_x": r["dir_x"],
                "dir_y": r["dir_y"],
                "dir_z": r["dir_z"],
                "intensity": I
            })
    print(f"[OK] 已產生 {path}（scale = {scale}）")

write_scaled(out_02, scale_02)
write_scaled(out_03, scale_03)
print("[DONE] Scene_02 / Scene_03 光場已建立。")