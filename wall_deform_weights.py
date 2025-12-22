"""
wall_deform_weights.py
...（你原本的檔頭註解可留）
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from math import sqrt
from typing import List, Tuple

# 專案根目錄（所有相對路徑從這裡出發）
PROJECT_ROOT = Path(__file__).resolve().parent
# L3-4：預設距離權重設定，可視需求改為 argparse 參數
DEFAULT_DEFORMATION_RADIUS = 250.0  # TODO: 改為由場景/設定讀取
MIN_WEIGHT = 0.0
MAX_WEIGHT = 1.0
# 變形方向與尺度（目前固定往 +Z，之後可接 GH/config）
DEFORM_DIRECTION = (0.0, 0.0, 1.0)
DEFORM_SCALE = 1.0


def map_distance_to_weight(distance: float, radius: float) -> float:
    """
    將距離映射到 [0,1] 權重；距離越近權重越大。
    - radius: 影響半徑 R，超過 R 則為 0
    """
    if radius <= 0:
        return 0.0
    if distance < 0:
        distance = 0.0
    if distance >= radius:
        return 0.0
    return 1.0 - (distance / radius)


def read_mesh_vertices_csv(path: Path) -> List[Tuple[float, float, float]]:
    """
    讀取 mesh 頂點，支援兩種 header：
    A) x,y,z
    B) vertex_id,x,y,z（需 0..n-1 連續）
    """
    if not path.exists():
        raise FileNotFoundError(f"mesh vertices CSV 不存在：{path}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("mesh CSV 為空")

        header_lower = [h.strip().lower() for h in header]
        has_vid = header_lower[:4] == ["vertex_id", "x", "y", "z"]
        has_xyz = header_lower[:3] == ["x", "y", "z"]

        verts: List[Tuple[float, float, float]] = []

        if has_vid:
            tmp: List[Tuple[int, float, float, float]] = []
            for row in reader:
                if len(row) < 4:
                    continue
                try:
                    vid = int(row[0])
                    x, y, z = map(float, row[1:4])
                    tmp.append((vid, x, y, z))
                except Exception as e:
                    raise ValueError(f"無法解析頂點列（帶 vertex_id）：{row} | {e}")
            # 檢查 0..n-1 連續
            tmp.sort(key=lambda t: t[0])
            for i, (vid, x, y, z) in enumerate(tmp):
                if vid != i:
                    raise ValueError(f"vertex_id 不連續或未從 0 開始：期待 {i} 得到 {vid}")
                verts.append((x, y, z))
        elif has_xyz:
            for row in reader:
                if len(row) < 3:
                    continue
                try:
                    x, y, z = map(float, row[:3])
                    verts.append((x, y, z))
                except Exception as e:
                    raise ValueError(f"無法解析頂點列：{row} | {e}")
        else:
            raise ValueError(f"未知 header（需 x,y,z 或 vertex_id,x,y,z）：{header}")

    # 印前 5 筆 sample
    for i, (x, y, z) in enumerate(verts[:5]):
        print(f"[MESH CSV SAMPLE] id={i} x={x} y={y} z={z}")

    # 自檢：前 20 筆若 x ~ 0..19 且 y,z ~ 0，給警告
    check_n = min(len(verts), 20)
    if check_n > 0 and all(
        abs(verts[i][0] - i) < 1e-6 and abs(verts[i][1]) < 1e-6 and abs(verts[i][2]) < 1e-6
        for i in range(check_n)
    ):
        print("[WARN] Mesh CSV x looks like vertex_id sequence; check GH exporter wall_mesh_vertices.csv")

    print(f"[OK] 讀入 mesh 頂點 {len(verts)} 筆")
    return verts


def load_mesh_vertices(csv_path: Path) -> List[Tuple[float, float, float]]:
    """兼容舊名，實際使用新版 read_mesh_vertices_csv。"""
    try:
        return read_mesh_vertices_csv(csv_path)
    except Exception as e:
        print(f"[ERROR] 讀取 mesh 頂點失敗：{e}")
        return []


def load_plant_points(csv_path: Path, max_step: int) -> List[Tuple[float, float, float]]:
    """讀取植物路徑 CSV，僅保留 step <= max_step 的 (x,y,z)。"""
    if not csv_path.exists():
        print(f"[ERROR] 植物路徑 CSV 不存在：{csv_path}")
        return []
    pts: List[Tuple[float, float, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step = int(row.get("step", 0))
            except Exception:
                continue
            if step > max_step:
                continue
            try:
                x = float(row.get("x", 0.0))
                y = float(row.get("y", 0.0))
                z = float(row.get("z", 0.0))
                pts.append((x, y, z))
            except Exception as e:
                print(f"[WARN] 無法解析路徑列：{row} | {e}")
    print(f"[OK] 載入植物點 {len(pts)} 筆 (step <= {max_step})")
    return pts


def compute_weights(
    mesh_vertices: List[Tuple[float, float, float]],
    plant_points: List[Tuple[float, float, float]],
    radius: float = DEFAULT_DEFORMATION_RADIUS,
    min_weight: float = MIN_WEIGHT,
    max_weight: float = MAX_WEIGHT,
) -> List[Tuple[float, float, float, float]]:
    """
    L3-4: 使用鄰近植物點的加權和，之後全場正規化到 [0,1]。
    - 影響半徑 radius 內的植物點，影響力為 map_distance_to_weight(d, R)^2；累加為 w_sum
    - 全部 w_sum 以 max_w 正規化，避免全部被吃成 0
    """
    results: List[Tuple[float, float, float, float]] = []
    if not mesh_vertices:
        print("[L3-4] mesh_vertices 為空，略過計算")
        return results

    if not plant_points:
        print("[L3-4] plant_points 為空，所有頂點 weight=0")
        for (vx, vy, vz) in mesh_vertices:
            results.append((vx, vy, vz, 0.0))
        return results

    R = max(1e-9, radius)
    w_sums: List[float] = []

    # 先計算每個頂點的 w_sum
    for (vx, vy, vz) in mesh_vertices:
        w_sum = 0.0
        for (px, py, pz) in plant_points:
            d2 = (px - vx) * (px - vx) + (py - vy) * (py - vy) + (pz - vz) * (pz - vz)
            d = sqrt(max(d2, 0.0))
            base_w = map_distance_to_weight(d, R)
            if base_w > 0.0:
                w_sum += base_w * base_w  # 距離越近貢獻越大（平方讓近距離更突出）
        w_sums.append(w_sum)

    max_w = max(w_sums) if w_sums else 0.0
    if max_w <= 1e-12:
        print("[L3-4] 所有 w_sum = 0，輸出 weight 全為 0")
        for (vx, vy, vz) in mesh_vertices:
            results.append((vx, vy, vz, 0.0))
        return results

    summary: List[Tuple[float, float]] = []
    weights: List[float] = []
    for (vx, vy, vz), w_sum in zip(mesh_vertices, w_sums):
        w = w_sum / max_w  # 全場正規化
        w = max(min_weight, min(max_weight, w))  # 夾住範圍
        results.append((vx, vy, vz, w))
        weights.append(w)
        if len(summary) < 5:
            summary.append((w_sum, w))

    print(f"[L3-4] mesh vertices = {len(mesh_vertices)}, plant points = {len(plant_points)}")
    if summary:
        print("[L3-4] 前幾個頂點 w_sum/weight 範例：")
        for i, (ws, w) in enumerate(summary):
            print(f"  idx={i} w_sum={ws:.6f} weight={w:.3f}")
    # 權重統計
    if weights:
        min_w = min(weights)
        max_w = max(weights)
        avg_w = sum(weights) / len(weights)
        print(f"[L3-4] vertex weight stats: min={min_w:.3f}, max={max_w:.3f}, avg={avg_w:.3f}")
    else:
        print("[L3-4] no weights computed (weights list is empty)")
    return results


def write_weights_csv(out_path: Path, rows: List[Tuple[float, float, float, float]]):
    """
    輸出包含原始/變形後頂點與權重的 CSV，欄位順序明確，方便 GH 使用。
    欄位：vertex_id, x, y, z, x_deformed, y_deformed, z_deformed, weight
    """
    # 防呆檢查：前 5 筆若 x ~ 0..4 且 y,z ~ 0，極可能把 vertex_id 寫進 x
    sample_n = min(len(rows), 5)
    sample = rows[:sample_n]
    suspicious = (
        sample_n > 0
        and all(
            abs(x - i) < 1e-6 and abs(y) < 1e-6 and abs(z) < 1e-6
            for i, (x, y, z, _) in enumerate(sample)
        )
    )
    if suspicious:
        print("[ERROR] x 欄位疑似寫成 vertex_id（前 5 筆呈現 0,1,2... 且 y,z 為 0）")
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vertex_id", "x", "y", "z", "x_deformed", "y_deformed", "z_deformed", "weight"])
        preview_rows = []
        # 嚴格防呆：寫出前再檢查 x 是否像 0..n-1
        check_n = min(len(rows), 20)
        if check_n > 0 and all(
            abs(rows[i][0] - i) < 1e-6 and abs(rows[i][1]) < 1e-6 and abs(rows[i][2]) < 1e-6
            for i in range(check_n)
        ):
            raise RuntimeError("x 欄位疑似寫成 vertex_id（輸出前檢查失敗）")

        for idx, (x, y, z, w) in enumerate(rows):
            dx = DEFORM_DIRECTION[0] * w * DEFORM_SCALE
            dy = DEFORM_DIRECTION[1] * w * DEFORM_SCALE
            dz = DEFORM_DIRECTION[2] * w * DEFORM_SCALE
            x_def, y_def, z_def = x + dx, y + dy, z + dz
            writer.writerow([idx, x, y, z, x_def, y_def, z_def, w])
            if len(preview_rows) < 5:
                preview_rows.append((idx, x, y, z, x_def, y_def, z_def, w))
        if preview_rows:
            print("[L3-4] preview (first rows):")
            for r in preview_rows:
                print(
                    f"  [OUT CSV SAMPLE] id={r[0]} x={r[1]} y={r[2]} z={r[3]} "
                    f"xd={r[4]} yd={r[5]} zd={r[6]} w={r[7]}"
                )
    print(f"[OK] 輸出 {len(rows)} 筆 -> {out_path}")


def resolve_scene_paths(scene_id: str):
    """
    目前只處理 scene_01；若要擴充，可在此依 scene_id 切換對應檔名。
    """
    mesh_csv = PROJECT_ROOT / "data" / "mesh" / "wall_mesh_vertices.csv"
    plant_csv = PROJECT_ROOT / "output" / f"plant_paths_3d_{scene_id}_env.csv"
    return mesh_csv, plant_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Compute wall mesh deform weights from plant paths.")
    parser.add_argument("--scene", type=str, default="scene_01", help="場景 ID（預留未來擴充 scene_02/scene_03）")
    parser.add_argument("--max-step", type=int, default=73, help="只使用 step <= max_step 的植物點")
    parser.add_argument("--influence-radius", type=float, default=DEFAULT_DEFORMATION_RADIUS, help="距離影響半徑 R，線性衰減權重")
    return parser.parse_args()


def main():
    args = parse_args()
    scene_id = args.scene
    max_step = args.max_step
    influence_radius = args.influence_radius

    mesh_csv, plant_csv = resolve_scene_paths(scene_id)

    # 檔案存在檢查
    missing = []
    if not mesh_csv.exists():
        missing.append(str(mesh_csv))
    if not plant_csv.exists():
        missing.append(str(plant_csv))
    if missing:
        print("[ERROR] 找不到必要檔案：")
        for p in missing:
            print(f"  - {p}")
        sys.exit(1)

    mesh_vertices = load_mesh_vertices(mesh_csv)
    plant_points = load_plant_points(plant_csv, max_step)

    weights = compute_weights(
        mesh_vertices,
        plant_points,
        radius=influence_radius,
        min_weight=MIN_WEIGHT,
        max_weight=MAX_WEIGHT,
    )

    out_name = f"wall_mesh_vertices_weights_{scene_id}_step_{max_step}.csv"
    out_path = PROJECT_ROOT / "output" / out_name
    write_weights_csv(out_path, weights)


if __name__ == "__main__":
    main()
