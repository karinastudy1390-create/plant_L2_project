# plant_boids_3d.py  
# Python 3.11.9 + Mesa 2.1.1
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import math, random, csv
from mesa import Model, Agent
from mesa.time import RandomActivation
from pathlib import Path
import os, json, argparse  # 讀 scene.json / Sunlight.csv + 命令列參數

# 專案根目錄（用檔案位置推回去），之後所有相對路徑都從這裡算
PROJECT_ROOT = Path(__file__).resolve().parent

# === L2/L3：光場與場景 loader ===
def _safe_norm3(v):
    import math
    x, y, z = v
    m = math.sqrt(x * x + y * y + z * z) or 1.0
    return (x / m, y / m, z / m)


def load_scene_json(scene_id: str) -> dict:
    """讀取場景 JSON：scenes/scene_xx.json"""
    p = PROJECT_ROOT / "scenes" / f"{scene_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"找不到場景設定檔：{p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_sun_series(csv_path: str) -> list[dict]:
    """
    讀取 Sunlight.csv → [{'dir':(x,y,z), 'intensity':float}, ...]
    """
    p = Path(csv_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p  # 讓 data/xx.csv 變成絕對路徑

    series: list[dict] = []
    if p.exists():
        with p.open("r", encoding="utf-8") as cf:
            r = csv.DictReader(cf)
            for row in r:
                dx = float(row.get("dir_x", 0.0))
                dy = float(row.get("dir_y", 0.0))
                dz = float(row.get("dir_z", 0.0))
                I = float(row.get("intensity", 1.0))
                series.append({"dir": _safe_norm3((dx, dy, dz)), "intensity": I})
    if not series:
        # 若檔案不存在或為空，給一個保底的太陽向量
        series = [{"dir": (0.0, 1.0, 0.2), "intensity": 1.0}]
    return series


# === L3: Mesh CSV loader ===
def load_mesh_csv(rel_or_abs_path: str) -> list[tuple[float, float, float]]:
    """
    讀取牆的 mesh 頂點 CSV：
    x,y,z
    110.0,-60.0,0.0
    ...

    rel_or_abs_path 可以是：
    - 相對於專案根目錄的路徑：data/mesh/wall_mesh_vertices.csv
    - 或絕對路徑：C:\\Users\\user\\Desktop\\...
    """
    p = Path(rel_or_abs_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p

    pts: list[tuple[float, float, float]] = []
    if not p.exists():
        print(f"[L3][WARN] Mesh CSV 不存在：{p}")
        return pts

    try:
        with p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    x = float(row.get("x", 0.0))
                    y = float(row.get("y", 0.0))
                    z = float(row.get("z", 0.0))
                    pts.append((x, y, z))
                except Exception as e:
                    print(f"[L3][WARN] 無法解析 mesh CSV 列：{row} | {e}")
    except Exception as e:
        print(f"[L3][ERROR] 讀取 mesh CSV 失敗：{p} | {e}")
        return pts

    print(f"[L3] Loaded {len(pts)} mesh vertices from {p}")
    return pts
# === End L3: Mesh CSV loader ===

# === L3-1: GH mesh points loader ===
def load_mesh_points(csv_path: str) -> list[tuple[float, float, float]]:
    """讀取牆面 mesh 點雲 CSV，回傳 List[(x, y, z)]."""
    p = Path(csv_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p  # 允許 scene 內填相對路徑

    pts: list[tuple[float, float, float]] = []
    if not p.exists():
        print(f"[L3-1][WARN] mesh_csv 不存在: {p}")
        return pts

    try:
        with p.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # 忽略標題列
            for row in reader:
                if len(row) < 3:
                    continue
                try:
                    x, y, z = map(float, row[:3])
                    pts.append((x, y, z))
                except Exception as e:
                    print(f"[L3-1][WARN] mesh_csv 資料列無法解析：{row} | {e}")
    except Exception as e:
        print(f"[L3-1][ERROR] 讀取 mesh_csv 失敗：{p} | {e}")
        return pts

    print(f"[L3-1] Loaded {len(pts)} mesh points from {p}")
    return pts
# === End L3-1 ===


# -------------------
# 工具函式（3D 向量）
# -------------------
def v_add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def v_sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def v_mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def v_dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def v_len(a): return math.sqrt(v_dot(a, a))


def v_norm(a):
    L = v_len(a)
    if L < 1e-9:
        return (0.0, 0.0, 0.0)
    return (a[0] / L, a[1] / L, a[2] / L)


def clamp_vec3(v: tuple, max_len: float):
    L = v_len(v)
    if L <= 1e-9:
        return (0.0, 0.0, 0.0)
    if L <= max_len:
        return v
    s = max_len / L
    return v_mul(v, s)


def project_onto_plane(vec, plane_normal):
    # 回傳 vec 在平面上的投影成分
    n = v_norm(plane_normal)
    return v_sub(vec, v_mul(n, v_dot(vec, n)))


# -------------------
# 參數
# -------------------
# === L3 mesh tuned Params START ===
@dataclass
class Params3D:
    width: float = 120.0
    height: float = 120.0
    depth: float = 120.0

    seed_agents: int = 1
    years: float = 1.0
    steps_per_day: int = 2

    max_speed: float = 1.0
    max_accel: float = 0.25

    phototropism_strength: float = 0.9   # 向光權重
    up_strength: float = 0.5             # 向上偏好（模擬向地反重力與攀升）
    separation_strength: float = 1.2
    separation_radius: float = 3.0

    energy_gain_per_step: float = 0.6
    energy_cost_move: float = 0.2
    branch_energy_threshold: float = 8.0
    branch_angle_deg: float = 22.0
    branch_energy_split: float = 0.5

    # 障礙：球（岩石/立面裝置）與平面（牆）
    obstacle_spheres: Tuple[Tuple[float, float, float, float], ...] = (
        (70.0, 60.0, 40.0, 10.0),  # (cx,cy,cz,r)
    )
    # 平面：點 + 法向（例如一面牆）
    # 例：x=100 的牆 => 點(100,0,0) 法向(1,0,0)（由牆指向空間）
    attachment_planes: Tuple[Tuple[float, float, float, float, float, float], ...] = (
        (110.0, 0.0, 0.0, 1.0, 0.0, 0.0),  # 右側牆
    )

    # ★★ 這裡把 attach_dist 從 5.0 改成 40.0 ★★
    attach_dist: float = 40.0          # ← 作用半徑變大，mesh_force 在較遠距離就開始吸引
    attach_pull: float = 0.8          # 朝平面切向滑行的權重
    attach_keepoff: float = 0.6       # 與牆保持微距的推/拉權重
# === L3 mesh tuned Params END ===


# 光源方向：斜上方（可接 Ladybug/輻射場）
def light_direction3d() -> Tuple[float, float, float]:
    return v_norm((1.0, 0.8, 0.6))


UP = (0.0, 0.0, 1.0)


# -------------------
# Agent 與 Model
# -------------------
class PlantAgent3D(Agent):
    def __init__(self, uid, model: "PlantModel3D", pos, vel, energy=5.0):
        super().__init__(uid, model)
        self.pos = pos
        self.vel = vel
        self.energy = energy
        self.alive = True
        self.path: List[Tuple[int, float, float, float]] = []  # (step,x,y,z)

    # 鄰居感知（3D）
    def perceive_neighbors(self) -> List["PlantAgent3D"]:
        res: List[PlantAgent3D] = []
        r2 = self.model.p.separation_radius ** 2
        for a in self.model.schedule.agents:
            if not isinstance(a, PlantAgent3D):
                continue
            if a is self or not a.alive:
                continue
            d = v_sub(a.pos, self.pos)
            if v_dot(d, d) <= r2:
                res.append(a)
        return res

    # 避障/避重疊：其他枝 & 球體障礙
    def separation_force(self, neighbors: List["PlantAgent3D"]):
        f = (0.0, 0.0, 0.0)
        for n in neighbors:
            away = v_sub(self.pos, n.pos)
            d2 = max(1e-6, v_dot(away, away))
            f = v_add(f, v_mul(away, 1.0 / d2))  # 近距離權重增加
        for (cx, cy, cz, r) in self.model.p.obstacle_spheres:
            away = v_sub(self.pos, (cx, cy, cz))
            d = v_len(away)
            if d < r + self.model.p.separation_radius:
                step = v_norm(away)
                if step != (0.0, 0.0, 0.0):
                    f = v_add(
                        f,
                        v_mul(
                            step,
                            (r + self.model.p.separation_radius - d + 1.0),
                        ),
                    )
        return f

    # 攀附面：靠近平面時，速度趨於平面切向並保持微距
    def climbing_force(self):
        f = (0.0, 0.0, 0.0)
        for (px, py, pz, nx, ny, nz) in self.model.p.attachment_planes:
            n = v_norm((nx, ny, nz))
            # 點到平面有號距離： (pos - P0)·n
            dist = v_dot(v_sub(self.pos, (px, py, pz)), n)
            if abs(dist) <= self.model.p.attach_dist:
                # 1) 讓運動方向偏向「平面內」：投影到平面
                v_tangent = project_onto_plane(
                    self.vel if v_len(self.vel) > 1e-9 else light_direction3d(),
                    n,
                )
                f = v_add(
                    f,
                    v_mul(v_norm(v_tangent), self.model.p.attach_pull),
                )
                # 2) 保持與牆的微距（推回 attach_dist 邊界）
                if dist > 0:
                    f = v_add(
                        f,
                        v_mul(
                            n,
                            -self.model.p.attach_keepoff
                            * (dist - self.model.p.attach_dist),
                        ),
                    )
                else:
                    f = v_add(
                        f,
                        v_mul(
                            n,
                            self.model.p.attach_keepoff
                            * (self.model.p.attach_dist + dist),
                        ),
                    )
        return f

    # === L3-2: mesh attraction force ===
    def mesh_force(self) -> tuple[float, float, float]:
        """
        L3-2: 從 model.mesh_points 中找出最近的 mesh 點，
        在距離牆面一定範圍內時，給一個吸附力，讓植物往牆面貼近。
        """
        pts = getattr(self.model, "mesh_points", None)
        if not pts:
            return (0.0, 0.0, 0.0)

        px, py, pz = self.pos  # agent 目前位置
        min_d2 = float("inf")
        nearest = None

        # 暴力搜尋最近的 mesh 點
        for (mx, my, mz) in pts:
            dx = mx - px
            dy = my - py
            dz = mz - pz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2:
                min_d2 = d2
                nearest = (dx, dy, dz)

        if nearest is None:
            return (0.0, 0.0, 0.0)

        dist = math.sqrt(max(min_d2, 1e-9))

        # 參數讀自 model（預設值做保護）
        mesh_attract_dist = getattr(self.model, "mesh_attract_dist", 3.0)      # 超過此距離就不吸附
        mesh_attract_strength = getattr(self.model, "mesh_attract_strength", 0.7)  # 吸附力大小

        if dist > mesh_attract_dist or dist <= 1e-9:
            return (0.0, 0.0, 0.0)

        dir_to_mesh = (nearest[0] / dist, nearest[1] / dist, nearest[2] / dist)
        force = v_mul(dir_to_mesh, mesh_attract_strength)

        # 限制輸出量，方便觀察
        if getattr(self, "unique_id", None) == 1:
            print(f"[L3-2] agent {self.unique_id} mesh_force={force} dist={dist:.3f}")

        return force
    # === End L3-2 ===

    # === L3-3: mesh collision force ===
    def mesh_collision_force(self) -> tuple[float, float, float]:
        """
        L3-3: 當靠牆太近時，施加推離牆面的力量，避免穿牆。
        方向：從最近 mesh 點指向 agent。
        """
        pts = getattr(self.model, "mesh_points", None)
        if not pts:
            return (0.0, 0.0, 0.0)

        px, py, pz = self.pos
        min_d2 = float("inf")
        nearest_pt = None

        for (mx, my, mz) in pts:
            dx = mx - px
            dy = my - py
            dz = mz - pz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2:
                min_d2 = d2
                nearest_pt = (mx, my, mz)

        if nearest_pt is None:
            return (0.0, 0.0, 0.0)

        dist = math.sqrt(max(min_d2, 1e-9))
        collision_dist = getattr(self.model, "collision_dist", 1.2)
        collision_strength = getattr(self.model, "collision_strength", 0.7)

        if dist >= collision_dist or dist <= 1e-9:
            return (0.0, 0.0, 0.0)

        # 從牆面指向 agent 的方向
        dir_from_mesh = (
            (px - nearest_pt[0]) / dist,
            (py - nearest_pt[1]) / dist,
            (pz - nearest_pt[2]) / dist,
        )
        scale = collision_strength * (1.0 - dist / collision_dist)
        return v_mul(dir_from_mesh, scale)
    # === End L3-3 ===

    # L2/L3：光向力
    def force_phototropism(self):
        sun = getattr(self.model, "current_sun_dir", (0.0, 1.0, 0.0))
        I = getattr(self.model, "current_sun_intensity", 1.0)
        wt = getattr(
            self.model.p,
            "phototropism_wt",
            getattr(self.model.p, "phototropism_strength", 1.0),
        )
        return v_mul(sun, I * wt)

    def step(self):
        if not self.alive:
            return
        p = self.model.p

        # 感知
        neighbors = self.perceive_neighbors()

        # 行為向量
        f_light = self.force_phototropism()
        f_up = v_mul(UP, p.up_strength)
        f_sep = v_mul(v_norm(self.separation_force(neighbors)), p.separation_strength)
        f_climb = self.climbing_force()
        mesh_wt = getattr(self.model, "mesh_wt", 0.7)  # 從 scene params 讀 mesh 權重
        f_mesh = v_mul(self.mesh_force(), mesh_wt)   # === 使用 mesh_force 納入合力 ===
        collision_wt = getattr(self.model, "collision_wt", 0.5)
        f_collision = v_mul(self.mesh_collision_force(), collision_wt)

        # 合力與加速度限制
        accel = v_add(
            v_add(f_light, f_up),
            v_add(v_add(f_sep, f_climb), v_add(f_mesh, f_collision)),
        )
        accel = clamp_vec3(accel, p.max_accel)

        # 更新速度/位置，並限速
        new_vel = clamp_vec3(v_add(self.vel, accel), p.max_speed)
        if v_len(new_vel) <= 1e-9:
            new_vel = (1e-3, 0.0, 0.0)
        new_pos = v_add(self.pos, new_vel)

        # 邊界盒（0~width/height/depth）
        new_pos = (
            min(max(new_pos[0], 0.0), p.width),
            min(max(new_pos[1], 0.0), p.height),
            min(max(new_pos[2], 0.0), p.depth),
        )

        self.vel = new_vel
        self.pos = new_pos

        # 能量
        self.energy += p.energy_gain_per_step
        self.energy -= p.energy_cost_move * (v_len(new_vel) / p.max_speed)
        if self.energy <= 0:
            self.alive = False

        # 分枝
        if self.energy >= p.branch_energy_threshold:
            self.branch()
            self.energy *= (1.0 - p.branch_energy_split)

        # 記錄路徑
        self.path.append(
            (self.model.global_step, self.pos[0], self.pos[1], self.pos[2])
        )

    def branch(self):
        # 以目前方向為基準，左右交替在垂直平面上旋轉
        base = v_norm(self.vel) if v_len(self.vel) > 1e-9 else light_direction3d()
        # 找一個與 base 不共線的參考向量
        ref = UP if abs(v_dot(base, UP)) < 0.95 else (1.0, 0.0, 0.0)
        # 建立正交基底：t = base × ref；b = base × t
        t = v_norm(
            (
                base[1] * ref[2] - base[2] * ref[1],
                base[2] * ref[0] - base[0] * ref[2],
                base[0] * ref[1] - base[1] * ref[0],
            )
        )
        if v_len(t) < 1e-9:
            t = (1.0, 0.0, 0.0)
        b = v_norm(
            (
                base[1] * t[2] - base[2] * t[1],
                base[2] * t[0] - base[0] * t[2],
                base[0] * t[1] - base[1] * t[0],
            )
        )
        # 旋轉角（左右交替）
        sign = self.model.last_branch_sign
        self.model.last_branch_sign *= -1
        ang = math.radians(self.model.p.branch_angle_deg) * sign
        # 旋轉：dir = cosθ*base + sinθ*b
        dir_vec = v_add(v_mul(base, math.cos(ang)), v_mul(b, math.sin(ang)))
        spawn_vel = v_mul(
            v_norm(dir_vec),
            max(0.5 * self.model.p.max_speed, 0.3),
        )
        child = PlantAgent3D(
            self.model.next_id(),
            self.model,
            self.pos,
            spawn_vel,
            self.energy * self.model.p.branch_energy_split,
        )
        self.model.schedule.add(child)


# -------------------
# Model（L2 + L3 場景版本）
# -------------------
class PlantModel3D(Model):

    # L2：光場欄位
    sun_series: list = []
    current_sun_dir: tuple = (0.0, 1.0, 0.0)
    current_sun_intensity: float = 1.0

    def __init__(self, p: Params3D, scene_cfg: dict, scene_id: str = "scene_01"):
        super().__init__()
        self.p = p
        self.scene_cfg = scene_cfg
        self.scene = scene_cfg
        self.scene_id = scene_id

        self.schedule = RandomActivation(self)
        self.global_step = 0
        self._uid = 0
        self.last_branch_sign = 1
        random.seed(42)

        # 幾何資料先存起來（之後 L3 幾何耦合會用到）
        geom = self.scene.get("geometry", {})
        self.climb_surfaces = geom.get("climb_surfaces", [])
        self.obstacle_meshes = geom.get("obstacles", [])

        # 從場景環境設定（sun_csv / mesh_csv）
        env = self.scene.get("environment", {})

        # === L3-1: Mesh points from CSV ===
        self.mesh_points: list[tuple[float, float, float]] = []
        mesh_csv_rel = env.get("mesh_csv")
        if mesh_csv_rel:
            self.mesh_points = load_mesh_points(mesh_csv_rel)
        else:
            print("[L3-1] environment.mesh_csv 未設定，使用空的 mesh_points。")
        # ================================

        sun_csv = env.get("sun_csv", "data/Sunlight_scene_01.csv")
        self.sun_series = load_sun_series(sun_csv)
        if self.sun_series:
            self.current_sun_dir = self.sun_series[0]["dir"]
            self.current_sun_intensity = self.sun_series[0]["intensity"]

        # 用場景 params 覆蓋模型參數
        prm = self.scene.get("params", {})
        if "phototropism_wt" in prm:
            p.phototropism_wt = prm["phototropism_wt"]
            p.phototropism_strength = prm["phototropism_wt"]
        if "up_strength" in prm:
            p.up_strength = prm["up_strength"]
        if "attach_pull" in prm:
            p.attach_pull = prm["attach_pull"]
        if "attach_keepoff" in prm:
            p.attach_keepoff = prm["attach_keepoff"]
        if "branch_angle_deg" in prm:
            p.branch_angle_deg = prm["branch_angle_deg"]
        # L3-3: mesh 行為參數 JSON 化
        self.mesh_attract_dist = float(prm.get("mesh_attract_dist", 3.0))
        self.mesh_attract_strength = float(prm.get("mesh_attract_strength", 0.7))
        self.mesh_wt = float(prm.get("mesh_wt", 0.6))
        # L3-3: mesh 碰撞參數
        self.collision_dist = float(prm.get("collision_dist", 1.2))
        self.collision_strength = float(prm.get("collision_strength", 0.7))
        self.collision_wt = float(prm.get("collision_wt", 0.5))

        # 初始化種子
        for i in range(p.seed_agents):
            pos = (p.width * 0.1, p.height * 0.1 + i * 3.0, 0.0)  # 地面附近
            # 初速度改用當前太陽方向
            vel = v_mul(v_norm(self.current_sun_dir), 0.6 * p.max_speed)
            self.schedule.add(PlantAgent3D(self.next_id(), self, pos, vel))

    def next_id(self):
        self._uid += 1
        return self._uid

    def step(self):
        # 每步更新太陽（L2）
        if self.sun_series:
            idx = self.global_step % len(self.sun_series)
            rec = self.sun_series[idx]
            self.current_sun_dir = rec["dir"]
            self.current_sun_intensity = rec["intensity"]

        self.global_step += 1
        self.schedule.step()

    def run(self, total_steps: int) -> List[PlantAgent3D]:
        for _ in range(total_steps):
            self.step()
        return [a for a in self.schedule.agents if isinstance(a, PlantAgent3D)]


# -------------------
# 匯出 CSV
# -------------------
def export_paths_csv(agents: List[PlantAgent3D], path="plant_paths_3d.csv"):
    rows = []
    for a in agents:
        for (step, x, y, z) in a.path:
            rows.append(
                {
                    "agent_id": a.unique_id,
                    "step": step,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(z, 3),
                }
            )
    rows.sort(key=lambda r: (r["agent_id"], r["step"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["agent_id", "step", "x", "y", "z"])
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] Exported {len(rows)} points -> {path}")


# L2/L3 專用輸出（自動加 _env）
def _with_env_suffix(path: str) -> str:
    root, ext = os.path.splitext(path)
    if not root.endswith("_env"):
        root = root + "_env"
    return root + (ext or ".csv")


def export_paths_csv_env(
    agents: List["PlantAgent3D"],
    path="plant_paths_3d.csv",
    scene_id="scene_01",
    model=None,
):
    out_path = _with_env_suffix(path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # 取得權重與太陽強度（模型傳進來才能抓）
    photo_wt = getattr(
        model.p,
        "phototropism_wt",
        getattr(model.p, "phototropism_strength", 1.0),
    )
    sun_I = getattr(model, "current_sun_intensity", 1.0)

    rows = []
    for a in agents:
        for (step, x, y, z) in a.path:
            rows.append(
                {
                    "agent_id": a.unique_id,
                    "step": step,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(z, 3),
                    "scene_id": scene_id,
                    "sun_I": sun_I,
                    "phototropism_wt": photo_wt,
                }
            )
    rows.sort(key=lambda r: (r["agent_id"], r["step"]))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "agent_id",
                "step",
                "x",
                "y",
                "z",
                "scene_id",
                "sun_I",
                "phototropism_wt",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] L2 Exported {len(rows)} points -> {out_path}")


# -------------------
# 命令列參數（場景 / 步數 / 輸出檔名）
# -------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Plant Boids 3D L2/L3 with scene support"
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="scene_01",
        help="場景 ID：scene_01 / scene_02 / scene_03",
    )
    parser.add_argument(
        "--years",
        type=float,
        default=0.1,
        help="模擬年數（影響步數）",
    )
    parser.add_argument(
        "--steps-per-day",
        type=int,
        default=2,
        help="每日步數",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "輸出 CSV 相對路徑，例如 "
            "output/plant_paths_3d_scene_01.csv；不填會自動依 scene 命名"
        ),
    )
    return parser.parse_args()


# -------------------
# 執行入口（L3 場景切換）
# -------------------
if __name__ == "__main__":
    args = parse_args()

    # 1) 建立參數基底
    p = Params3D(years=args.years, steps_per_day=args.steps_per_day)
    total_steps = int(365 * p.years * p.steps_per_day)
    print(f"Running 3D steps = {total_steps} for scene = {args.scene}")

    # 2) 讀取場景 JSON
    scene_id = args.scene
    scene_cfg = load_scene_json(scene_id)

    # 3) 建立模型（帶入場景設定）
    m = PlantModel3D(p, scene_cfg=scene_cfg, scene_id=scene_id)
    agents = m.run(total_steps)

    # 4) 決定輸出檔名（相對於專案根目錄）
    if args.output:
        out_rel = args.output
    else:
        out_rel = f"output/plant_paths_3d_{scene_id}.csv"

    out_path = PROJECT_ROOT / out_rel

    # 5) 匯出（自動加 _env 後綴）
    export_paths_csv_env(
        agents,
        path=str(out_path),
        scene_id=scene_id,
        model=m,
    )
