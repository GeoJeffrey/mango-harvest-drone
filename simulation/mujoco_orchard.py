"""A small procedural mango-tree scene rendered with MuJoCo, for closed-loop tests with real perception.

Each scene has a trunk, branches, leaf clusters, an orchard backdrop, and mango-shaped ellipsoids
textured with photos from the *held-out test split* of the ripeness dataset. Every fruit therefore
has a known ripe / not-ripe label, which the classifier has never seen, and MuJoCo provides exact
depth and per-pixel object identity (segmentation) for ground truth.

MuJoCo is used only as a renderer here; drone motion comes from the same kinematic model as
src/mango_harvest/sim.py.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

W, H = 640, 480
HFOV_DEG = 70.0
FOVY_DEG = math.degrees(2 * math.atan(math.tan(math.radians(HFOV_DEG) / 2) * H / W))


@dataclass
class FruitInfo:
    geom_name: str
    pos: np.ndarray  # world position of the fruit centre
    ripe: bool
    width_m: float
    texture_source: str


def _fruit_texture(src: Path, out: Path) -> None:
    """Centre-crop a close-up fruit photo so the texture is mostly fruit skin."""
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    c = img[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
    cv2.imwrite(str(out), cv2.resize(c, (256, 256)))


def _held_out_fruit_photos() -> dict[bool, list[Path]]:
    rows = csv.DictReader(open("data/splits/ripeness_grouped.csv", encoding="utf-8"))
    out: dict[bool, list[Path]] = {True: [], False: []}
    for r in rows:
        if r["split"] == "test":
            out[r["class"] == "ripe"].append(Path("data/ripeness") / r["class"] / r["filename"])
    return out


def build_scene(rng: np.random.Generator, asset_dir: Path, n_fruit: int = 6) -> tuple[mujoco.MjModel, list[FruitInfo]]:
    asset_dir.mkdir(parents=True, exist_ok=True)
    photos = _held_out_fruit_photos()

    # Backdrop: a blurred leafy orchard photo far behind the tree (detail removed so it reads as foliage).
    bg_src = cv2.imread("data/mango_detection/test/images/mango_222.jpg")
    cv2.imwrite(str(asset_dir / "backdrop.png"), cv2.GaussianBlur(cv2.resize(bg_src, (512, 512)), (0, 0), 6))
    leaf = np.zeros((64, 64, 3), np.uint8)
    leaf[:] = (30, 85, 35)  # BGR: darker, glossier green than unripe fruit
    leaf += rng.integers(0, 25, leaf.shape, dtype=np.uint8)
    leaf[30:34, :] = (60, 140, 120)  # midrib
    cv2.imwrite(str(asset_dir / "leaf.png"), leaf)

    textures, materials, fruit_geoms, fruit = [], [], [], []
    for i in range(n_fruit):
        ripe = bool(i % 2 == 0)  # balanced: half ripe, half not
        src = photos[ripe][int(rng.integers(len(photos[ripe])))]
        tex = asset_dir / f"fruit{i}.png"
        _fruit_texture(src, tex)
        f6 = " ".join(f'file{side}="{tex.as_posix()}"' for side in ("right", "left", "up", "down", "front", "back"))
        textures.append(f'<texture name="tf{i}" type="cube" {f6}/>')
        materials.append(f'<material name="mf{i}" texture="tf{i}" specular="0.15" shininess="0.2"/>')
        # Fruit hang on the front of the canopy, spread around the trunk.
        pos = np.array([rng.uniform(-0.25, -0.1), rng.uniform(-0.5, 0.5), rng.uniform(1.35, 1.85)])
        wdt = float(np.clip(rng.normal(0.075, 0.006), 0.06, 0.09))
        name = f"fruit{i}"
        fruit_geoms.append(
            f'<geom name="{name}" type="ellipsoid" size="{wdt / 2:.3f} {wdt / 2:.3f} {wdt * 0.65:.3f}" '
            f'pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" material="mf{i}" contype="0" conaffinity="0"/>'
            f'<geom type="capsule" size="0.004" fromto="{pos[0]:.3f} {pos[1]:.3f} {pos[2] + wdt * 0.6:.3f} '
            f'{pos[0] + 0.02:.3f} {pos[1]:.3f} {pos[2] + wdt * 0.6 + 0.12:.3f}" rgba=".35 .45 .2 1" contype="0" conaffinity="0"/>'
        )
        fruit.append(FruitInfo(name, pos, ripe, wdt, src.name))

    leaves = []
    for _ in range(260):
        p = np.array([rng.uniform(-0.1, 0.35), rng.uniform(-0.8, 0.8), rng.uniform(1.2, 2.4)])
        # keep leaves from covering fruit centres completely
        if any(np.linalg.norm(p - f.pos) < 0.09 for f in fruit):
            continue
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        leaves.append(
            f'<geom type="ellipsoid" size="0.09 0.016 0.002" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" '
            f'quat="{q[0]:.3f} {q[1]:.3f} {q[2]:.3f} {q[3]:.3f}" material="leaf" contype="0" conaffinity="0"/>'
        )

    xml = f"""
<mujoco>
  <visual><headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
          <global offwidth="{W}" offheight="{H}"/>
          <quality offsamples="0"/></visual>  <!-- no MSAA: blended edge colours corrupt segmentation ids -->
  <asset>
    <texture name="bg" type="2d" file="{(asset_dir / "backdrop.png").as_posix()}"/>
    <material name="bg" texture="bg" emission="0.6"/>
    <texture name="leaf" type="cube" {" ".join(f'file{s}="{(asset_dir / "leaf.png").as_posix()}"' for s in ("right", "left", "up", "down", "front", "back"))}/>
    <material name="leaf" texture="leaf" specular="0.05"/>
    <texture name="ground" type="2d" builtin="checker" rgb1=".42 .36 .25" rgb2=".38 .33 .22" width="64" height="64"/>
    <material name="ground" texture="ground" texrepeat="20 20"/>
    {"".join(textures)}
    {"".join(materials)}
  </asset>
  <worldbody>
    <light pos="-2 -1 4" dir="1 0.3 -1" diffuse="0.6 0.6 0.55"/>
    <geom type="plane" size="20 20 0.1" material="ground" contype="0" conaffinity="0"/>
    <geom type="box" size="0.01 6 3" pos="3.5 0 2.4" material="bg" contype="0" conaffinity="0"/>
    <geom type="cylinder" size="0.09 0.75" pos="0.25 0 0.75" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/>
    <geom type="capsule" size="0.03" fromto="0.25 0 1.4 0.05 -0.5 2.0" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/>
    <geom type="capsule" size="0.03" fromto="0.25 0 1.4 0.05 0.5 2.1" rgba=".35 .25 .18 1" contype="0" conaffinity="0"/>
    {"".join(fruit_geoms)}
    {"".join(leaves)}
    <body name="drone" mocap="true" pos="-1 0 1.6">
      <camera name="cam" fovy="{FOVY_DEG:.3f}" xyaxes="0 -1 0 0 0 1"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml), fruit


class SceneRenderer:
    """Render RGB (BGR for OpenCV), metric depth and segmentation from the drone camera."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        # One renderer switched between modes: several renderers sharing a GL context corrupt segmentation ids.
        self.renderer = mujoco.Renderer(model, H, W)

    def set_pose(self, pos: np.ndarray, yaw: float) -> None:
        self.data.mocap_pos[0] = pos
        self.data.mocap_quat[0] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)

    def render(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self.renderer
        r.update_scene(self.data, camera="cam")
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera="cam")
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera="cam")
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth, seg[..., 0]  # seg channel 0 = geom id

    def geom_name(self, geom_id: int) -> str | None:
        if geom_id < 0:
            return None
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id))
