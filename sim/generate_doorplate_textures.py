"""Procedural Architectural Doorplate & Distractor Texture + Gazebo Mesh Generator.

Generates high-contrast, realistic architectural doorplates and distractor plaques
under `sim/gazebo_signs/` (or `--output-dir`):
  - Case 1 (Standard F_RR): 101, 102, 103, 201, 202, 203, 301, 302, 303
  - Case 2 (Prefixed P_F_RR): 8101, 8102, 8103, 8201, 8202, 8203, 8301, 8302, 8303
  - Case 3 (Distractors): 全场199元, 消防119, 配电箱308, 限高2.2m
  - Explicit plaques: 1F, 2F, 3F, B1

Outputs for every sign `<slug>`:
  1. `textures/<slug>.png` (high-resolution 640x300 architectural texture)
  2. `meshes/sign_<slug>.obj` + `meshes/sign_<slug>.mtl` (3D plaque mesh with `+X`
     outward normal, `-Y..+Y` horizontal width, `-Z..+Z` vertical height, and
     verified non-inverted OpenGL/Assimp/Ogre2 UVs)
  3. `models/sign_<slug>/model.config` + `model.sdf` (Ignition Gazebo 6 / Ogre2 PBR
     `albedo_map` + MTL ready for `IGN_GAZEBO_RESOURCE_PATH`)
  4. `manifest.json` & `sdf_snippets.sdf` for direct inclusion in Gazebo worlds.

Also provides `render_simulated_corridor_view(...)` to synthesize perspective camera
views at arbitrary 3D distances, viewing angles, and mounting heights for automated
end-to-end verification with `VisualSignSpotter`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class SignSpec:
    slug: str
    text: str
    category: str  # "case1_standard", "case2_prefix8", "case3_distractor", "explicit"
    style: str     # "doorplate_dark", "doorplate_brass", "promo_red", "fire_red", "elec_yellow", "limit_yellow", "explicit_blue"
    width_m: float = 0.48
    height_m: float = 0.22
    thickness_m: float = 0.012
    recommended_z_m: float = 1.55


DEFAULT_SIGN_SPECS: Tuple[SignSpec, ...] = (
    # Case 1: Standard 3-digit doorplates
    SignSpec("101", "101", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("102", "102", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("103", "103", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("201", "201", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("202", "202", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("203", "203", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("301", "301", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("302", "302", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    SignSpec("303", "303", "case1_standard", "doorplate_dark", 0.46, 0.21, 0.012, 1.55),
    # Case 2: Auspicious prefix-8 4-digit doorplates
    SignSpec("8101", "8101", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8102", "8102", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8103", "8103", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8201", "8201", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8202", "8202", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8203", "8203", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8301", "8301", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8302", "8302", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    SignSpec("8303", "8303", "case2_prefix8", "doorplate_brass", 0.52, 0.22, 0.012, 1.55),
    # Case 3: Distractors
    SignSpec("promo_199", "全场199元", "case3_distractor", "promo_red", 0.62, 0.26, 0.010, 1.55),
    SignSpec("fire_119", "消防119", "case3_distractor", "fire_red", 0.46, 0.21, 0.012, 0.62),
    SignSpec("elec_308", "配电箱308", "case3_distractor", "elec_yellow", 0.50, 0.22, 0.012, 0.45),
    SignSpec("limit_2p2m", "限高2.2m", "case3_distractor", "limit_yellow", 0.52, 0.22, 0.012, 2.20),
    # Explicit floor plaques
    SignSpec("floor_1f", "1F", "explicit", "explicit_blue", 0.36, 0.22, 0.012, 1.65),
    SignSpec("floor_2f", "2F", "explicit", "explicit_blue", 0.36, 0.22, 0.012, 1.65),
    SignSpec("floor_3f", "3F", "explicit", "explicit_blue", 0.36, 0.22, 0.012, 1.65),
    SignSpec("floor_b1", "B1", "explicit", "explicit_blue", 0.36, 0.22, 0.012, 1.65),
)

_FONT_CANDIDATES_CJK: Tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)

_FONT_CANDIDATES_LATIN: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


def _load_font(text: str, font_size: int) -> ImageFont.FreeTypeFont:
    needs_cjk = any(ord(ch) > 127 for ch in text)
    candidates = _FONT_CANDIDATES_CJK if needs_cjk else _FONT_CANDIDATES_LATIN
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    for path in _FONT_CANDIDATES_CJK:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_plaque_png(spec: SignSpec, tex_w: int = 640, tex_h: int = 300) -> Image.Image:
    """Render realistic architectural doorplate / distractor PNG texture."""
    # Style palettes: (outer_frame_rgb, face_top_rgb, face_bot_rgb, border_rgb, text_rgb, accent_rgb)
    palettes = {
        "doorplate_dark": ((170, 162, 148), (28, 36, 52), (18, 24, 36), (218, 196, 148), (250, 250, 246), (195, 172, 122)),
        "doorplate_brass": ((120, 96, 68), (242, 232, 206), (222, 206, 172), (96, 72, 42), (24, 22, 20), (140, 108, 62)),
        "promo_red": ((245, 240, 230), (215, 28, 32), (182, 18, 22), (252, 216, 56), (255, 245, 190), (255, 220, 64)),
        "fire_red": ((200, 200, 202), (198, 26, 26), (168, 18, 18), (248, 248, 248), (255, 255, 255), (245, 245, 245)),
        "elec_yellow": ((150, 154, 160), (244, 204, 36), (226, 184, 24), (28, 28, 28), (20, 20, 20), (35, 35, 35)),
        "limit_yellow": ((60, 60, 62), (246, 208, 32), (232, 192, 22), (24, 24, 24), (18, 18, 18), (24, 24, 24)),
        "explicit_blue": ((192, 198, 206), (22, 68, 128), (16, 50, 98), (235, 240, 248), (252, 252, 255), (210, 225, 245)),
    }
    outer_c, top_c, bot_c, border_c, txt_c, acc_c = palettes.get(
        spec.style, palettes["doorplate_dark"]
    )

    # Vertical brushed gradient background
    arr = np.zeros((tex_h, tex_w, 3), dtype=np.uint8)
    arr[:, :] = outer_c
    pad_x, pad_y = 16, 16
    inner_h = tex_h - 2 * pad_y
    inner_w = tex_w - 2 * pad_x

    rng = np.random.default_rng(abs(hash(spec.slug)) % (2**31))
    for y in range(inner_h):
        alpha = y / max(1.0, float(inner_h - 1))
        row_rgb = np.array(
            [
                top_c[k] * (1.0 - alpha) + bot_c[k] * alpha
                for k in range(3)
            ],
            dtype=np.float64,
        )
        # Subtle horizontal brushed metallic micro-texture
        streak = float(rng.normal(0.0, 1.8))
        arr[pad_y + y, pad_x : pad_x + inner_w] = np.clip(row_rgb + streak, 0, 255).astype(
            np.uint8
        )

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer & inner bevel borders
    draw.rectangle(
        [pad_x, pad_y, tex_w - pad_x - 1, tex_h - pad_y - 1],
        outline=border_c,
        width=5,
    )
    draw.rectangle(
        [pad_x + 11, pad_y + 11, tex_w - pad_x - 12, tex_h - pad_y - 12],
        outline=acc_c,
        width=2,
    )

    # Corner mounting studs for realistic architectural hardware
    if spec.style.startswith("doorplate") or spec.style in ("elec_yellow", "fire_red", "explicit_blue"):
        screw_r = 7
        for sx in (pad_x + 24, tex_w - pad_x - 25):
            for sy in (pad_y + 24, tex_h - pad_y - 25):
                draw.ellipse(
                    [sx - screw_r, sy - screw_r, sx + screw_r, sy + screw_r],
                    fill=acc_c,
                    outline=(60, 60, 60),
                    width=1,
                )

    # Fit bold typography to ~58% of plaque height and <= 80% of plaque width
    target_h = int(tex_h * 0.56)
    max_text_w = int(tex_w * 0.80)
    font_size = target_h
    font = _load_font(spec.text, font_size)
    while font_size > 28:
        font = _load_font(spec.text, font_size)
        bbox = draw.textbbox((0, 0), spec.text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_text_w and th <= int(tex_h * 0.64):
            break
        font_size -= 6

    bbox = draw.textbbox((0, 0), spec.text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (tex_w - tw) // 2 - bbox[0]
    ty = (tex_h - th) // 2 - bbox[1]

    # Subtle contrast drop-shadow only on dark backgrounds
    if sum(top_c) < 260:
        draw.text((tx + 2, ty + 2), spec.text, font=font, fill=(10, 12, 18))
    draw.text((tx, ty), spec.text, font=font, fill=txt_c)
    return img


def write_obj_and_mtl(
    obj_path: Path,
    mtl_path: Path,
    texture_rel_to_mtl: str,
    width_m: float,
    height_m: float,
    thickness_m: float = 0.012,
    mat_name: str = "SignFaceMat",
) -> None:
    """Write 3D plaque OBJ + MTL with +X outward normal and non-inverted UVs.

    Coordinate frame of the plaque mesh:
      - +X : outward normal facing viewer (front face at x = +thickness/2)
      - -Y .. +Y : horizontal left-to-right width when viewed from +X looking -X
      - -Z .. +Z : vertical bottom-to-top height
    """
    hx = 0.5 * thickness_m
    hy = 0.5 * width_m
    hz = 0.5 * height_m

    mtl_content = (
        f"# Auto-generated architectural plaque material\n"
        f"newmtl {mat_name}\n"
        f"Ka 1.000 1.000 1.000\n"
        f"Kd 1.000 1.000 1.000\n"
        f"Ks 0.120 0.120 0.120\n"
        f"Ns 32.0\n"
        f"d 1.0\n"
        f"illum 2\n"
        f"map_Kd {texture_rel_to_mtl}\n\n"
        f"newmtl PlaqueRimMat\n"
        f"Ka 0.250 0.250 0.270\n"
        f"Kd 0.300 0.300 0.320\n"
        f"Ks 0.200 0.200 0.200\n"
        f"Ns 16.0\n"
        f"d 1.0\n"
        f"illum 2\n"
    )
    mtl_path.write_text(mtl_content, encoding="utf-8")

    obj_lines = [
        "# Architectural Doorplate 3D Mesh (+X front face, +Y right, +Z up)",
        f"mtllib {mtl_path.name}",
        # Front face vertices (+X)
        f"v {hx:.5f} {-hy:.5f} {-hz:.5f}",  # 1: front bottom-left
        f"v {hx:.5f} {hy:.5f} {-hz:.5f}",   # 2: front bottom-right
        f"v {hx:.5f} {hy:.5f} {hz:.5f}",    # 3: front top-right
        f"v {hx:.5f} {-hy:.5f} {hz:.5f}",   # 4: front top-left
        # Back face vertices (-X)
        f"v {-hx:.5f} {-hy:.5f} {-hz:.5f}", # 5: back bottom-left
        f"v {-hx:.5f} {hy:.5f} {-hz:.5f}",  # 6: back bottom-right
        f"v {-hx:.5f} {hy:.5f} {hz:.5f}",   # 7: back top-right
        f"v {-hx:.5f} {-hy:.5f} {hz:.5f}",  # 8: back top-left
        # Texture coordinates
        "vt 0.0000 0.0000",  # 1: bottom-left
        "vt 1.0000 0.0000",  # 2: bottom-right
        "vt 1.0000 1.0000",  # 3: top-right
        "vt 0.0000 1.0000",  # 4: top-left
        # Normals
        "vn 1.0000 0.0000 0.0000",   # 1: +X
        "vn -1.0000 0.0000 0.0000",  # 2: -X
        "vn 0.0000 1.0000 0.0000",   # 3: +Y
        "vn 0.0000 -1.0000 0.0000",  # 4: -Y
        "vn 0.0000 0.0000 1.0000",   # 5: +Z
        "vn 0.0000 0.0000 -1.0000",  # 6: -Z
        # Front textured face (CCW when viewed from +X)
        f"usemtl {mat_name}",
        "f 1/1/1 2/2/1 3/3/1",
        "f 1/1/1 3/3/1 4/4/1",
        # Back & rim faces
        "usemtl PlaqueRimMat",
        "f 6//2 5//2 8//2",
        "f 6//2 8//2 7//2",
        "f 2//3 6//3 7//3",
        "f 2//3 7//3 3//3",
        "f 5//4 1//4 4//4",
        "f 5//4 4//4 8//4",
        "f 4//5 3//5 7//5",
        "f 4//5 7//5 8//5",
        "f 5//6 6//6 2//6",
        "f 5//6 2//6 1//6",
        "",
    ]
    obj_path.write_text("\n".join(obj_lines), encoding="utf-8")


def write_gazebo_model_bundle(base_dir: Path, spec: SignSpec, png_img: Image.Image) -> Dict[str, str]:
    """Create complete Ignition Gazebo 6 / Classic model folder + shared mesh/texture files."""
    tex_dir = base_dir / "textures"
    mesh_dir = base_dir / "meshes"
    model_dir = base_dir / "models" / f"sign_{spec.slug}"
    model_mesh_dir = model_dir / "meshes"
    model_tex_dir = model_dir / "materials" / "textures"

    for d in (tex_dir, mesh_dir, model_mesh_dir, model_tex_dir):
        d.mkdir(parents=True, exist_ok=True)

    shared_png = tex_dir / f"{spec.slug}.png"
    png_img.save(shared_png, format="PNG")

    shared_obj = mesh_dir / f"sign_{spec.slug}.obj"
    shared_mtl = mesh_dir / f"sign_{spec.slug}.mtl"
    write_obj_and_mtl(
        obj_path=shared_obj,
        mtl_path=shared_mtl,
        texture_rel_to_mtl=f"../textures/{spec.slug}.png",
        width_m=spec.width_m,
        height_m=spec.height_m,
        thickness_m=spec.thickness_m,
        mat_name=f"Mat_{spec.slug}",
    )

    # Self-contained Gazebo model directory for IGN_GAZEBO_RESOURCE_PATH
    model_png = model_tex_dir / f"{spec.slug}.png"
    png_img.save(model_png, format="PNG")
    model_obj = model_mesh_dir / f"sign_{spec.slug}.obj"
    model_mtl = model_mesh_dir / f"sign_{spec.slug}.mtl"
    write_obj_and_mtl(
        obj_path=model_obj,
        mtl_path=model_mtl,
        texture_rel_to_mtl=f"../materials/textures/{spec.slug}.png",
        width_m=spec.width_m,
        height_m=spec.height_m,
        thickness_m=spec.thickness_m,
        mat_name=f"Mat_{spec.slug}",
    )

    config_xml = (
        '<?xml version="1.0"?>\n'
        "<model>\n"
        f"  <name>sign_{spec.slug}</name>\n"
        "  <version>1.0</version>\n"
        '  <sdf version="1.8">model.sdf</sdf>\n'
        f"  <description>Procedural doorplate/sign plaque for {spec.text}</description>\n"
        "</model>\n"
    )
    (model_dir / "model.config").write_text(config_xml, encoding="utf-8")

    sdf_xml = (
        '<?xml version="1.0"?>\n'
        '<sdf version="1.8">\n'
        f'  <model name="sign_{spec.slug}">\n'
        "    <static>true</static>\n"
        '    <link name="plaque_link">\n'
        '      <visual name="plaque_visual">\n'
        "        <cast_shadows>false</cast_shadows>\n"
        "        <geometry>\n"
        "          <mesh>\n"
        f"            <uri>model://sign_{spec.slug}/meshes/sign_{spec.slug}.obj</uri>\n"
        "          </mesh>\n"
        "        </geometry>\n"
        "        <material>\n"
        "          <ambient>1.0 1.0 1.0 1.0</ambient>\n"
        "          <diffuse>1.0 1.0 1.0 1.0</diffuse>\n"
        "          <specular>0.12 0.12 0.12 1.0</specular>\n"
        "          <emissive>0.18 0.18 0.18 1.0</emissive>\n"
        "          <pbr>\n"
        "            <metal>\n"
        f"              <albedo_map>model://sign_{spec.slug}/materials/textures/{spec.slug}.png</albedo_map>\n"
        "              <roughness>0.55</roughness>\n"
        "              <metalness>0.08</metalness>\n"
        "            </metal>\n"
        "          </pbr>\n"
        "        </material>\n"
        "      </visual>\n"
        "    </link>\n"
        "  </model>\n"
        "</sdf>\n"
    )
    (model_dir / "model.sdf").write_text(sdf_xml, encoding="utf-8")

    return {
        "slug": spec.slug,
        "text": spec.text,
        "category": spec.category,
        "width_m": spec.width_m,
        "height_m": spec.height_m,
        "recommended_z_m": spec.recommended_z_m,
        "texture_png": str(shared_png),
        "mesh_obj": str(shared_obj),
        "model_dir": str(model_dir),
        "model_uri": f"model://sign_{spec.slug}",
    }


def render_simulated_corridor_view(
    plaques: Sequence[Tuple[np.ndarray, float, float, Tuple[float, float, float], float]],
    img_w: int = 960,
    img_h: int = 720,
    hfov_deg: float = 78.0,
    camera_height_m: float = 0.43,
    camera_pitch_rad: float = 0.0,
) -> np.ndarray:
    """Synthesize a perspective corridor BGR frame with 3D-projected doorplate textures.

    Each entry in `plaques` is:
      `(tex_bgr, width_m, height_m, center_xyz_world, plaque_yaw_rad)`
    where world frame has camera at `(0, 0, camera_height_m)` looking along `+X_world`,
    `+Y_world` left, `+Z_world` up, and `plaque_yaw_rad` is the outward normal's yaw
    in world XY (`math.pi` faces `-X` directly back toward the camera; `-math.pi/2` on
    a left corridor wall faces `-Y` right across the corridor, etc.).
    """
    canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    half_fov = 0.5 * math.radians(hfov_deg)
    fx = (0.5 * img_w) / math.tan(half_fov)
    fy = fx
    cx, cy = 0.5 * img_w, 0.5 * img_h

    # Subtle architectural corridor background (ceiling, walls, floor horizon)
    horizon_v = int(round(cy - fy * math.tan(camera_pitch_rad)))
    for v in range(img_h):
        if v < max(0, horizon_v - int(0.32 * img_h)):
            canvas[v, :] = (218, 222, 226)  # ceiling
        elif v < horizon_v + int(0.10 * img_h):
            shade = int(202 - 16 * abs(v - horizon_v) / max(1, img_h // 2))
            canvas[v, :] = (shade - 6, shade - 2, shade + 4)  # painted plaster wall
        else:
            t = min(1.0, (v - horizon_v) / max(1.0, float(img_h - horizon_v)))
            fl_c = int(145 - 35 * t)
            canvas[v, :] = (fl_c, fl_c + 3, fl_c + 6)  # corridor floor tile

    # Camera rotation: world (X_fwd, Y_left, Z_up) -> pitched camera -> optical (X_right, Y_down, Z_fwd)
    cp = math.cos(camera_pitch_rad)
    sp = math.sin(camera_pitch_rad)

    def world_to_pixel(pt_w: np.ndarray) -> Optional[Tuple[float, float]]:
        rel = pt_w - np.array([0.0, 0.0, camera_height_m], dtype=np.float64)
        # Rotate by downward pitch +theta around +Y_left:
        # x_cam =  cp * rel_x - sp * rel_z
        # y_cam =  rel_y
        # z_cam =  sp * rel_x + cp * rel_z
        x_cam = cp * rel[0] - sp * rel[2]
        y_cam = rel[1]
        z_cam = sp * rel[0] + cp * rel[2]
        if x_cam <= 0.15:
            return None
        z_opt = x_cam
        x_opt = -y_cam
        y_opt = -z_cam
        u = cx + fx * (x_opt / z_opt)
        v = cy + fy * (y_opt / z_opt)
        return (u, v)

    for tex_bgr, w_m, h_m, center_xyz, normal_yaw in plaques:
        c_vec = np.asarray(center_xyz, dtype=np.float64)
        # Outward normal n = (cos(yaw), sin(yaw), 0). When viewer looks at front of plaque,
        # plaque right-hand horizontal axis (left->right on texture) is (-sin(yaw), cos(yaw), 0)
        # Wait: check normal_yaw = pi (facing -X toward camera at origin):
        # camera looks +X; camera right is -Y_world!
        # Let's check: n = (-1, 0, 0), up = (0, 0, 1).
        # View vector from camera to sign is +X = -n. Right on screen = (-n) x up = (1,0,0)x(0,0,1) = (0, -1, 0)!
        n_vec = np.array([math.cos(normal_yaw), math.sin(normal_yaw), 0.0], dtype=np.float64)
        up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right_on_plaque = np.cross(-n_vec, up_vec)
        norm_r = float(np.linalg.norm(right_on_plaque))
        if norm_r < 1e-6:
            continue
        right_on_plaque /= norm_r

        # Optional door frame context behind elevated doorplates
        if c_vec[2] >= 1.25:
            door_corners_3d = [
                c_vec - 0.45 * right_on_plaque + np.array([0.0, 0.0, 2.05 - c_vec[2]]),
                c_vec + 0.45 * right_on_plaque + np.array([0.0, 0.0, 2.05 - c_vec[2]]),
                c_vec + 0.45 * right_on_plaque + np.array([0.0, 0.0, -c_vec[2]]),
                c_vec - 0.45 * right_on_plaque + np.array([0.0, 0.0, -c_vec[2]]),
            ]
            door_uv = [world_to_pixel(p) for p in door_corners_3d]
            if all(p is not None for p in door_uv):
                d_poly = np.array(door_uv, dtype=np.int32)
                cv2.fillConvexPoly(canvas, d_poly, (142, 152, 165))
                cv2.polylines(canvas, [d_poly], True, (105, 112, 122), 2, cv2.LINE_AA)

        # 4 corners of plaque matching PNG top-left, top-right, bottom-right, bottom-left
        corners_3d = [
            c_vec - 0.5 * w_m * right_on_plaque + 0.5 * h_m * up_vec,  # top-left
            c_vec + 0.5 * w_m * right_on_plaque + 0.5 * h_m * up_vec,  # top-right
            c_vec + 0.5 * w_m * right_on_plaque - 0.5 * h_m * up_vec,  # bottom-right
            c_vec - 0.5 * w_m * right_on_plaque - 0.5 * h_m * up_vec,  # bottom-left
        ]
        dst_uv = [world_to_pixel(p) for p in corners_3d]
        if any(p is None for p in dst_uv):
            continue

        th, tw = tex_bgr.shape[:2]
        src_pts = np.array(
            [[0.0, 0.0], [tw - 1.0, 0.0], [tw - 1.0, th - 1.0], [0.0, th - 1.0]],
            dtype=np.float32,
        )
        dst_pts = np.array(dst_uv, dtype=np.float32)
        homog = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            tex_bgr,
            homog,
            (img_w, img_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst_pts).astype(np.int32), 255)
        canvas[mask > 0] = warped[mask > 0]

    return canvas


def generate_all_assets(output_dir: Path) -> Dict[str, Dict[str, str]]:
    """Generate all PNG textures, OBJ+MTL meshes, Gazebo models, manifest, and SDF snippets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Dict[str, str]] = {}
    sdf_snippets: List[str] = [
        "<!-- Auto-generated Gazebo Sign Snippets -->",
        f"<!-- Add {output_dir / 'models'} to IGN_GAZEBO_RESOURCE_PATH -->",
        "",
    ]

    for spec in DEFAULT_SIGN_SPECS:
        img = render_plaque_png(spec)
        info = write_gazebo_model_bundle(output_dir, spec, img)
        manifest[spec.slug] = info
        sdf_snippets.append(
            f"<!-- {spec.category}: {spec.text} ({spec.width_m}m x {spec.height_m}m, z~{spec.recommended_z_m}m) -->\n"
            f"<include>\n"
            f"  <name>sign_{spec.slug}_inst</name>\n"
            f"  <uri>model://sign_{spec.slug}</uri>\n"
            f"  <pose>0.0 0.0 {spec.recommended_z_m:.2f} 0 0 0</pose>\n"
            f"</include>\n"
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "sdf_snippets.sdf").write_text("\n".join(sdf_snippets), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural doorplate textures & Gazebo meshes.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "gazebo_signs",
        help="Destination directory for generated Gazebo sign textures and models.",
    )
    args = parser.parse_args()
    manifest = generate_all_assets(args.output_dir)
    print(f"Generated {len(manifest)} architectural sign assets in {args.output_dir}")


if __name__ == "__main__":
    main()
