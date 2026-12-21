"""Compile the two deformable grasp tasks without loading a recorded trajectory."""

from __future__ import annotations

import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import numpy as np

from unilab import ROOT_PATH

ROOT = ROOT_PATH.parents[1]
CACHE = ROOT / "cache/enjade"


def franka(source: Path):
    """Keep the demo's near corner and vertex spacing, with 18 cells per side."""
    from enjade import ClothCfg, ClothGridCfg, PlaneCfg, SceneCfg, URDFCfg
    from enjade.model.materials import ShellMaterial
    from enjade.model.scene import ContactSettings

    material = json.loads((source / "configs/franka/cloth.json").read_text())["material"]
    size = 0.37 * 18 / 40
    # Start above the grasp site with the fingers open. No time-dependent targets.
    arm = [-0.5871, 0.2449, -0.1600, -3.0032, -0.2623, 3.2508, 0.3030]
    q = {f"panda_joint{i}": x for i, x in enumerate(arm, 1)}
    q.update(panda_finger_joint1=0.025, panda_finger_joint2=0.025)
    model = SceneCfg(
        robot=URDFCfg(
            path=source / "examples/assets/panda/panda.urdf", joint_positions=q, stiffness=1e6
        ),
        cloth={
            "cloth": ClothCfg(
                geometry=ClothGridCfg(size=size, vertices_per_side=19),
                position=(0.20 + size / 2, -0.18025 + size / 2, 0.0005),
                material=ShellMaterial(**material),
            )
        },
        planes={"ground": PlaneCfg()},
        contact=ContactSettings(
            radius=0.0005,
            friction=1.6,
            plane_friction=0.7,
            stiffness=1600,
            beta=1000,
            damping=0,
            plane_damping=0,
            rest_exclusion=0.001,
            capacity=0,
        ),
        name="franka_cloth",
    ).to_model()
    for joint in model.joints:
        joint.target = q[joint.name]
        joint.kp, joint.kd = (1000.0, 18.8) if "finger" in joint.name else (800.0, 40.0)
    return model


def _ball():
    """Build a 158-node elastic solid with lumped mass from tetrahedron volumes."""
    from enjade.model.scene import ContactSettings, Model
    from scipy.spatial import Delaunay

    def shell(n):
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        r = np.sqrt(1 - z**2)
        angle = np.pi * (3 - np.sqrt(5)) * i
        return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))

    radius = 0.032
    vertices = np.vstack((shell(124), 0.56 * shell(33), np.zeros(3))) * radius
    vertices += (0.103, 0.002, radius + 0.0005)
    cells = Delaunay(vertices).simplices.copy()
    v = vertices[cells]
    volume = np.linalg.det(v[:, 1:] - v[:, :1]) / 6
    cells[volume < 0] = cells[volume < 0][:, [0, 1, 3, 2]]
    mass = np.zeros(len(vertices))
    np.add.at(mass, cells, 300 * abs(volume[:, None]) / 4)
    return Model.mesh(
        vertices,
        tets=cells,
        mass=mass,
        solid=(1e5, 0.3, 0.001),
        planes=[(0, 0, 1, 0)],
        contact=ContactSettings(friction=0.85, plane_friction=0.85, capacity=32768),
        name="ball",
    )


def wuji(urdf: Path):
    """Mount the official right hand on a vertical slide and attach a soft ball."""
    import trimesh
    from enjade.model.robot import load_urdf

    tree = ET.parse(urdf)
    root = tree.getroot()
    ET.SubElement(root, "link", name="world")
    lift = ET.SubElement(root, "joint", name="lift", type="prismatic")
    ET.SubElement(lift, "parent", link="world")
    ET.SubElement(lift, "child", link="right_palm_link")
    ET.SubElement(lift, "origin", xyz="0 0 0.102", rpy=f"0 {np.pi / 2} 0")
    ET.SubElement(lift, "axis", xyz="-1 0 0")
    ET.SubElement(lift, "limit", lower="-0.03", upper="0.15", effort="100", velocity="1")
    q = {"lift": 0.0}
    for finger in range(1, 6):
        pose = (0.65, 0.0, 0.1, 0.1) if finger == 1 else (0.32, 0, 0.4, 0.35)
        q.update({f"right_finger{finger}_joint{i}": x for i, x in enumerate(pose, 1)})
    with tempfile.TemporaryDirectory() as tmp:
        # Only collision surfaces enter the solver. Sample support points from
        # the vendor meshes and retain the URDF inertial tensors unchanged.
        directions = trimesh.creation.icosphere(subdivisions=1).vertices
        for i, mesh in enumerate(root.findall("./link/collision/geometry/mesh")):
            shape = trimesh.load_mesh(urdf.parent / mesh.attrib["filename"], process=True)
            support = np.argmax(shape.vertices @ directions.T, axis=0)
            path = Path(tmp) / f"{i}.obj"
            points = np.unique(shape.vertices[support].round(5), axis=0)
            trimesh.convex.convex_hull(points).export(path)
            mesh.set("filename", str(path))
        path = Path(tmp) / "hand.urdf"
        tree.write(path)
        robot = load_urdf(path, joint_positions=q)
    model = robot.to_model(_ball())
    # Match the demo's palm and same-digit exclusions, retaining inter-digit contact.
    digits = [body.name.split("_")[1] for body in model.bodies]
    model.data.excluded_body_pairs = np.asarray(
        [
            (i, j)
            for i, j in combinations(range(len(digits)), 2)
            if "palm" in (digits[i], digits[j]) or digits[i] == digits[j]
        ],
        dtype=np.int32,
    )
    for joint in model.joints:
        joint.target = q[joint.name]
        joint.kp, joint.kd = (
            (18000 * 64, 120 * 24) if joint.name == "lift" else (2 * 64, 0.012 * 24)
        )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enjade", type=Path, default=ROOT.parent / "enjade")
    parser.add_argument(
        "--wuji-urdf", type=Path, default=CACHE / "wuji-hand-description/urdf/right.urdf"
    )
    parser.add_argument("--task", choices=("franka", "wuji", "both"), default="both")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, build, source in (("franka", franka, args.enjade), ("wuji", wuji, args.wuji_urdf)):
        if args.task in {name, "both"}:
            model = build(source)
            model.validate()
            output = CACHE / f"{name}.npz"
            model.save(output)
            print(f"{output}: {model.soft_vertex_count} vertices, {model.joint_names}")
