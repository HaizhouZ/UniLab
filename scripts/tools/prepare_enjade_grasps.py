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


def _ball(*, surface_self_contact: bool = False):
    """Build a 158-node elastic solid with lumped mass from tetrahedron volumes."""
    from enjade.model.scene import ContactSettings, Model
    from scipy.spatial import Delaunay

    # A single off-axis lowest vertex makes the resting ball roll. Use
    # threefold symmetry so a level triangle supports the center of mass.
    def shell(count: int, *, phase: float = 0.0, pole: bool = False) -> np.ndarray:
        i = np.arange(count)
        z = (3 * i + 1.5) * 2 / (3 * count + int(pole)) - 1
        r = np.sqrt(1 - z**2)
        angle = np.pi * (3 - np.sqrt(5)) * i / 3 + phase
        rings = [
            np.column_stack((r * np.cos(angle + a), r * np.sin(angle + a), z))
            for a in np.arange(3) * (2 * np.pi / 3)
        ]
        if pole:
            rings.append(np.array([[0.0, 0.0, 1.0]]))
        return np.vstack(rings)

    radius = 0.032
    # Stagger the two shells to avoid coplanar tetrahedra.
    outer = shell(41, pole=True)
    inner = 0.56 * shell(11, phase=np.pi / 3)
    vertices = np.vstack((outer, inner, np.zeros(3))) * radius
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
        contact=ContactSettings(
            friction=0.85,
            plane_friction=0.85,
            capacity=32768,
            soft_self_contact=surface_self_contact,
        ),
        name="ball",
    )


def wuji(urdf: Path, *, surface_self_contact: bool = False):
    """Mount the official right hand on a vertical slide and attach a soft ball.

    Fit an analytic palm box and finger capsules to the vendor
    collision meshes while retaining the URDF inertial tensors.
    """
    import trimesh
    from enjade.model.primitive import Primitive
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
    for link in root.findall("./link"):
        lname = link.attrib["name"]
        for col in link.findall("./collision"):
            geom = col.find("./geometry")
            mesh_el = geom.find("./mesh") if geom is not None else None
            if mesh_el is None:
                continue
            shape = trimesh.load_mesh(urdf.parent / mesh_el.attrib["filename"], process=True)
            to_origin, extents = trimesh.bounds.oriented_bounds(shape)
            t_obb = np.linalg.inv(to_origin)
            order = np.argsort(extents)
            rot = t_obb[:3, :3][:, order].copy()
            if np.linalg.det(rot) < 0:
                rot[:, 0] = -rot[:, 0]
            ext = extents[order]
            trans = t_obb[:3, 3]
            orig_el = col.find("./origin")
            t_col = np.eye(4)
            if orig_el is not None:
                if "xyz" in orig_el.attrib:
                    t_col[:3, 3] = [float(x) for x in orig_el.attrib["xyz"].split()]
                if "rpy" in orig_el.attrib:
                    r, p, y = [float(x) for x in orig_el.attrib["rpy"].split()]
                    t_col[:3, :3] = trimesh.transformations.euler_matrix(r, p, y)[:3, :3]
            t_final = t_col @ np.block([[rot, trans[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            rpy = trimesh.transformations.euler_from_matrix(t_final[:3, :3])
            if orig_el is None:
                orig_el = ET.SubElement(col, "origin")
            orig_el.set("xyz", " ".join(f"{v:.7f}" for v in t_final[:3, 3]))
            orig_el.set("rpy", " ".join(f"{v:.7f}" for v in rpy))
            geom.remove(mesh_el)
            if "palm" in lname:
                box_el = ET.SubElement(geom, "box")
                box_el.set("size", " ".join(f"{v:.7f}" for v in ext))
            else:
                radius = (
                    0.5 * min(ext[0], ext[1])
                    if (ext[1] / max(ext[0], 1e-6) > 1.3)
                    else 0.25 * (ext[0] + ext[1])
                )
                cyl_el = ET.SubElement(geom, "cylinder")
                cyl_el.set("radius", f"{radius:.7f}")
                cyl_el.set("length", f"{ext[2]:.7f}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hand.urdf"
        tree.write(path)
        robot = load_urdf(path, joint_positions=q, analytic=True)
    for body in robot.bodies:
        body.primitives = tuple(
            Primitive.capsule(
                float(p.size[0]),
                max(0.0, float(p.size[1]) - float(p.size[0])),
                translation=p.translation,
                rotation=p.rotation,
            )
            if p.kind.value == "cylinder"
            else p
            for p in body.primitives
        )
    model = robot.to_model(_ball(surface_self_contact=surface_self_contact))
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
    parser.add_argument(
        "--wuji-surface-self-contact",
        action="store_true",
        help="Allow nonadjacent features of the Wuji ball surface to collide.",
    )
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, build, source in (("franka", franka, args.enjade), ("wuji", wuji, args.wuji_urdf)):
        if args.task in {name, "both"}:
            model = (
                wuji(source, surface_self_contact=args.wuji_surface_self_contact)
                if name == "wuji"
                else build(source)
            )
            model.validate()
            output = CACHE / f"{name}.npz"
            model.save(output)
            print(f"{output}: {model.soft_vertex_count} vertices, {model.joint_names}")
