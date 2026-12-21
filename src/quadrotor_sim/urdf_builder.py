"""Programmatic 3D URDF builder for the 6-DOF X-configuration quadrotor and procedural textures."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

from quadrotor_sim.config import QuadrotorParams


def write_quadrotor_urdf(path: str | Path, params: QuadrotorParams | None = None) -> Path:
    """Generate a clean 3D X-configuration quadrotor URDF with 4 spinning rotor joints."""
    p = params or QuadrotorParams()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    d = p.arm_offset
    arm_len = p.arm_length * 2.0

    # Four rotor hubs in body frame (+x forward, +y left, +z up)
    # Front rotors: bright orange/red; Rear rotors: cyan/blue for clear heading visibility
    rotors = [
        ("rotor_fl", +d, +d, "0.95 0.35 0.12 0.85"),
        ("rotor_fr", +d, -d, "0.95 0.35 0.12 0.85"),
        ("rotor_rr", -d, -d, "0.10 0.72 0.92 0.85"),
        ("rotor_rl", -d, +d, "0.10 0.72 0.92 0.85"),
    ]

    rotor_xml_parts = []
    for name, rx, ry, rgba in rotors:
        rotor_xml_parts.append(
            f"""
  <link name="{name}">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.005"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="2e-5"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.18 0.022 0.004"/>
      </geometry>
      <material name="{name}_mat">
        <color rgba="{rgba}"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 0 0.001" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="0.095" length="0.003"/>
      </geometry>
      <material name="{name}_disc_mat">
        <color rgba="{rgba.rsplit(' ', 1)[0]} 0.28"/>
      </material>
    </visual>
  </link>
  <joint name="{name}_joint" type="continuous">
    <parent link="base_link"/>
    <child link="{name}"/>
    <origin xyz="{rx:.5f} {ry:.5f} 0.042" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>"""
        )

    urdf_text = f"""<?xml version="1.0"?>
<robot name="quadrotor_x6dof">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{p.base_mass:.5f}"/>
      <inertia ixx="{p.ixx:.6f}" ixy="0.0" ixz="0.0"
               iyy="{p.iyy:.6f}" iyz="0.0"
               izz="{p.izz:.6f}"/>
    </inertial>

    <!-- Central carbon-fiber fuselage -->
    <visual>
      <origin xyz="0 0 0.01" rpy="0 0 0"/>
      <geometry><box size="0.16 0.13 0.048"/></geometry>
      <material name="carbon_dark"><color rgba="0.14 0.16 0.20 1.0"/></material>
    </visual>

    <!-- Top avionics dome -->
    <visual>
      <origin xyz="0.01 0 0.042" rpy="0 0 0"/>
      <geometry><box size="0.11 0.085 0.022"/></geometry>
      <material name="top_shell"><color rgba="0.24 0.28 0.35 1.0"/></material>
    </visual>

    <!-- Front heading camera indicator (+x) -->
    <visual>
      <origin xyz="0.095 0 0.012" rpy="0 0 0"/>
      <geometry><box size="0.032 0.055 0.028"/></geometry>
      <material name="front_cam"><color rgba="0.98 0.42 0.10 1.0"/></material>
    </visual>

    <!-- X-configuration diagonal arms -->
    <visual>
      <origin xyz="0 0 0.012" rpy="0 0 0.785398"/>
      <geometry><box size="{arm_len:.4f} 0.022 0.014"/></geometry>
      <material name="arm_gray"><color rgba="0.28 0.31 0.37 1.0"/></material>
    </visual>
    <visual>
      <origin xyz="0 0 0.012" rpy="0 0 -0.785398"/>
      <geometry><box size="{arm_len:.4f} 0.022 0.014"/></geometry>
      <material name="arm_gray"/>
    </visual>

    <!-- Motor bells at 4 rotor hubs -->
    <visual>
      <origin xyz="{+d:.5f} {+d:.5f} 0.026" rpy="0 0 0"/>
      <geometry><cylinder radius="0.018" length="0.024"/></geometry>
      <material name="motor_metal"><color rgba="0.55 0.58 0.64 1.0"/></material>
    </visual>
    <visual>
      <origin xyz="{+d:.5f} {-d:.5f} 0.026" rpy="0 0 0"/>
      <geometry><cylinder radius="0.018" length="0.024"/></geometry>
      <material name="motor_metal"/>
    </visual>
    <visual>
      <origin xyz="{-d:.5f} {-d:.5f} 0.026" rpy="0 0 0"/>
      <geometry><cylinder radius="0.018" length="0.024"/></geometry>
      <material name="motor_metal"/>
    </visual>
    <visual>
      <origin xyz="{-d:.5f} {+d:.5f} 0.026" rpy="0 0 0"/>
      <geometry><cylinder radius="0.018" length="0.024"/></geometry>
      <material name="motor_metal"/>
    </visual>

    <!-- Dual landing skids -->
    <visual>
      <origin xyz="0 0.085 -0.055" rpy="0 0 0"/>
      <geometry><box size="0.20 0.012 0.012"/></geometry>
      <material name="skid_dark"><color rgba="0.18 0.20 0.24 1.0"/></material>
    </visual>
    <visual>
      <origin xyz="0 -0.085 -0.055" rpy="0 0 0"/>
      <geometry><box size="0.20 0.012 0.012"/></geometry>
      <material name="skid_dark"/>
    </visual>
    <visual>
      <origin xyz="0.05 0.075 -0.025" rpy="0.2 0 0"/>
      <geometry><box size="0.012 0.012 0.062"/></geometry>
      <material name="skid_dark"/>
    </visual>
    <visual>
      <origin xyz="-0.05 0.075 -0.025" rpy="0.2 0 0"/>
      <geometry><box size="0.012 0.012 0.062"/></geometry>
      <material name="skid_dark"/>
    </visual>
    <visual>
      <origin xyz="0.05 -0.075 -0.025" rpy="-0.2 0 0"/>
      <geometry><box size="0.012 0.012 0.062"/></geometry>
      <material name="skid_dark"/>
    </visual>
    <visual>
      <origin xyz="-0.05 -0.075 -0.025" rpy="-0.2 0 0"/>
      <geometry><box size="0.012 0.012 0.062"/></geometry>
      <material name="skid_dark"/>
    </visual>

    <!-- Collision volume covering frame + rotor tips -->
    <collision>
      <origin xyz="0 0 0.005" rpy="0 0 0"/>
      <geometry><cylinder radius="0.26" length="0.11"/></geometry>
    </collision>
  </link>
  {"".join(rotor_xml_parts)}
</robot>
"""
    out.write_text(urdf_text, encoding="utf-8")
    return out


def write_floor_grid_texture(path: str | Path, size: int = 512) -> Path:
    """Create a crisp high-contrast arena floor grid texture PNG for PyBullet."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), color=(236, 240, 245))
    draw = ImageDraw.Draw(img)

    # Minor grid lines
    step_minor = size // 8
    for i in range(0, size, step_minor):
        draw.line([(i, 0), (i, size)], fill=(214, 222, 232), width=1)
        draw.line([(0, i), (size, i)], fill=(214, 222, 232), width=1)

    # Major border grid lines
    draw.rectangle([0, 0, size - 1, size - 1], outline=(168, 180, 198), width=4)
    img.save(out)
    return out
