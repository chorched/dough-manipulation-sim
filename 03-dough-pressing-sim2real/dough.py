"""Dough pressing plant in MuJoCo 4.1: elasto-plastic flex FEM (von Mises J2 plasticity, MuJoCo >= 4.1)
pressed by a flat tool on a robot's vertical axis (stiff PD / impedance servo).

Fidelity levels (same material parameters, different discretisation):
  sim  : trilinear interpolated flex, 2x2x1 cells (55 DOF)  -> training model, ~4.5k steps/s
  hifi : quadratic interpolated flex, 2x2x2 cells            -> check
  full : per-tetrahedron FEM on all 144 vertices (433 DOF) -> 'real plant' stand-in, ~450 steps/s
"""

import mujoco, numpy as np

FID = {
    "sim": ('dof="trilinear" cellcount="2 2 1"', "Newton", 30),
    "hifi": ('dof="quadratic" cellcount="2 2 2"', "Newton", 50),
    "full": ("", "CG", 100),
}
SP = 0.012
COUNT = (6, 6, 4)
Y0 = 5e4
POIS = 0.45
TOOL_Z0, TOOL_HALF = 0.2, 0.006
DT = 0.002


def make_xml(fid="sim", young=Y0, yld=0.03):
    dofs, solver, it = FID[fid]
    cx, cy, cz = COUNT
    h = (cz - 1) * SP
    return f"""<mujoco>
 <option timestep="{DT}" integrator="discrete" solver="{solver}" iterations="{it}" tolerance="1e-8"/>
 <worldbody>
  <light pos="0.3 -0.3 0.6" dir="-0.5 0.5 -1" diffuse=".9 .9 .9"/><light pos="-0.3 0.2 0.5" dir="0.5 -0.3 -1" diffuse=".4 .4 .4" castshadow="false"/>
  <geom name="table" type="plane" rgba=".75 .78 .8 1" size=".5 .5 .1" friction="0.8"/>
  <body name="tool" pos="0 0 {TOOL_Z0}">
    <joint name="tz" type="slide" axis="0 0 1"/>
    <geom name="tool" type="box" size="0.07 0.07 {TOOL_HALF}" mass="1.0" friction="0.8" rgba=".6 .6 .7 1"/>
  </body>
  <body name="dough_frame" pos="0 0 {h/2 + 0.0021}">
   <flexcomp name="dough" type="grid" dim="3" {dofs} count="{cx} {cy} {cz}" spacing="{SP} {SP} {SP}"
     radius="0.002" mass="0.25" rgba=".93 .8 .55 1" flatskin="false">
    <elasticity young="{young}" poisson="{POIS}" damping="0.02" yield="{yld}"/>
    <contact condim="3" selfcollide="none" solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.8"/>
   </flexcomp>
  </body>
 </worldbody>
 <actuator><motor name="fz" joint="tz"/></actuator>
</mujoco>"""


class Plant:
    def __init__(self, fid="sim"):
        self.fid = fid
        self.m = mujoco.MjModel.from_xml_string(make_xml(fid))
        self.d = mujoco.MjData(self.m)
        self.K0 = self.m.flex_stiffness.copy()
        self.va = self.m.flex_vertadr[0]
        self.nv = self.m.flex_vertnum[0]
        self.gain = 1.0
        self.Kp, self.Kd = 3e4, 500.0

    def set_params(self, young, yld, damping=0.02, fric=0.8, gain=1.0):
        m = self.m
        m.flex_stiffness[:] = self.K0 * (young / Y0)  # StVK stiffness is linear in E at fixed Poisson ratio
        m.flex_yield[0, 0] = yld
        m.flex_damping[0] = damping
        m.flex_friction[0, 0] = fric
        m.geom_friction[:, 0] = fric
        self.gain = gain

    def top(self):  # dough top surface = highest vertex + contact radius
        return float(self.d.flexvert_xpos[self.va : self.va + self.nv, 2].max() + self.m.flex_radius[0])

    def tool_bottom(self):
        return TOOL_Z0 + self.d.qpos[0] - TOOL_HALF

    def servo(self, qref):
        d = self.d
        u = self.gain * (self.Kp * (qref - d.qpos[0]) - self.Kd * d.qvel[0]) + 9.81
        d.ctrl[0] = u
        return -(u - 9.81)  # press force the servo applies downward (what a wrist F/T sensor sees, approx.)

    def step(self, qref, n=1):
        F = 0.0
        for _ in range(n):
            F = self.servo(qref)
            mujoco.mj_step(self.m, self.d)
        return F

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.step(0.0, 60)
        return self.top()

    def park_and_settle(self, n=200):
        self.d.qpos[0] = 0.0
        self.d.qvel[0] = 0.0
        self.step(0.0, n)
        return self.top()
