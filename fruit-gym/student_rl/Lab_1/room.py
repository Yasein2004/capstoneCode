
print('the file worked')
import mujoco
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

xml = "<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"
for i in range(3):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    r = MujocoRenderer(m, d, width=64, height=64)
    r._get_viewer("rgb_array")
    r.close()
    print("ok", i)