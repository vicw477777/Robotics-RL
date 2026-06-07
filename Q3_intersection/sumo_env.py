import os
import sys
import numpy as np
from scipy.stats import truncnorm
from numpy import linalg as LA

# we need to import python modules from the $SUMO_HOME/tools directory
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

from sumolib import checkBinary  # noqa
import traci  # noqa

import gymnasium as gym
from gymnasium import spaces


class Sumo4M20Env(gym.Env):
    """
    SUMO 环境封装，支持：
      - ring 场景：状态是所有车的速度；
      - intersection 场景：状态为 [v_auto, headway, dv, N_t, mean_speed]。
    """

    metadata = {"render_modes": []}

    def __init__(self, road_network, controller, speed_goal, fixed_speed, random_seed):
        super().__init__()

        # ----------- 基本配置 -----------
        self.road_network = road_network  # "ring" 或 "intersection"
        self.controller = controller      # "RL", "fixed", "no_control"
        self.speed_goal = speed_goal
        self.fixed_speed = fixed_speed
        self.random_seed = random_seed

        np.random.seed(self.random_seed)
        self.ran_fn = truncnorm.rvs
        self.ran_trunc_low = -1.96
        self.ran_trunc_up = 1.96

        self.auto_maxspeed = 30.0
        self.step_length = 1.0
        self.action_step_length = 1.0

        self.GUI = False

        # ----------- 动作空间：1 维加速度 -----------
        self.min_action = -1.0
        self.max_action = 1.0
        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float64
        )

        # ----------- 状态空间 & 统计量 -----------
        if self.road_network == "ring":
            self.num_vehicles = 22
            self.low_state = np.zeros((self.num_vehicles,), dtype=np.float64)
            self.high_state = np.ones((self.num_vehicles,), dtype=np.float64) * self.auto_maxspeed

            self.speed_all_steps = np.empty((0, self.num_vehicles))
            self.distance_all_steps = np.empty((0, self.num_vehicles))
            self.fuel_all_steps = np.empty((0, self.num_vehicles))
        else:
            # [v_auto, headway, dv, N_veh, mean_speed]
            self.low_state = np.array(
                [0.0, 0.0, -self.auto_maxspeed, 0.0, 0.0],
                dtype=np.float64,
            )
            self.high_state = np.array(
                [self.auto_maxspeed, 200.0, self.auto_maxspeed, 200.0, self.auto_maxspeed],
                dtype=np.float64,
            )

            self.speed_all_steps = np.empty((0, 1))
            self.distance_all_steps = np.empty((0, 1))
            self.fuel_all_steps = np.empty((0, 1))

        self.observation_space = spaces.Box(
            low=self.low_state, high=self.high_state, dtype=np.float64
        )

        # 每步 through-put（来自 detector 或 fallback）
        self.vehNum_all_steps = np.empty((0, 1))

        # RL 控制车辆 id
        self.rl_car_id = None
        self.car_id_list = None  # ring 场景用

        self.startsumo()

    # ============================================================
    #                   SUMO / TraCI 相关工具函数
    # ============================================================

    def _update_rl_car_id(self):
        """
        intersection（开放系统）中，从当前存在的车辆里选一辆作为 RL 控制对象。
        ring 场景则使用固定 car 列表。
        """
        if self.road_network == "ring":
            return

        try:
            veh_ids = list(traci.vehicle.getIDList())
        except traci.TraCIException:
            veh_ids = []

        if self.rl_car_id in veh_ids:
            return

        if len(veh_ids) == 0:
            self.rl_car_id = None
        else:
            veh_ids_sorted = sorted(veh_ids)
            self.rl_car_id = veh_ids_sorted[0]

    def _rl_car_exists(self):
        """检查当前 RL 车是否存在。"""
        if self.road_network != "ring":
            self._update_rl_car_id()

        if self.rl_car_id is None:
            return False

        try:
            veh_ids = traci.vehicle.getIDList()
        except traci.TraCIException:
            return False

        return self.rl_car_id in veh_ids

    def _get_vehNum_interval(self):
        """
        获取当前时间步 through-put：
          1) 优先使用 induction loop 的 IntervalVehicleNumber；
          2) 若没有配置感应线圈，则退化为 traci.simulation.getArrivedNumber()。
        """
        # 1) 尝试感应线圈
        if getattr(self, "detector", None) is not None:
            try:
                return float(traci.inductionloop.getIntervalVehicleNumber(self.detector))
            except traci.TraCIException:
                pass

        # 2) fallback：每步到达终点的车辆数
        try:
            return float(traci.simulation.getArrivedNumber())
        except traci.TraCIException:
            return 0.0

    def startsumo(self):
        """启动 SUMO / SUMO-GUI。"""
        if not self.GUI:
            sumoBinary = checkBinary("sumo")
        else:
            sumoBinary = checkBinary("sumo-gui")

        traci.start(
            [
                sumoBinary,
                "-c",
                f"{self.road_network}_config/sumocfg.sumocfg",
                "--no-warnings",
                "True",
                "--seed",
                f"{self.random_seed}",
                "--step-length",
                f"{self.step_length}",
                "--default.action-step-length",
                f"{self.action_step_length}",
            ]
        )
        traci.simulationStep()

        # 车道信息
        self.laneIDlist = traci.lane.getIDList()
        self.total_length = sum(
            [traci.lane.getLength(lane) for lane in self.laneIDlist]
        )

        # 车长（用于需要时）
        try:
            veh_ids = traci.vehicle.getIDList()
        except traci.TraCIException:
            veh_ids = []
        if len(veh_ids) > 0:
            try:
                self.car_length = traci.vehicle.getLength(veh_ids[0])
            except traci.TraCIException:
                self.car_length = 5.0
        else:
            self.car_length = 5.0

        # 感应线圈 id
        try:
            loop_ids = traci.inductionloop.getIDList()
        except traci.TraCIException:
            loop_ids = []
        self.detector = loop_ids[0] if len(loop_ids) > 0 else None

        # ring 场景固定车辆 id 列表
        if self.road_network == "ring":
            self.rl_car_id = "auto_car.0"
            self.car_id_list = []
            for car in range(0, self.num_vehicles):
                if car == 0:
                    car_id = self.rl_car_id
                else:
                    car_id = f"car.{car - 1}"
                self.car_id_list.append(car_id)
        else:
            self.car_id_list = None
            self.rl_car_id = None
            self._update_rl_car_id()

        # 给 RL 车设置颜色（蓝色）便于识别
        if self._rl_car_exists():
            try:
                traci.vehicle.setColor(self.rl_car_id, (0, 0, 255, 255))
            except traci.TraCIException:
                pass

    # ============================================================
    #                       观测 & 信息
    # ============================================================

    def get_obs_info(self):
        if self.road_network == "ring":
            car_speed = np.zeros((self.num_vehicles,), dtype=np.float64)
            car_distance = np.zeros((self.num_vehicles,), dtype=np.float64)
            fuel_step = np.zeros((self.num_vehicles,), dtype=np.float64)

            for car, car_id in enumerate(self.car_id_list):
                # 速度
                try:
                    speed = traci.vehicle.getSpeed(car_id)
                except traci.TraCIException:
                    speed = 0.0
                if speed < 0:
                    speed = 0.0
                car_speed[car] = speed

                # 距离
                try:
                    dist = traci.vehicle.getDistance(car_id)
                except traci.TraCIException:
                    dist = 0.0
                car_distance[car] = dist

                # 燃油
                try:
                    fuel = traci.vehicle.getFuelConsumption(car_id)
                except traci.TraCIException:
                    fuel = -1.0
                if fuel < 0:
                    fuel = 0.0
                fuel_step[car] = fuel

            vehNum_interval = self._get_vehNum_interval()

            observation = car_speed
            info = {
                "distance": car_distance,
                "fuel": fuel_step,
                "vehNum_interval": vehNum_interval,
            }
            return observation, info

        # ----------- intersection / 开放系统 -----------
        try:
            veh_ids = list(traci.vehicle.getIDList())
        except traci.TraCIException:
            veh_ids = []
        N_t = len(veh_ids)

        car_distance = np.zeros((N_t,), dtype=np.float64)
        fuel_step = np.zeros((N_t,), dtype=np.float64)
        speeds = np.zeros((N_t,), dtype=np.float64)

        for idx, vid in enumerate(veh_ids):
            try:
                v = traci.vehicle.getSpeed(vid)
            except traci.TraCIException:
                v = 0.0
            if v < 0:
                v = 0.0
            speeds[idx] = v

            try:
                d = traci.vehicle.getDistance(vid)
            except traci.TraCIException:
                d = 0.0
            car_distance[idx] = d

            try:
                f = traci.vehicle.getFuelConsumption(vid)
            except traci.TraCIException:
                f = -1.0
            if f < 0:
                f = 0.0
            fuel_step[idx] = f

        if N_t > 0:
            mean_speed = float(np.mean(speeds))
            mean_distance = float(np.mean(car_distance))
            mean_fuel = float(np.mean(fuel_step))
        else:
            mean_speed = 0.0
            mean_distance = 0.0
            mean_fuel = 0.0

        # 更新 RL 车
        self._update_rl_car_id()

        if self.rl_car_id is not None:
            try:
                v_auto = traci.vehicle.getSpeed(self.rl_car_id)
            except traci.TraCIException:
                v_auto = 0.0

            try:
                leader_info = traci.vehicle.getLeader(self.rl_car_id)
                if leader_info is None:
                    headway = 200.0
                    v_lead = 0.0
                else:
                    leader_id, headway = leader_info
                    try:
                        v_lead = traci.vehicle.getSpeed(leader_id)
                    except traci.TraCIException:
                        v_lead = 0.0
            except traci.TraCIException:
                headway = 200.0
                v_lead = 0.0
        else:
            v_auto = 0.0
            headway = 200.0
            v_lead = 0.0

        dv = v_lead - v_auto
        vehNum_interval = self._get_vehNum_interval()

        observation = np.array(
            [v_auto, headway, dv, float(N_t), mean_speed],
            dtype=np.float64,
        )

        info = {
            "distance": car_distance,
            "fuel": fuel_step,
            "vehNum_interval": vehNum_interval,
            "all_speeds": speeds,
            "mean_speed": mean_speed,
            "N_t": N_t,
            "mean_distance": mean_distance,
            "mean_fuel": mean_fuel,
        }

        return observation, info

    def reward(self, state, info):
        """
        统一的奖励函数：
          - 对于 ring 场景：保持原来的 L2 形式，只依赖速度向量 state
          - 对于 intersection 场景：使用 mean_speed / flow / density / fuel 四个项
        """
        # ---------- ring：保持 Question B 的原奖励 ----------
        if self.road_network == "ring":
            # state: 所有车辆速度向量 (N,)
            # r = ||v_goal 1||_2 - ||state - v_goal 1||_2
            return float(
                LA.norm(np.ones_like(state) * self.speed_goal, ord=2)
                - LA.norm(state - self.speed_goal, ord=2)
            )

        # ---------- intersection：开放系统 ----------
        if info is None:
            return 0.0

        # 1) 平均车速项：越接近 v_goal 越好
        mean_speed = float(info.get("mean_speed", 0.0))
        v_goal = max(self.speed_goal, 1e-3)
        speed_term = mean_speed / v_goal              # 大致 0~1
        speed_term = np.clip(speed_term, 0.0, 1.5)

        # 2) 流量项：鼓励单位时间通过车辆数高
        vehNum_interval = float(info.get("vehNum_interval", 0.0))
        q_max = 3.0                                   # 经验上限，可按需要调整
        flow_term = vehNum_interval / q_max          # 大致 0~1
        flow_term = np.clip(flow_term, 0.0, 1.0)

        # 3) 拥堵惩罚：当前网络中车辆越多，惩罚越大
        N_t = float(info.get("N_t", 0.0))
        N_max = 30.0
        density_term = N_t / N_max                   # 大致 0~1
        density_term = np.clip(density_term, 0.0, 2.0)

        # 4) 燃油惩罚：平均燃油消耗越高越差
        mean_fuel = float(info.get("mean_fuel", 0.0))
        fuel_ref = 5.0                               # 标定值，可根据实际再调
        fuel_term = mean_fuel / (fuel_ref + 1e-6)
        fuel_term = np.clip(fuel_term, 0.0, 2.0)

        # ---- 新权重：速度 + 流量为主，兼顾拥堵和油耗 ----
        w_speed = 0.45
        w_flow = 0.35
        w_density = 0.10
        w_fuel = 0.10

        r = (
            w_speed * speed_term
            + w_flow * flow_term
            - w_density * density_term
            - w_fuel * fuel_term
        )
        return float(r)

    def step(self, input_signal):
        """
        执行一个仿真步：
          - ring 场景：控制固定的 auto_car.0；
          - intersection 场景：控制当前选中的 self.rl_car_id（可能会变化，也可能暂时不存在）。
        """
        # 先确定当前要控制哪辆车
        if self.road_network == "ring":
            # ring 场景：在 startsumo() 里我们已经把 rl_car_id 设成 "auto_car.0"
            ctrl_id = "auto_car.0"
        else:
            # intersection 场景：动态挑一辆 RL 车
            # （也可以不手动调，因为 _rl_car_exists 里会调用 _update_rl_car_id）
            self._update_rl_car_id()
            ctrl_id = self.rl_car_id

        # 帮助函数：当前这辆车是否存在于网络中？
        def ctrl_car_exists():
            if ctrl_id is None:
                return False
            try:
                return ctrl_id in traci.vehicle.getIDList()
            except traci.TraCIException:
                return False

        # 在调用 traci 之前，一定要先确认车存在
        if self.controller == "fixed":
            if ctrl_car_exists():
                traci.vehicle.setColor(ctrl_id, (0, 255, 0, 255))
                traci.vehicle.setSpeed(ctrl_id, self.fixed_speed)
        elif input_signal is not None:
            if ctrl_car_exists():
                traci.vehicle.setColor(ctrl_id, (255, 0, 0, 255))
                traci.vehicle.setAcceleration(ctrl_id, input_signal, self.step_length)
        else:  # (self.controller != "fixed") and (input_signal is None) i.e., no control
            if ctrl_car_exists():
                traci.vehicle.setColor(ctrl_id, (0, 0, 255, 255))

        # 走仿真一步
        traci.simulationStep()

        # 获取新的观测和 info
        observation, info = self.get_obs_info()

        # 奖励统一从 observation + info 计算
        reward = self.reward(observation, info)
        terminated = False
        truncated = False

        # 记录每步 through-put（vehNum_interval）用于之后算 flow
        if hasattr(self, "vehNum_all_steps") and self.vehNum_all_steps.size > 0:
            self.vehNum_all_steps = np.concatenate(
                (
                    self.vehNum_all_steps,
                    np.array([[info.get("vehNum_interval", 0.0)]]),
                ),
                axis=0,
            )
        else:
            self.vehNum_all_steps = np.array([[info.get("vehNum_interval", 0.0)]])

        return observation, reward, terminated, truncated, info




    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.startsumo()

        observation, info = self.get_obs_info()
        return observation, info
