import os
import sys
import numpy as np
from scipy.stats import truncnorm
from numpy import linalg as LA

# we need to import python modules from the $SUMO_HOME/tools directory
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

from sumolib import checkBinary  # noqa
import traci  # noqa

import gymnasium as gym
from gymnasium import spaces

class Sumo4M20Env(gym.Env):
    def __init__(self, road_network, controller, speed_goal, fixed_speed, random_seed):
        self.num_vehicles = 22
        self.auto_maxspeed = 30
        self.step_length = 1
        self.action_step_length = 1

        self.controller = controller
        self.road_network = road_network
        self.speed_goal = speed_goal
        self.fixed_speed = fixed_speed
        self.random_seed = random_seed
        np.random.seed(self.random_seed)
        self.ran_fn = truncnorm.rvs
        self.ran_trunc_low = -1.96
        self.ran_trunc_up = 1.96

        self.min_action = -1.0
        self.max_action = 1.0  #acc
        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float64
        )
        self.low_state = np.zeros((self.num_vehicles,), dtype=np.float64)
        self.high_state = np.ones((self.num_vehicles,), dtype=np.float64)*self.auto_maxspeed
        self.observation_space = spaces.Box(
            low=self.low_state, high=self.high_state, dtype=np.float64
        )

        self.speed_all_steps = np.empty((0, self.num_vehicles))
        self.distance_all_steps = np.empty((0, self.num_vehicles))
        self.fuel_all_steps = np.empty((0, self.num_vehicles))
        self.vehNum_all_steps = np.empty((0, 1))
        
        self.GUI = False#True
        
        self.startsumo()

    def startsumo(self):
        # this script has been called from the command line. It will start sumo as a server, then connect and run
        if not self.GUI:
            sumoBinary = checkBinary('sumo')
        else:
            sumoBinary = checkBinary('sumo-gui')

        traci.start([sumoBinary, "-c", f"{self.road_network}_config/sumocfg.sumocfg", "--no-warnings", "True", "--seed", f"{self.random_seed}", "--step-length", f"{self.step_length}", "--default.action-step-length", f"{self.action_step_length}"])
        traci.simulationStep()
        
        self.laneIDlist = traci.lane.getIDList()
        self.total_length = sum([traci.lane.getLength(f'{lane}') for lane in self.laneIDlist])
        
        self.car_length = traci.vehicle.getLength("car.0")
        traci.vehicle.setColor("auto_car.0", (0, 0, 255, 255))
        self.detector = 'detector1'
        
        # set test parameters
        self.car_id_list = []
        for car in range(0, self.num_vehicles):
            if car == 0:
                car_id = "auto_car.0"
            else:
                car_id = "car." + str(int(car-1))
            self.car_id_list.append(car_id)


    def reward(self, state):
        reward = LA.norm(np.ones_like(state)*self.speed_goal, ord=2) - LA.norm(state-self.speed_goal, ord=2)
        
        return reward

    
    def get_obs_info(self):
        car_speed = np.zeros((self.num_vehicles,))
        car_distance = np.zeros((self.num_vehicles,))
        fuel_step = np.zeros((self.num_vehicles,))

        for car, car_id in enumerate(self.car_id_list):
            #speed
            speed = traci.vehicle.getSpeed(car_id)
            if speed < 0:
                speed = 0
            car_speed[car] = speed
            
            #traveled distance
            car_distance[car] = traci.vehicle.getDistance(car_id)
            
            #fuel
            fuel = traci.vehicle.getFuelConsumption(car_id)
            if fuel < 0:
                fuel = 0
            fuel_step[car] = fuel
        
        #vehicle number detector
        vehNum_interval = traci.inductionloop.getIntervalVehicleNumber(self.detector)

        observation = car_speed
        info = {'distance': car_distance, 'fuel': fuel_step, 'vehNum_interval': vehNum_interval}

        return observation, info


    def step(self, input_signal):
        if self.controller == "fixed":
            traci.vehicle.setColor("auto_car.0", (0, 255, 0, 255))
            traci.vehicle.setSpeed("auto_car.0", self.fixed_speed)
        elif input_signal != None:
            traci.vehicle.setColor("auto_car.0", (255, 0, 0, 255))
            traci.vehicle.setAcceleration("auto_car.0", input_signal, self.step_length)
        else: #(self.controller != "fixed") and (input_signal == None) i.e., no control
            traci.vehicle.setColor("auto_car.0", (0, 0, 255, 255))
        traci.simulationStep()

        observation, info = self.get_obs_info()

        reward = self.reward(observation)
        terminated = False
        truncated = False
        
        self.speed_all_steps = np.concatenate((self.speed_all_steps, observation[np.newaxis, :]), axis=0)
        self.distance_all_steps = np.concatenate((self.distance_all_steps, info['distance'][np.newaxis, :]), axis=0)
        self.fuel_all_steps = np.concatenate((self.fuel_all_steps, info['fuel'][np.newaxis, :]), axis=0)
        self.vehNum_all_steps = np.concatenate((self.vehNum_all_steps, np.array([info['vehNum_interval']])[np.newaxis, :]), axis=0)

        return observation, reward, terminated, truncated, info
        
    def close(self):
        traci.close()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.startsumo()

        observation, info = self.get_obs_info()
        
        return observation, info
