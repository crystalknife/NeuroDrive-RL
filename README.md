# NeuroDrive-RL

**A reinforcement learning agent that learns to drive in the CARLA simulator, built with PPO in PyTorch.**

![Python](https://img.shields.io/badge/python-3.7-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO-EE4C2C?logo=pytorch&logoColor=white)
![CARLA](https://img.shields.io/badge/CARLA-0.9.8-1f425f)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![NeuroDrive-RL in CARLA](assets/carla_demo.png)

The agent controls a car's steering and throttle on urban roads in CARLA. Each step it sees a front camera image and a few navigation features, and a PPO policy decides how to steer and accelerate. Routes get longer and harder as training goes on.

**Videos:** [training runs and driving demos on YouTube](https://www.youtube.com/playlist?list=PL6aJqhgPNXeNGooHA03PgbWJ0vP2xuTUs)

## How it works

![Architecture](assets/architecture_diagram.png)

| Part | Design |
|---|---|
| **Observation** | A 160×80 front camera frame, compressed by a CNN encoder into a 95-value latent vector, plus 7 navigation features (speed, distance from lane centre, angle to the road, distance to the next waypoint, direction to it, road curvature): a 102-value state |
| **Action** | Continuous `[steer, throttle]`, with steering smoothing before it is applied to the car |
| **Algorithm** | Proximal Policy Optimization with an actor-critic network, a rollout buffer, reward normalization and a decaying exploration noise (`networks/ppo/`) |
| **Reward** | Pointing toward the road ahead (main signal), staying near the lane centre, a small bonus for staying alive and for speed, and a large penalty for collisions (`simulation/environment.py`) |
| **Curriculum** | Five levels, from short straight routes to full-map routes; the level rises every 200 episodes (`parameters.py`) |
| **Simulation** | Synchronous CARLA at 20 FPS, with sensors and connection retries handled in `simulation/` |

All hyperparameters live in one file, [`parameters.py`](parameters.py).

## Results

The trained agent follows lanes on straight roads and handles gentle curves. Results for the harder curriculum levels (long routes with sharp turns) are not reported yet. The YouTube playlist shows training progression and test drives.

## Quickstart

**Requirements:** Windows 10/11, Python 3.7, [CARLA 0.9.8](https://github.com/carla-simulator/carla/releases/tag/0.9.8), and a GPU is strongly recommended.

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Add CARLA's Python API to your path (adjust to where you extracted CARLA):

   ```bash
   export PYTHONPATH=$PYTHONPATH:<CARLA_ROOT>/PythonAPI/carla/dist/carla-0.9.8-py3.7-win-amd64.egg
   ```

3. Start the simulator. Off-screen rendering is fastest for training:

   ```bash
   CarlaUE4.exe -RenderOffScreen -quality-level=Low      # training
   CarlaUE4.exe -quality-level=Low -windowed -ResX=800 -ResY=600   # watching it drive
   ```

4. Train, or test a saved checkpoint:

   ```bash
   python continuous_driver.py --mode train --episodes 300 --difficulty 1
   python continuous_driver.py --mode test --checkpoint checkpoints/latest.pth --episodes 10 --difficulty 1
   ```

   `--difficulty` sets the starting curriculum level (1 to 5).

## Project layout

```text
continuous_driver.py   Entry point: training and testing loops, CLI
parameters.py          All settings: CARLA connection, sensors, PPO, reward, curriculum
autoencoder/           CNN encoder for camera frames
networks/ppo/          PPO algorithm and agent wrapper
simulation/            CARLA connection, environment (reward, termination), sensors
checkpoints/           Saved policy and encoder weights
```

## Limitations and next steps

- Trained and tested only in simulation, on a single CARLA version.
- No traffic lights, pedestrians or other vehicles yet.
- Planned: obstacle avoidance, traffic-signal handling, semantic segmentation input and multi-camera support.

## License

MIT. See [LICENSE](LICENSE). Built by [Balasubrahmanya A G](https://github.com/crystalknife).
