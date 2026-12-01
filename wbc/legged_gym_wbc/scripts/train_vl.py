# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
import os
from datetime import datetime
import isaacgym

from legged_gym_wbc import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from legged_gym_wbc.envs import *
from legged_gym_wbc.utils import get_args, task_registry
import torch
import wandb
import imageio
import time
import copy

from dashscope import MultiModalConversation
import dashscope 
import json
import re
from typing import Dict, Any

from datetime import datetime
from pathlib import Path

USE_VLM = True

NUM_VL_CHECK = 5
VL_CHECK_INTERVAL = 10000

def train(args):
    
    log_pth = LEGGED_GYM_ROOT_DIR + "/logs/{}/".format(args.proj_name) + args.exptid
    try:
        os.makedirs(log_pth)
    except:
        pass
    if args.debug:
        mode = "disabled"
        # args.rows = 6
        # args.cols = 2
        # args.num_envs = 128
    else:
        mode = "online"
    wandb.init(project=args.proj_name, name=args.exptid, mode=mode, dir=LEGGED_GYM_ENVS_DIR +"/logs")
    wandb.save(LEGGED_GYM_ENVS_DIR + "/manip_loco/b1z1_config.py", policy="now")
    wandb.save(LEGGED_GYM_ENVS_DIR + "/manip_loco/manip_loco.py", policy="now")

    total_infer_time = 5  # seconds, 60

    env_cfg_origin, train_cfg_origin = task_registry.copy_cfgs(name=args.task)

    previous_reward_scales = get_current_scales(env_cfg_origin)
    previous_updated_scales = {}
    previous_reasoning = "It was the first training iteration, so we used the default reward scales without adjustment."
    video_name = ""
    vlm_log_pth = "../../vlm_files/logs/"
    if USE_VLM:
        # -------------------------------- Training -------------------------------- #
        for it_vl in range(NUM_VL_CHECK):
            env_cfg = copy.deepcopy(env_cfg_origin)
            train_cfg = copy.deepcopy(train_cfg_origin)
            args_train = copy.deepcopy(args)
            args_train.headless = True
            if it_vl > 0:
                args_train.resume = True
                args_train.checkpoint = it_vl * VL_CHECK_INTERVAL
                vlm_output = call_vlm(previous_reward_scales, previous_updated_scales, previous_reasoning, video_name)
                save_vlm_evaluation_log(
                    log_dir=vlm_log_pth,
                    epoch=args_train.checkpoint,
                    video_path=video_name,
                    old_scales=previous_reward_scales,
                    vlm_response=vlm_output
                )

                # print("check vlm output")
                # print(previous_reward_scales)
                # print(previous_updated_scales)
                # print(previous_reasoning)
                # print(video_name)
                env_cfg_update, previous_reward_scales, previous_updated_scales, previous_reasoning = update_reward_scales(vlm_output, env_cfg)
                env_cfg_origin = copy.deepcopy(env_cfg_update)
                env_cfg = copy.deepcopy(env_cfg_update)

            env, _ = task_registry.make_env(name=args_train.task, args=args_train, env_cfg=env_cfg)
            ppo_runner, train_cfg, _ = task_registry.make_alg_runner(log_root = log_pth, env=env, name=args_train.task, args=args_train)
            # Change max_iterations into VL_CHECK_INTERVAL
            # ppo_runner.learn(num_learning_iterations=VL_CHECK_INTERVAL, init_at_random_ep_len=True)

            env.gym.destroy_sim(env.sim)
            if env.viewer is not None:
                env.gym.destroy_viewer(env.viewer)

            # -------------------------------- Infer for VL evaluation -------------------------------- #
            latest_checkpoint = (it_vl+1) * VL_CHECK_INTERVAL
            args_infer = copy.deepcopy(args)
            infer_env, infer_policy = get_infer_env_policy(args_infer, env_cfg_origin, train_cfg_origin, log_pth, latest_checkpoint)
            obs = infer_env.get_observations()
            dt_target = 1/60.0 

            # Initialize video writers
            mp4_writers = []
            infer_env.enable_viewer_sync = False
            for i in range(infer_env.num_envs):
                
                video_name = args_infer.exptid + f'-{i}-' + str(latest_checkpoint) +".mp4"
                run_name = log_pth.split("/")[-1]
                path = f"../../vlm_files/videos/{run_name}"
                if not os.path.exists(path):
                    os.makedirs(path)
                video_name = os.path.join(path, video_name)
                mp4_writer = imageio.get_writer(video_name, fps=30)
                mp4_writers.append(mp4_writer)

            t_infer_start = time.perf_counter()
            t0 = time.perf_counter()
            
            while time.perf_counter() - t_infer_start < total_infer_time: 
                t0 = time.perf_counter()
                actions = infer_policy(obs.detach(), hist_encoding=True)
                obs, _, rews, arm_rews, dones, infos = infer_env.step(actions)

                imgs = infer_env.render_record(mode='rgb_array')
                if imgs is not None:
                    for j in range(infer_env.num_envs):
                        mp4_writers[j].append_data(imgs[j])

                elapsed = time.perf_counter() - t0
                time.sleep(max(0, dt_target - elapsed))

            for mp4_writer in mp4_writers:
                mp4_writer.close()
            
            infer_env.gym.destroy_sim(infer_env.sim)
            if infer_env.viewer is not None:
                infer_env.gym.destroy_viewer(infer_env.viewer)
    else:
        env, env_cfg = task_registry.make_env(name=args.task, args=args)
        ppo_runner, train_cfg, _ = task_registry.make_alg_runner(log_root = log_pth, env=env, name=args.task, args=args)
        ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

def get_infer_env_policy(args_infer, env_cfg_origin, train_cfg_origin, log_pth, latest_checkpoint):
    
    # env_cfg, train_cfg = task_registry.copy_cfgs(name=args_infer.task)
    env_cfg = copy.deepcopy(env_cfg_origin)
    train_cfg = copy.deepcopy(train_cfg_origin)
    env_cfg.env.num_envs = 1
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_motor = False
    env_cfg.env.record_video = True
    args_infer.checkpoint = latest_checkpoint
    # args_infer.checkpoint = 40000

    env, _ = task_registry.make_env(name=args_infer.task, args=args_infer, env_cfg=env_cfg)
    env.reset()
    train_cfg.runner.resume = True
    
    ppo_runner, train_cfg, checkpoint, log_pth = task_registry.make_alg_runner(log_root = log_pth, env=env, name=args_infer.task, args=args_infer, train_cfg=train_cfg, return_log_dir=True)
    policy = ppo_runner.get_inference_policy(device=env.device, stochastic=args_infer.stochastic)
    return env, policy

def update_reward_scales(vlm_output, env_cfg):
    # example_output_text = {
    #     "suggested_scales": {
    #         "tracking_lin_vel": 8.0,
    #         "tracking_ang_vel": 3.5,
    #         "tracking_ee_world": 3.0,
    #         "feet_air_time": 1.0,
    #         "base_height": -2.0,
    #         "feet_drag": -0.2,
    #         "collision": -15.0
    #     },
    #     "reasoning": "机器人步态基本稳定但线速度跟踪偏弱（body drift明显），末端执行器存在轻微抖动且收敛慢，说明tracking_ee_world权重不足；feet_air_time过高导致步幅过大、足端触地冲击明显，应降低；base_height惩罚过强引发身体僵硬，适度减弱可提升柔顺性；feet_drag需加强以抑制微小拖地；collision惩罚应增大以防潜在碰撞风险。"
    # }
    env_cfg_update = copy.deepcopy(env_cfg)
    old_scales = get_current_scales(env_cfg_update)
    # vlm_output = example_output_text
    suggested_scales = vlm_output["suggested_scales"]
    updated_scales = {}
    for key, new_scale in suggested_scales.items():
        if hasattr(env_cfg_update.rewards.scales, key):
            old = getattr(env_cfg_update.rewards.scales, key)
            print(f"Updating {key}: {old} → {new_scale}")
            updated_scales[key] = f"{old} → {new_scale}"
            setattr(env_cfg_update.rewards.scales, key, float(new_scale))
    return env_cfg_update, old_scales, updated_scales, vlm_output["reasoning"]

def get_current_scales(env_cfg):
    """
    从环境配置中提取当前所有的 reward scales。
    假设 scales 是 env_cfg.rewards.scales 下的属性。
    """
    scales_obj = copy.deepcopy(env_cfg.rewards.scales)
    scales_dict = {}
    
    # 获取所有非私有、非方法的属性
    for attr in dir(scales_obj):
        if not attr.startswith('_') and not callable(getattr(scales_obj, attr)):
            try:
                value = getattr(scales_obj, attr)
                # 只保留数值类型（过滤掉可能的配置函数等）
                if isinstance(value, (int, float)):
                    scales_dict[attr] = float(value)
            except Exception:
                continue  # 跳过无法读取的属性
                
    return scales_dict

def call_vlm(current_reward_scales, previous_updated_scales, previous_reasoning, video_name):
    dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"
    # 将xxxx/test.mp4替换为你本地视频的绝对路径
    # local_path = "../../vlm_files/videos/latest_wbc.mp4"
    local_path = video_name
    video_path = f"file://{local_path}"

    reward_descriptions = {
        "tracking_lin_vel": "Encourages the robot to accurately track the given linear velocity commands in the X and Y directions. The more precise the tracking, the higher the reward.",
        "tracking_ang_vel": "Encourages the robot to accurately track the angular velocity command around the Z-axis (yaw). The more precise the tracking, the higher the reward.",
        "tracking_ee_world": "Encourages the robot arm's end-effector to precisely reach the desired pose in the world coordinate frame. The smaller the positional error, the higher the reward.",
        "feet_air_time": "Encourages longer foot air time (i.e., larger strides) to form an effective walking gait.",
        "feet_height": "Encourages the foot to maintain an appropriate height above the ground during the swing phase.",

        "tracking_contacts_shaped_force": "Penalizes excessive ground contact forces on legs that should be lifted (i.e., making contact when they shouldn't).",
        "tracking_contacts_shaped_vel": "Penalizes excessive foot tip velocity on legs that should be in contact with the ground (i.e., sliding when they should be stable).",
        "feet_drag": "Penalizes foot dragging when in contact with the ground (i.e., the foot sliding along the surface).",
        "feet_jerk": "Penalizes abrupt, discontinuous changes in foot contact forces (i.e., 'stomping' or excessive impact).",

        "base_height": "Penalizes deviation of the robot's base height from the preset target height.",
        "collision": "Penalizes collisions between the robot's torso or non-foot parts (e.g., arms, thighs) and the environment.",
        "alive": "A constant reward given continuously as long as the robot does not fall, encouraging survival.",
        "torques": "Penalizes excessive joint torques to reduce energy consumption and motor strain.",
        "delta_torques": "Penalizes drastic changes in joint torques between consecutive control steps, encouraging smooth output.",
        "dof_acc": "Penalizes excessive joint acceleration to avoid overly abrupt movements.",
        "action_rate": "Penalizes drastic changes in action commands between consecutive control steps, encouraging stable policy output.",
        "dof_pos_limits": "Penalizes joint positions approaching or exceeding their physical movement limits."
    }


    reward_desc_text = "\n".join([f"- {name}: {desc}" for name, desc in reward_descriptions.items()])
    current_reward_scales_text = "\n".join([f"- {name}: {desc}" for name, desc in current_reward_scales.items()])
    previous_update_reward_scales_text = "\n".join([f"- {name}: {desc}" for name, desc in previous_updated_scales.items()])

    messages = [
        {
            'role': 'system',
            'content': [
                {
                    "text": (
                        "You are a reinforcement learning expert specializing in designing reward scaling for quadruped robot + robotic arm systems." +
                        "Your task is: watch the video provided by the user, analyze the current controller's performance, and output a JSON object containing suggested adjustments to reward scales." +
                        "\n" +
                        "Requirements:\n" +
                        "1. Only output a valid JSON, no explanations, Markdown, or extra text.\n" +
                        "2. The JSON must contain two fields:\n" +
                        "   - 'suggested_scales': a dictionary with reward names (e.g., 'tracking_lin_vel') as keys and suggested float scales as values.\n" +
                        "   - 'reasoning': a short string explaining the main adjustment reason (based on video observation).\n" +
                        "3. You can only adjust the following reward scales (other values should be kept unchanged or ignored):\n" +
                        "   tracking_contacts_shaped_force, tracking_contacts_shaped_vel, feet_air_time, feet_height, " +
                        "tracking_ang_vel, tracking_lin_vel, torques, delta_torques, dof_acc, action_rate, dof_pos_limits, " +
                        "alive, collision, hip_pos, feet_jerk, feet_drag, base_height, tracking_ee_world\n" +
                        "The meanings of each reward function are as follows\n" + reward_desc_text +
                        "\n" +
                        "Note: A positive value encourages the behavior, while a negative value penalizes it. The larger the value, the stronger the influence."
                    )
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {"video": video_path, "fps": 10},
                {
                    "text": (
                        "The current reward scales are as follows\n" + current_reward_scales_text +
                        "Task Objectives:\n" +
                        "- The quadruped robot should move stably using a trotting gait, tracking the commanded linear velocity (x, y) and angular velocity (yaw). Prioritize this objective first. \n" +
                        "- The robotic arm's end-effector should reach the yellow desired pose (controlled by an inverse kinematics solver, but requires coordination with the legs).\n\n" +
                        "Please watch the video and analyze the following aspects:\n" +
                        "1. Does the robot accurately track the velocity commands? The commanded velocity is always non-zero! \n" +
                        "2. Is the end-effector stable and accurately reaching the target pose? Are there any jitter or deviation?\n" +
                        "3. Is the gait stable? Are there any dragging, excessive air time, or collision issues?\n" +
                        "4. How is the overall coordination?\n\n" +

                        "The previous adjustments to reward scales were as follows\n" + previous_update_reward_scales_text +
                        "The reasoning for previous adjustments was:\n" + previous_reasoning +
                        "Based on the video observation and other given information, please output suggested reward scale adjustments (only modify items you think need adjustment), and explain the reasoning."
                    )
                }
            ]
        }
    ]



    DASHSCOPE_API_KEY = "YOUR-API-KEY"
    ########################### For VLM call ############################
    # response = MultiModalConversation.call(
    #     # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
    #     # api_key=os.getenv('DASHSCOPE_API_KEY'),
    #     api_key=DASHSCOPE_API_KEY,
    #     # model='qwen3-vl-plus',  
    #     model='qwen3-vl-235b-a22b-instruct',
    #     messages=messages
    # )
    # vlm_output = json.loads(response.output.choices[0].message.content[0]["text"])
    #####################################################################

    ############################ For Testing ############################

    example_output_text = {
        "suggested_scales": {
            "tracking_lin_vel": 8.0,
            "tracking_ang_vel": 3.5,
            "tracking_ee_world": 3.0,
            "feet_air_time": 1.0,
            "base_height": -2.0,
            "feet_drag": -0.2,
            "collision": -15.0
        },
        # "reasoning": "机器人步态基本稳定但线速度跟踪偏弱（body drift明显），末端执行器存在轻微抖动且收敛慢，说明tracking_ee_world权重不足；feet_air_time过高导致步幅过大、足端触地冲击明显，应降低；base_height惩罚过强引发身体僵硬，适度减弱可提升柔顺性；feet_drag需加强以抑制微小拖地；collision惩罚应增大以防潜在碰撞风险。"
        "reasoning": f" video_name: {video_name}"
    }
    vlm_output = example_output_text

    ######################################################################

    print(vlm_output)
    return vlm_output

def save_vlm_evaluation_log(
    log_dir: str,
    epoch: int,
    video_path: str,
    old_scales: dict,
    vlm_response: dict,  # 包含 suggested_scales 和 reasoning
    raw_response_text: str = None  # 可选：原始模型输出，用于调试
):
    """
    将 LLM 评估结果保存为本地 JSON 日志文件。
    
    Args:
        log_dir: 日志保存目录（如 "./llm_logs"）
        epoch: 当前训练轮次
        video_path: 用于评估的视频路径
        old_scales: 调用 VLM 前的 reward scales（字典）
        vlm_response: suggested_scales 和 reasoning 组成的字典
        raw_response_text: （可选）原始模型输出文本
    """
    # 确保日志目录存在
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # 构建日志内容
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "epoch": epoch,
        "video_path": str(video_path),
        "old_scales": old_scales,
        "suggested_scales": vlm_response["suggested_scales"],
        "reasoning": vlm_response["reasoning"],
        "raw_response": raw_response_text  # 便于后期分析模型行为
    }
    
    # 生成唯一文件名（按 epoch 和时间）
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"vlm_eval_epoch_{epoch:06d}_{timestamp_str}.json")
    
    # 保存为 JSON（带缩进，便于阅读）
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(log_entry, f, indent=2, ensure_ascii=False)
    
    print(f"✅ VLM evaluation log saved to: {log_file}")


if __name__ == '__main__':
    args = get_args()
    train(args)


# {'suggested_scales': {'tracking_lin_vel': 3.0, 'tracking_ang_vel': 1.5, 'tracking_ee_world': 2.5, 'feet_air_time': 0.6, 'base_height': -1.0, 'torques': -2.5e-06}, 'reasoning': 'Robot still exhibits lag in velocity tracking and end-effector precision; gait is overly conservative. Increase task rewards to prioritize motion accuracy, further reduce penalties to encourage dynamic movement.'}
# ✅ VLM evaluation log saved to: ../../vlm_files/logs/vlm_eval_epoch_040000_20260205_182723.json
# Updating tracking_lin_vel: 2.5 → 3.0
# Updating tracking_ang_vel: 1.2 → 1.5
# Updating tracking_ee_world: 2.0 → 2.5
# Updating feet_air_time: 0.8 → 0.6
# Updating base_height: -1.5 → -1.0
# Updating torques: -5e-06 → -2.5e-06