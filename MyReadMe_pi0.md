# 采集数据
cd RoboTwin
bash collect_data.sh ${task_name} ${task_config} ${gpu_id}
bash collect_data.sh blocks_ranking_size efort_clean 0
bash collect_data.sh blocks_ranking_size efort_aloha 0


# 获得hdf5数据
cd policy/pi0
mkdir processed_data && mkdir training_data
bash process_data_pi0.sh ${task_name} ${task_config} ${expert_data_num}
bash process_data_pi0.sh blocks_ranking_size efort_clean 400
bash process_data_pi0.sh blocks_ranking_size efort_aloha 200


# 将其放置于training_data
mv /root/workspace/RoboTwin/policy/pi0/processed_data/blocks_ranking_size-efort-200 /root/workspace/RoboTwin/policy/pi0/training_data/efort
mv /root/workspace/RoboTwin/policy/pi0/processed_data/blocks_ranking_size-efort_aloha-200 /root/workspace/RoboTwin/policy/pi0/training_data/efort_aloha


# 添加数据保存的路径
export XDG_CACHE_HOME=/root/workspace/RoboTwin/data

# 生成lerobot数据，需要在generate.sh和convert_aloha_data_to_lerobot_robotwin_franka.py中更改
cd policy/pi0
# repo_id = blocks_ranking_size
bash generate.sh ${hdf5_path} ${repo_id}
bash generate_franka.sh ./training_data/efort/ blocks_ranking_size
bash generate_aloha.sh ./training_data/efort_aloha/ blocks_ranking_size

# 生成归一化文件
uv run scripts/compute_norm_stats.py --config-name ${train_config_name}
uv run scripts/compute_norm_stats.py --config-name pi0_base_franka_robotwin_lora
uv run scripts/compute_norm_stats.py --config-name pi0_base_aloha_robotwin_lora


# 微调
bash finetune.sh ${train_config_name} ${model_name} ${gpu_use}
bash finetune.sh pi0_base_franka_robotwin_lora efort 0
bash finetune.sh pi0_base_aloha_robotwin_lora efort_aloha 0

# 推理
bash eval.sh ${task_name} ${task_config} ${train_config_name} ${model_name} ${ckpt_setting} ${seed} ${gpu_id}
bash eval.sh blocks_ranking_size efort pi0_base_franka_robotwin_lora efort 13000 0 0
bash eval.sh blocks_ranking_size efort_aloha pi0_base_aloha_robotwin_lora efort_aloha 7000 0 0



