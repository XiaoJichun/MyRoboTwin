# 采集数据
cd RoboTwin
bash collect_data.sh ${task_name} ${task_config} ${gpu_id}
bash collect_data.sh blocks_ranking_size efort_clean 0
bash collect_data.sh blocks_ranking_size efort_aloha 0


# 准备训练数据
cd policy/DP
bash process_data.sh ${task_name} ${task_config} ${expert_data_num}
bash process_data.sh blocks_ranking_size efort_clean 400
bash process_data.sh blocks_ranking_size efort_aloha 200


# 微调
bash train.sh ${task_name} ${task_config} ${expert_data_num} ${seed} ${action_dim} ${gpu_id}
bash train.sh blocks_ranking_size efort_clean 200 0 16 0
bash train.sh blocks_ranking_size efort_aloha 200 0 14 0

# 推理
bash eval.sh ${task_name} ${task_config} ${ckpt_setting} ${expert_data_num} ${seed} ${gpu_id}
bash eval.sh blocks_ranking_size efort_clean efort_clean 200 0 0



