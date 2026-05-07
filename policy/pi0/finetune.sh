train_config_name=$1
model_name=$2
gpu_use=$3

export CUDA_VISIBLE_DEVICES=$gpu_use
echo $CUDA_VISIBLE_DEVICES
export XDG_CACHE_HOME=/root/workspace/RoboTwin/data
# 在config.py中的TrainConfig设置resume: bool = True  可以断点续训
# 在pi0.py中的Pi0Config中设置 action_dim: int = 32  换为16才可以
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py $train_config_name --exp-name=$model_name
# XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py $train_config_name --exp-name=$model_name --overwrite
