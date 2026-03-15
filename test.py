import torch
state_dict = torch.load("model/best_model_state.bin", map_location='cpu')

print("权重键名：")
for key in state_dict:
    if len(state_dict[key].shape) >= 2:  # 确保是二维或更高维
        print(f"{key}: {state_dict[key].shape}")
        print(f"→ 输入维度 = {state_dict[key].shape[1]}")
    else:
        print(f"{key}: {state_dict[key].shape} (一维，无输入维度概念)")