#!/usr/bin/env python3
"""
快速开始：Qwen3-VL LoRA 微调完整工作流
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: str, description: str = ""):
    """执行命令"""
    if description:
        print(f"\n📌 {description}")
    print(f"$ {cmd}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ 命令失败: {cmd}")
        sys.exit(1)


def main():
    print("=" * 60)
    print("  Qwen3-VL LoRA 微调快速开始指南")
    print("=" * 60)
    
    # 步骤 1: 环境准备
    print("\n\n[步骤 1️⃣] 安装依赖环境")
    print("-" * 60)
    print("""
请在终端执行以下命令安装所需的依赖：

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers>=4.40.0
pip install peft
pip install pillow tqdm tensorboard
pip install qwen-vl-utils
pip install flash-attn --no-build-isolation  # 可选，推荐安装
    """)
    
    # 步骤 2: 数据准备
    print("\n\n[步骤 2️⃣] 数据准备")
    print("-" * 60)
    print("""
选项 A: 使用示例数据结构（推荐新手使用）
    python pyscripts/prepare_data.py create-sample ./data

选项 B: 验证自己的数据集
    python pyscripts/prepare_data.py validate ./data/data.json --image-base-dir ./data

数据格式说明：
    data/
    ├── data.json  # 包含 prompt 和 response 的 JSON 文件
    └── images/    # 灾难图像目录
        ├── pre_disaster_01.jpg
        ├── post_disaster_01.jpg
        └── ...

data.json 格式示例：
    [
        {
            "pre_image_path": "images/pre_01.jpg",
            "post_image_path": "images/post_01.jpg",
            "prompt": "灾害类型是什么？",
            "response": "这是地震灾害。"
        }
    ]
    """)
    
    # 步骤 3: 开始微调
    print("\n\n[步骤 3️⃣] 开始微调训练")
    print("-" * 60)
    print("""
基础训练命令：
    cd pyscripts
    python finetune_lora.py \\
        --data_dir ../data \\
        --output_dir ../checkpoints/qwen3vl-lora \\
        --num_train_epochs 3 \\
        --per_device_batch_size 4

高级选项：
    python finetune_lora.py \\
        --data_dir ../data \\
        --output_dir ../checkpoints/qwen3vl-lora \\
        --num_train_epochs 5 \\
        --per_device_batch_size 2 \\
        --gradient_accumulation_steps 8 \\
        --learning_rate 2e-4 \\
        --lora_r 16 \\
        --save_steps 50

参数说明：
    - --data_dir: 训练数据目录 ⚠️ 必需
    - --output_dir: 模型输出目录 ⚠️ 必需
    - --num_train_epochs: 训练轮数（默认 3）
    - --per_device_batch_size: 批大小（显存不足时调小）
    - --learning_rate: 学习率（推荐 1e-4 到 5e-4）
    - --lora_r: LoRA 秩（大则强，小则省显存）
    - --gradient_accumulation_steps: 梯度累积步数（模拟更大批大小）

显存建议：
    - 显存 >= 40GB: --lora_r 32 --per_device_batch_size 8
    - 显存 16-24GB: --lora_r 8 --per_device_batch_size 2 --gradient_accumulation_steps 8
    - 显存 < 16GB: --lora_r 4 --per_device_batch_size 1 --gradient_accumulation_steps 16
    """)
    
    # 步骤 4: 推理
    print("\n\n[步骤 4️⃣] 使用微调模型进行推理")
    print("-" * 60)
    print("""
A. 交互模式（实时输入和推理）
    python inference_lora.py \\
        --lora-model-path ../checkpoints/qwen3vl-lora \\
        --mode interactive

B. 批量推理（处理数据集）
    python inference_lora.py \\
        --lora-model-path ../checkpoints/qwen3vl-lora \\
        --mode batch \\
        --data-file ../data/data.json \\
        --image-base-dir ../data \\
        --output-file ../results/predictions.json

推理参数：
    - --lora-model-path: LoRA 微调模型路径 ⚠️ 必需
    - --mode: 推理模式 (interactive/batch)
    - --max-new-tokens: 最大生成长度（默认 512）
    - --temperature: 生成多样性（0.7-1.0，低则确定性强）
    - --top-p: 核采样参数（默认 0.9）
    """)
    
    # 步骤 5: 结果评估
    print("\n\n[步骤 5️⃣] 结果评估与优化")
    print("-" * 60)
    print("""
查看推理结果：
    - 打开 ../results/predictions.json
    - 对比 "response" 和 "ground_truth" 字段
    
优化建议：
    1. 如果效果不理想：
       - 增加训练轮数 (--num_train_epochs)
       - 调整学习率 (--learning_rate)
       - 增加 LoRA 秩 (--lora_r)
    
    2. 如果显存溢出 (OOM)：
       - 减小批大小 (--per_device_batch_size)
       - 增大梯度累积步数 (--gradient_accumulation_steps)
       - 减小 LoRA 秩 (--lora_r)
    
    3. 查看训练日志：
       tensorboard --logdir=../checkpoints/qwen3vl-lora/runs
    """)
    
    # 步骤 6: 高级操作
    print("\n\n[步骤 6️⃣] 高级操作")
    print("-" * 60)
    print("""
合并 LoRA 权重到基础模型（可选）：
    
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2-VL-7B-Instruct"
    )
    model = PeftModel.from_pretrained(
        base_model,
        "../checkpoints/qwen3vl-lora"
    )
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained("./merged_model")

恢复训练（从检查点继续）：
    python finetune_lora.py \\
        --data_dir ../data \\
        --output_dir ../checkpoints/qwen3vl-lora \\
        --num_train_epochs 10  # 增加总轮数即可

多卡训练（分布式）：
    torchrun --nproc_per_node 4 finetune_lora.py \\
        --data_dir ../data \\
        --output_dir ../checkpoints/qwen3vl-lora
    """)
    
    # 常见问题
    print("\n\n[❓] 常见问题")
    print("-" * 60)
    print("""
Q1: RuntimeError: CUDA out of memory
A:  降低批大小，增加梯度累积步数，或减小 LoRA 秩

Q2: 推理时模型回应很长或重复
A:  在推理时设置 --temperature 0.5，或减小 --max-new-tokens

Q3: 如何评估微调效果
A:  对比微调前后的推理结果，或者在验证集上计算相似度

Q4: 训练速度很慢
A:  确保使用 GPU，安装 Flash Attention 2，或增加批大小

Q5: 如何保存最优模型
A:  脚本会自动保存 best 模型，输出目录中已有最优权重

更多问题详见 FINETUNE_README.md
    """)
    
    # 总结
    print("\n\n" + "=" * 60)
    print("  快速开始步骤总结")
    print("=" * 60)
    print("""
1. 📦 安装依赖 (pip install ...)
2. 📊 准备数据 (prepare_data.py + data.json)
3. 🎓 开始微调 (finetune_lora.py)
4. 🔮 推理测试 (inference_lora.py)
5. 📈 优化调整 (根据结果调整参数)

详细文档：
    - FINETUNE_README.md: 完整使用指南
    - finetune_lora.py: 微调脚本
    - prepare_data.py: 数据准备工具
    - inference_lora.py: 推理脚本

需要帮助？检查以上文件中的详细说明 ✨
    """)
    print("=" * 60)


if __name__ == "__main__":
    main()
