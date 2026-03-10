"""
数据准备脚本 - 将灾难数据集转换为微调所需的格式
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict


def create_sample_data(output_dir: str) -> None:
    """创建示例数据结构"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建图像目录
    images_dir = output_path / "images"
    images_dir.mkdir(exist_ok=True)
    
    # 创建示例数据
    sample_data = [
        {
            "pre_image_path": "images/pre_disaster_earthquake_01.jpg",
            "post_image_path": "images/post_disaster_earthquake_01.jpg",
            "prompt": "灾害类型是什么？请简要说明该地区关键设施的受损情况。",
            "response": "这场灾害是地震灾害。关键设施包括建筑物、道路和桥梁等基础设施严重受损，多处地地面出现裂缝和沉陷。"
        },
        {
            "pre_image_path": "images/pre_disaster_flood_01.jpg",
            "post_image_path": "images/post_disaster_flood_01.jpg",
            "prompt": "描述灾前和灾后农业用地的变化情况。",
            "response": "灾前农业用地为绿色农田，灾后被洪水淹没，形成了大片水域。农作物完全被摧毁，耕地被冲蚀。"
        },
        {
            "image_path": "images/building_damage_01.jpg",
            "prompt": "评估建筑物的损害程度：无损、轻微损害、中等损害还是严重损害？",
            "response": "建筑物遭受严重损害。屋顶部分倒塌，墙壁出现多处裂缝，一层楼已经坍塌。"
        },
        {
            "pre_image_path": "images/pre_disaster_landslide_01.jpg",
            "post_image_path": "images/post_disaster_landslide_01.jpg",
            "prompt": "灾害发生后，道路网络受到了什么影响？",
            "response": "灾害发生后，主干道完全被滑坡物质覆盖，无法通行。多条支路也受到损害，交通完全中断。需要立即清理和修复道路。"
        }
    ]
    
    # 保存数据文件
    data_file = output_path / "data.json"
    with open(data_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 已创建示例数据: {data_file}")
    print(f"✓ 图像目录: {images_dir}")
    print(f"\n接下来请 copy 实际的灾难图像到 {images_dir}")


def convert_custom_dataset(
    input_json: str,
    output_dir: str,
    image_base_dir: str = None
) -> None:
    """
    将自定义格式的数据集转换为微调格式
    
    支持 run_vllm.py 使用的数据格式：
    - 字段: prompts (复数), training_answer, options_str, pre_image_path, post_image_path
    - 自动转换为微调格式: prompt, response, options_str, image paths
    """
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 加载输入数据
    if input_json.endswith('.json'):
        with open(input_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        raise ValueError("仅支持 JSON 格式的输入")
    
    # 确保数据是列表格式
    if isinstance(data, dict):
        data = [data]
    
    print(f"📊 开始转换数据集，共 {len(data)} 条记录")
    
    # 验证和转换数据
    converted_data = []
    skipped_count = 0
    
    for idx, item in enumerate(data):
        # 字段检查 - 支持多种字段名变体
        # 提示词：支持 prompts (复数) 和 prompt (单数)
        prompt = item.get("prompts") or item.get("prompt")
        
        # 回应：支持 training_answer 和 response
        response = item.get("training_answer") or item.get("response")
        
        if not prompt or not response:
            print(f"⚠️  第 {idx+1} 项：缺少 prompts/prompt 或 training_answer/response，已跳过")
            skipped_count += 1
            continue
        
        # 构建微调项
        converted_item = {
            "prompt": prompt,
            "response": response,
        }
        
        # 处理图像路径 - 规范化路径分隔符（\ → /）
        if "pre_image_path" in item and item["pre_image_path"]:
            converted_item["pre_image_path"] = str(item["pre_image_path"]).replace("\\", "/")
        
        if "post_image_path" in item and item["post_image_path"]:
            converted_item["post_image_path"] = str(item["post_image_path"]).replace("\\", "/")
        
        # 保留关键的元数据字段（对微调很有帮助）
        for key in ["options_str", "ground_truth", "task", "post_image_type", 
                    "options_list", "ground_truth_option"]:
            if key in item:
                converted_item[key] = item[key]
        
        converted_data.append(converted_item)
    
    # 保存转换后的数据
    output_file = output_path / "data.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 转换完成！")
    print(f"  ✓ 成功转换: {len(converted_data)} 条")
    print(f"  ✗ 跳过: {skipped_count} 条")
    print(f"  📁 输出文件: {output_file}")


def split_dataset(
    data_file: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> None:
    """将数据集分割为训练集和验证集"""
    
    import random
    random.seed(seed)
    
    # 加载数据
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 打乱数据
    random.shuffle(data)
    
    # 计算分割点
    total = len(data)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存分割后的数据
    with open(output_path / "train.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(output_path / "val.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    
    if test_data:
        with open(output_path / "test.json", 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 数据集分割完成:")
    print(f"  训练集: {len(train_data)} 条 ({train_ratio*100:.0f}%)")
    print(f"  验证集: {len(val_data)} 条 ({val_ratio*100:.0f}%)")
    if test_data:
        print(f"  测试集: {len(test_data)} 条 ({(1-train_ratio-val_ratio)*100:.0f}%)")


def validate_dataset(data_file: str, image_base_dir: str = None) -> bool:
    """验证数据集的完整性"""
    
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"验证数据集: {data_file}")
    print(f"数据样本数: {len(data)}\n")
    
    errors = []
    
    for idx, item in enumerate(data):
        # 检查必需字段
        if "prompt" not in item:
            errors.append(f"  第 {idx+1} 项: 缺少 'prompt' 字段")
        
        if "training_answer" not in item:
            errors.append(f"  第 {idx+1} 项: 缺少 'training_answer' 字段")
        
        # 检查至少有一个图像
        has_image = any(
            key in item for key in 
            [ "pre_image_path",  "post_image_path"]
        )
        
        if not has_image:
            errors.append(f"  第 {idx+1} 项: 缺少图像信息")
        
        # 如果提供了图像基础目录，检查文件是否存在
        if image_base_dir:
            base = Path(image_base_dir)
            for image_key in ["pre_image_path", "post_image_path"]:
                if image_key in item:
                    image_path = base / item[image_key]
                    if not image_path.exists():
                        errors.append(f"  第 {idx+1} 项: 图像文件不存在: {item[image_key]}")
    
    if errors:
        print("❌ 验证失败，发现以下错误:")
        for error in errors:
            print(error)
        return False
    else:
        print("✅ 数据集验证通过！")
        return True


def main():
    parser = argparse.ArgumentParser(description="flooding微调v1数据集数据准备工具")
    subparsers = parser.add_subparsers(dest="command", help="命令")
    
    # 创建示例数据命令
    create_parser = subparsers.add_parser("create-sample", help="创建示例数据结构")
    create_parser.add_argument("output_dir", help="输出目录")
    
    # 转换数据格式命令
    convert_parser = subparsers.add_parser("convert", help="转换自定义格式数据")
    convert_parser.add_argument("input_json", help="输入 JSON 文件")
    convert_parser.add_argument("output_dir", help="输出目录")
    convert_parser.add_argument("--image-base-dir", help="图像基础目录")
    
    # 分割数据集命令
    split_parser = subparsers.add_parser("split", help="分割训练/验证集")
    split_parser.add_argument("data_file", help="数据文件")
    split_parser.add_argument("output_dir", help="输出目录")
    split_parser.add_argument("--train-ratio", type=float, default=0.8, help="训练集比例")
    split_parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例")
    
    # 验证数据集命令
    validate_parser = subparsers.add_parser("validate", help="验证数据集")
    validate_parser.add_argument("data_file", help="数据文件")
    validate_parser.add_argument("--image-base-dir", help="图像基础目录")
    
    args = parser.parse_args()
    
    if args.command == "create-sample":
        create_sample_data(args.output_dir)
    
    elif args.command == "convert":
        convert_custom_dataset(args.input_json, args.output_dir)
    
    elif args.command == "split":
        split_dataset(args.data_file, args.output_dir, args.train_ratio, args.val_ratio)
    
    elif args.command == "validate":
        validate_dataset(args.data_file, args.image_base_dir)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
