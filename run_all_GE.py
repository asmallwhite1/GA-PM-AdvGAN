#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量运行所有基线模型训练的脚本
该脚本会依次训练所有目标模型(Inception-v3, Inception-v4, Inception-ResNet-v2, ResNet-152)
每个模型训练60轮，最终生成四个独立的训练模型
"""

import subprocess
import sys
import os
import argparse
from pathlib import Path


def run_single_training(model_name, save_path, rho, change_thres, d_ranges, g_ranges, d_lrs, g_lrs, log_file):
    """
    运行单个模型的训练

    Args:
        model_name: 目标模型名称
        save_path: 模型和结果保存路径
        rho: rho参数
        change_thres: 学习率变化阈值
        d_ranges: 判别器训练范围
        g_ranges: 生成器训练范围
        d_lrs: 判别器学习率
        g_lrs: 生成器学习率
        log_file: 日志文件路径
    """
    # 构建命令参数
    cmd = [
              "python", "main.py",
              "--exp_name", "GE",
              "--model", model_name,
              "--save_path", save_path,
              "--adv_lambda", "10",
              "--N", "10",
              "--rho", str(rho),
              "--sigma", "16",
              "--epochs", "60",
              "--change_thres"] + [str(t) for t in change_thres] + [
              "--d_ranges"] + [str(r) for r in d_ranges] + [
              "--g_ranges"] + [str(r) for r in g_ranges] + [
              "--d_lrs"] + [str(lr) for lr in d_lrs] + [
              "--g_lrs"] + [str(lr) for lr in g_lrs]

    print(f"开始训练 {model_name} 模型...")
    print(f"命令: {' '.join(cmd)}")
    print(f"日志将保存到: {log_file}")
    print("-" * 50)

    # 创建日志目录
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 重定向输出到日志文件
    with open(log_file, 'w') as f:
        # 运行训练过程
        process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        process.wait()

        if process.returncode == 0:
            print(f"✓ {model_name} 模型训练完成")
            return True
        else:
            print(f"✗ {model_name} 模型训练失败")
            return False
    # 直接运行训练过程，不重定向输出
    process = subprocess.Popen(cmd)
    # 等待训练完成
    process.wait()

    # 保存训练输出到日志文件
    if process.returncode == 0:
        print(f"✓ {model_name} 模型训练完成")
        # 将输出写入日志文件
        with open(log_file, 'w') as f:
            f.write(f"{model_name} 模型训练完成\n")
            f.write(f"退出码: {process.returncode}\n")
        return True
    else:
        print(f"✗ {model_name} 模型训练失败")
        # 将错误信息写入日志文件
        with open(log_file, 'w') as f:
            f.write(f"{model_name} 模型训练失败\n")
            f.write(f"退出码: {process.returncode}\n")
        return False


def main():
    """主函数"""
    print("开始批量训练所有基线模型...")
    print("=" * 60)

    # 定义所有模型的配置 (按照run_baseline.sh中的参数)
    models_config = [
        # {
        #     "name": "inceptionv3",
        #     "save_path": "output/baseline/inceptionv3/",
        #     "rho": 0.7,
        #     "change_thres": [0,40,50],
        #     "d_ranges": [3,3,3],
        #     "g_ranges": [1,1,1],
        #     "d_lrs": [0.001,0.0001,0.00001],
        #     "g_lrs": [0.001,0.0001,0.00001],
        #     "log_file": "log_baseline/baseline_inceptionv3.log"
        # },
        # {
        #     "name": "inceptionv4",
        #     "save_path": "output/baseline/inceptionv4/",
        #     "rho": 0.5,
        #     "change_thres": [0,40,50],
        #     "d_ranges": [3,3,3],
        #     "g_ranges": [1,1,1],
        #     "d_lrs": [0.001,0.0001,0.00001],
        #     "g_lrs": [0.001,0.0001,0.00001],
        #     "log_file": "log_baseline/baseline_inceptionv4.log"
        # },
        # {
        #     "name": "inceptionresnetv2",
        #     "save_path": "output/baseline/inceptionresnetv2/",
        #     "rho": 0.5,
        #     "change_thres": [0,40,50],
        #     "d_ranges": [3,3,3],
        #     "g_ranges": [1,1,1],
        #     "d_lrs": [0.001,0.0001,0.00001],
        #     "g_lrs": [0.001,0.0001,0.00001],
        #     "log_file": "log_baseline/baseline_inceptionresnetv2.log"
        # },
        # {
        #     "name": "resnet152",
        #     "save_path": "output/baseline/resnet152/",
        #     "rho": 0.5,
        #     "change_thres": [0,40,50],
        #     "d_ranges": [3,3,3],
        #     "g_ranges": [1,1,1],
        #     "d_lrs": [0.001,0.0001,0.00001],
        #     "g_lrs": [0.001,0.0001,0.00001],
        #     "log_file": "log_baseline/baseline_resnet152.log"
        # }
        # {
        #     "name": "resnet50",
        #     "save_path": "output/GE+PM/resnet50/",
        #     "rho": 0.5,
        #     "change_thres": [20, 40],
        #     "d_ranges": [1, 1],
        #     "g_ranges": [2, 1],
        #     "d_lrs": [0.0001, 0.0001],
        #     "g_lrs": [0.0001, 0.0001],
        #     "log_file": "log_GE+PM/GE_resnet50.log"
        # },
        # {
        #     "name": "inceptionv3",
        #     "save_path": "output/GE+PM/inceptionv3/",
        #     "rho": 0.7,
        #     "change_thres": [20, 40],
        #     "d_ranges": [1, 1],
        #     "g_ranges": [2, 1],
        #     "d_lrs": [0.0001, 0.0001],
        #     "g_lrs": [0.0001, 0.0001],
        #     "log_file": "log_GE+PM/GE_inceptionv3.log"
        # },
        # {
        #     "name": "inceptionv4",
        #     "save_path": "output/GE+PM/inceptionv4/",
        #     "rho": 0.5,
        #     "change_thres": [20, 40],
        #     "d_ranges": [1, 1],
        #     "g_ranges": [2, 1],
        #     "d_lrs": [0.0001, 0.0001],
        #     "g_lrs": [0.0001, 0.0001],
        #     "log_file": "log_GE+PM/GE_inceptionv4.log"
        # },
        # {
        #     "name": "inceptionresnetv2",
        #     "save_path": "output/GE+PM/inceptionresnetv2/",
        #     "rho": 0.5,
        #     "change_thres": [20, 40],
        #     "d_ranges": [1, 1],
        #     "g_ranges": [2, 1],
        #     "d_lrs": [0.0001, 0.0001],
        #     "g_lrs": [0.0001, 0.000001],
        #     "log_file": "log_GE+PM/GE_inceptionresnetv2.log"
        # },
        # {
        #     "name": "resnet152",
        #     "save_path": "output/GE+PM/resnet152/",
        #     "rho": 0.5,
        #     "change_thres": [20, 40],
        #     "d_ranges": [1, 1],
        #     "g_ranges": [2, 1],
        #     "d_lrs": [0.0001, 0.0001],
        #     "g_lrs": [0.0001, 0.0001],
        #     "log_file": "log_GE+PM/GE_resnet152.log"
        # }
#adv+GE，不加PM
        {
            "name": "inceptionv3",
            "save_path": "output/GE/inceptionv3/",
            "rho": 0.7,
            "change_thres": [20, 40],
            "d_ranges": [1, 1],
            "g_ranges": [2, 1],
            "d_lrs": [0.0001, 0.0001],
            "g_lrs": [0.0001, 0.0001],
            "log_file": "log_GE/GE_inceptionv3.log"
        },
        {
            "name": "inceptionv4",
            "save_path": "output/GE/inceptionv4/",
            "rho": 0.5,
            "change_thres": [20, 40],
            "d_ranges": [1, 1],
            "g_ranges": [2, 1],
            "d_lrs": [0.0001, 0.0001],
            "g_lrs": [0.0001, 0.0001],
            "log_file": "log_GE/GE_inceptionv4.log"
        },
        {
            "name": "inceptionresnetv2",
            "save_path": "output/GE/inceptionresnetv2/",
            "rho": 0.5,
            "change_thres": [20, 40],
            "d_ranges": [1, 1],
            "g_ranges": [2, 1],
            "d_lrs": [0.0001, 0.0001],
            "g_lrs": [0.0001, 0.000001],
            "log_file": "log_GE/GE_inceptionresnetv2.log"
        },
        {
            "name": "resnet152",
            "save_path": "output/GE/resnet152/",
            "rho": 0.5,
            "change_thres": [20, 40],
            "d_ranges": [1, 1],
            "g_ranges": [2, 1],
            "d_lrs": [0.0001, 0.0001],
            "g_lrs": [0.0001, 0.0001],
            "log_file": "log_GE/GE_resnet152.log"
        }

    ]

    # 依次训练所有模型
    success_count = 0
    for i, config in enumerate(models_config, 1):
        total = len(models_config)
        print(f"[{i}/{total}] 配置 {config['name']} 模型训练参数")

        success = run_single_training(
            model_name=config["name"],
            save_path=config["save_path"],
            rho=config["rho"],
            change_thres=config["change_thres"],
            d_ranges=config["d_ranges"],
            g_ranges=config["g_ranges"],
            d_lrs=config["d_lrs"],
            g_lrs=config["g_lrs"],
            log_file=config["log_file"]
        )

        if success:
            success_count += 1
        print()

    # 输出总结
    print("=" * 60)
    print("批量训练完成!")
    print(f"成功: {success_count}/{total}")
    print(f"失败: {total - success_count}/{total}")

    if success_count == total:
        print("✓ 所有模型训练成功完成")
        print("生成的模型文件位置:")
        for config in models_config:
            print(f"  - {config['save_path']}saved_model/netG_epoch_60.pth")
    else:
        print("⚠ 部分模型训练失败，请检查日志文件")


if __name__ == "__main__":
    main()