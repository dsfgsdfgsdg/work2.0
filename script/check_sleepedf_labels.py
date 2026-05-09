# script/check_sleepedf_labels.py
import numpy as np
import os

def check_and_fix_labels():
    """检查并修复SleepEDF标签"""
    data_path = "Dataset/SleepEDF/SleepEDF.npy"
    
    if not os.path.exists(data_path):
        print(f"文件不存在: {data_path}")
        return
    
    data = np.load(data_path, allow_pickle=True).item()
    
    print("当前标签分布:")
    
    # 检查格式A
    if 'samples' in data and 'labels' in data:
        labels = data['labels']
        print(f"总标签分布: {np.bincount(labels)}")
        print(f"总样本数: {len(labels)}")
        print(f"类别0比例: {np.sum(labels==0)/len(labels):.3f}")
        print(f"类别1比例: {np.sum(labels==1)/len(labels):.3f}")
        
        # 如果有掩码，检查各分割
        if 'train_mask' in data:
            train_labels = labels[data['train_mask']]
            val_labels = labels[data['val_mask']]
            test_labels = labels[data['test_mask']]
            
            print(f"\n训练集分布: {np.bincount(train_labels)}")
            print(f"验证集分布: {np.bincount(val_labels)}")
            print(f"测试集分布: {np.bincount(test_labels)}")
    
    # 检查格式B
    elif 'train_label' in data:
        for split in ['train', 'val', 'test']:
            if f'{split}_label' in data:
                labels = data[f'{split}_label']
                print(f"{split}集分布: {np.bincount(labels)}")
    
    # 修复建议
    print("\n=== 问题分析 ===")
    print("1. 如果某个类别比例接近100%，说明标签生成有问题")
    print("2. 需要确保二分类标签是平衡的(≈50%:50%)")
    print("3. 伪标签生成可能基于错误的睡眠阶段映射")

if __name__ == "__main__":
    check_and_fix_labels()