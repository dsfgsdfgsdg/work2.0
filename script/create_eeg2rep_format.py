# script/create_eeg2rep_format.py
"""
将Sleep-EDF数据转换为EEG2Rep兼容格式
"""
import numpy as np
import os
import pickle
import argparse

def convert_to_eeg2rep_format(input_dir, output_dir):
    """转换为EEG2Rep标准格式"""
    print(f"转换Sleep-EDF数据为EEG2Rep格式...")
    
    # 加载现有数据
    train_segments = np.load(os.path.join(input_dir, 'train_segments.npy'))
    train_labels = np.load(os.path.join(input_dir, 'train_labels.npy'))
    val_segments = np.load(os.path.join(input_dir, 'val_segments.npy'))
    val_labels = np.load(os.path.join(input_dir, 'val_labels.npy'))
    test_segments = np.load(os.path.join(input_dir, 'test_segments.npy'))
    test_labels = np.load(os.path.join(input_dir, 'test_labels.npy'))
    
    # 检查数据形状
    print(f"训练集形状: {train_segments.shape}")
    print(f"验证集形状: {val_segments.shape}")
    print(f"测试集形状: {test_segments.shape}")
    
    # EEG2Rep通常使用 [samples, channels, timepoints] 格式
    # 确保形状正确
    if len(train_segments.shape) == 3:
        # 已经是正确的形状
        pass
    elif len(train_segments.shape) == 4:
        # 如果是 [samples, 1, channels, timepoints]，需要调整
        train_segments = train_segments.squeeze(1)
        val_segments = val_segments.squeeze(1)
        test_segments = test_segments.squeeze(1)
    
    # 创建EEG2Rep标准格式
    eeg2rep_data = {
        'train': {
            'eeg': train_segments.astype(np.float32),
            'labels': train_labels.astype(np.int64)
        },
        'val': {
            'eeg': val_segments.astype(np.float32),
            'labels': val_labels.astype(np.int64)
        },
        'test': {
            'eeg': test_segments.astype(np.float32),
            'labels': test_labels.astype(np.int64)
        },
        'metadata': {
            'num_classes': 2,
            'channels': train_segments.shape[1],
            'timepoints': train_segments.shape[2],
            'sampling_rate': 100,
            'dataset': 'Sleep-EDF',
            'task': 'deep_vs_light_sleep'
        }
    }
    
    # 保存为单个文件（原论文常用格式）
    output_path = os.path.join(output_dir, 'sleepedf_eeg2rep.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(eeg2rep_data, f)
    
    # 也保存为npz格式
    npz_path = os.path.join(output_dir, 'sleepedf_eeg2rep.npz')
    np.savez_compressed(
        npz_path,
        train_eeg=train_segments,
        train_labels=train_labels,
        val_eeg=val_segments,
        val_labels=val_labels,
        test_eeg=test_segments,
        test_labels=test_labels
    )
    
    # 创建info文件
    info_path = os.path.join(output_dir, 'sleepedf_eeg2rep_info.txt')
    with open(info_path, 'w') as f:
        f.write("EEG2Rep格式 - Sleep-EDF数据集\n")
        f.write("=" * 50 + "\n")
        f.write(f"训练集: {len(train_segments)} 样本\n")
        f.write(f"验证集: {len(val_segments)} 样本\n")
        f.write(f"测试集: {len(test_segments)} 样本\n")
        f.write(f"数据形状: {train_segments.shape}\n")
        f.write(f"类别分布: 0={np.sum(train_labels==0)}, 1={np.sum(train_labels==1)}\n")
        f.write(f"采样率: 100 Hz\n")
        f.write(f"片段长度: 30 秒\n")
        f.write(f"通道数: {train_segments.shape[1]}\n")
        f.write(f"时间点数: {train_segments.shape[2]}\n")
    
    print(f"\n转换完成!")
    print(f"保存文件:")
    print(f"  - {output_path}")
    print(f"  - {npz_path}")
    print(f"  - {info_path}")
    
    return eeg2rep_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='../Dataset/SLEEPEDF_BALANCED')
    parser.add_argument('--output_dir', type=str, default='../Dataset/SLEEPEDF_EEG2REP')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    convert_to_eeg2rep_format(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main()