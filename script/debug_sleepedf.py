# script/quick_debug_sleepedf.py
"""
快速诊断SleepEDF数据问题
"""
import numpy as np
import time
from scipy import signal
import sys
sys.path.append('.')

def quick_analysis():
    """快速分析"""
    print("快速SleepEDF诊断")
    print("=" * 50)
    
    # 1. 加载数据
    data_path = "Dataset/SleepEDF/SleepEDF.npy"
    data = np.load(data_path, allow_pickle=True).item()
    
    samples = data['samples']
    labels = data['labels']
    
    print(f"数据形状: {samples.shape}")
    print(f"标签分布: {np.bincount(labels)}")
    print(f"数据类型: {samples.dtype}")
    
    # 2. 检查基本统计（只取少量样本）
    print("\n[1] 基本统计（前10个样本）:")
    for i in range(min(10, len(samples))):
        sample = samples[i]
        label = labels[i]
        print(f"  样本{i} (类别{label}):")
        for ch in range(sample.shape[0]):
            ch_data = sample[ch]
            print(f"    通道{ch}: 均值={np.mean(ch_data):.4f}, 标准差={np.std(ch_data):.4f}, "
                  f"范围=[{np.min(ch_data):.4f}, {np.max(ch_data):.4f}]")
    
    # 3. 快速特征比较
    print("\n[2] 两类特征快速比较:")
    
    # 取各类别前50个样本
    class0_idx = np.where(labels == 0)[0][:50]
    class1_idx = np.where(labels == 1)[0][:50]
    
    class0_samples = samples[class0_idx]
    class1_samples = samples[class1_idx]
    
    # 简单特征
    features = []
    feature_names = ['能量', '过零率', '幅度']
    
    for class_samples, class_name in [(class0_samples, '深度睡眠'), (class1_samples, '浅睡眠')]:
        print(f"\n  {class_name}:")
        
        # 能量
        energy = np.mean(class_samples ** 2)
        print(f"    平均能量: {energy:.6f}")
        
        # 过零率（简化版）
        zcr = np.mean(np.abs(np.diff(class_samples[:, 0, :] > 0, axis=1)))
        print(f"    过零率: {zcr:.4f}")
        
        # 幅度范围
        amplitude_range = np.max(class_samples) - np.min(class_samples)
        print(f"    幅度范围: {amplitude_range:.4f}")
        
        features.append([energy, zcr, amplitude_range])
    
    # 4. 检查数据是否有问题
    print("\n[3] 数据问题检查:")
    
    # 检查NaN/Inf
    if np.isnan(samples).any():
        print("  ⚠ 包含NaN值!")
    if np.isinf(samples).any():
        print("  ⚠ 包含Inf值!")
    
    # 检查数据范围
    data_min, data_max = samples.min(), samples.max()
    print(f"  数据范围: [{data_min:.4f}, {data_max:.4f}]")
    
    if abs(data_max) > 10 or abs(data_min) > 10:
        print("  ⚠ 数据范围过大，可能需要重新标准化")
    
    # 检查方差
    variances = np.var(samples, axis=(1, 2))
    zero_var_count = np.sum(variances < 1e-6)
    if zero_var_count > 0:
        print(f"  ⚠ 有 {zero_var_count} 个样本方差接近0")
    
    # 5. 建议
    print("\n[4] 建议:")
    
    # 计算两类中心点的距离
    class0_mean = np.mean(class0_samples, axis=(0, 1, 2))
    class1_mean = np.mean(class1_samples, axis=(0, 1, 2))
    mean_diff = abs(class0_mean - class1_mean)
    
    if mean_diff < 0.01:
        print("  ❌ 两类样本均值差异太小，模型难以学习")
        print("     建议：重新检查标签或更换任务定义")
    else:
        print(f"  ✓ 两类样本有差异: {mean_diff:.6f}")
    
    # 检查是否需要数据增强
    if np.std(samples) < 0.5:
        print("  ⚠ 数据标准差较小，考虑数据增强")
    
    return samples, labels

def create_test_signals():
    """创建有明显差异的测试信号"""
    print("\n[5] 创建测试信号验证模型...")
    
    n_samples = 200
    n_channels = 2
    seq_len = 1000  # 短序列
    
    # 类别0: 低频信号
    class0_samples = []
    for i in range(n_samples//2):
        t = np.linspace(0, 10, seq_len)
        ch1 = np.sin(2 * np.pi * 0.5 * t) + 0.1 * np.random.randn(seq_len)  # 0.5Hz
        ch2 = np.cos(2 * np.pi * 0.5 * t) + 0.1 * np.random.randn(seq_len)
        class0_samples.append(np.stack([ch1, ch2]))
    
    # 类别1: 高频信号
    class1_samples = []
    for i in range(n_samples//2):
        t = np.linspace(0, 10, seq_len)
        ch1 = np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.randn(seq_len)  # 10Hz
        ch2 = np.cos(2 * np.pi * 10 * t) + 0.1 * np.random.randn(seq_len)
        class1_samples.append(np.stack([ch1, ch2]))
    
    # 合并
    X = np.array(class0_samples + class1_samples, dtype=np.float32)
    y = np.array([0]*(n_samples//2) + [1]*(n_samples//2), dtype=np.int64)
    
    # 标准化
    for i in range(len(X)):
        for ch in range(n_channels):
            X[i, ch] = (X[i, ch] - np.mean(X[i, ch])) / (np.std(X[i, ch]) + 1e-8)
    
    print(f"  测试信号形状: {X.shape}")
    print(f"  标签分布: {np.bincount(y)}")
    
    # 保存
    test_data = {
        'samples': X,
        'labels': y,
        'train_mask': np.ones(len(X), dtype=bool)
    }
    
    np.save("Dataset/SleepEDF/test_signals.npy", test_data)
    print("  ✓ 已保存测试信号")
    
    return X, y

if __name__ == "__main__":
    samples, labels = quick_analysis()
    
    # 如果怀疑数据有问题，创建测试信号
    print("\n" + "="*50)
    print("运行测试:")
    print("="*50)
    
    create_test_signals()
    
    print("\n测试命令:")
    print("1. 用测试信号验证模型:")
    print("   python main.py --data_dir Dataset/SleepEDF/test_signals.npy --problem SleepEDF")
    print("   --Training_mode Supervised --batch_size 8 --epochs 10")
    
    print("\n2. 如果测试信号能学习，说明原数据有问题")
    print("3. 如果测试信号也不能学习，说明模型配置有问题")