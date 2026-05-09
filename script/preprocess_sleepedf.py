# preprocess_sleepedf_pro.py
import os
import numpy as np
import mne
import glob
import gc
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ========== 全局配置参数 ==========
# 请确保这个路径指向你之前截图里的 sleep-cassette 文件夹
BASE_DATA_ROOT = r'E:/python_test/EEG2Rep-main/Dataset/Sleep-EDF/sleep-edf-database-expanded-1.0.0/sleep-cassette'
OUTPUT_PATH = r'E:/python_test/EEG2Rep-main/Dataset/SleepEDF/SleepEDF.npy'

TARGET_FREQ = 100  # Sleep-EDF 原始采样率就是 100Hz
EPOCH_SEC = 30     # 睡眠分期标准：30秒一个 Epoch
TARGET_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']  # 睡眠分期最黄金的两个通道

# 标准 AASM 睡眠 5 分类映射
# 注意：N3 和 N4 在现代医学标准中合并为 Stage 3 (深度睡眠)
STAGE_DICT = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3, 
    "Sleep stage 4": 3, 
    "Sleep stage R": 4
}

# 为了测试或防 OOM，可以限制处理的受试者数量（比如只处理前 20 个病人的数据，0 表示全部处理）
MAX_SUBJECTS = 20  

def normalize_eeg(data):
    """沿用 CHBMIT 救命神药：Z-score 归一化 + 截断"""
    clip_val = 500  # 微伏
    data = np.clip(data, -clip_val, clip_val)
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    std[std == 0] = 1e-8
    return (data - mean) / std

def main():
    logger.info("开始扫描 Sleep-EDF 数据库...")
    
    # 获取所有 PSG 信号文件和对应的 Hypnogram 标签文件
    psg_files = sorted(glob.glob(os.path.join(BASE_DATA_ROOT, "*PSG.edf")))
    hyp_files = sorted(glob.glob(os.path.join(BASE_DATA_ROOT, "*Hypnogram.edf")))
    
    if not psg_files or not hyp_files:
        logger.error(f"在 {BASE_DATA_ROOT} 下未找到 EDF 文件，请检查路径！")
        return

    all_samples = []
    all_labels = []
    processed_count = 0

    for psg_f, hyp_f in zip(psg_files, hyp_files):
        if MAX_SUBJECTS > 0 and processed_count >= MAX_SUBJECTS:
            break
            
        subject_name = os.path.basename(psg_f)[:7] # 例如 SC4001E
        logger.info(f"正在处理受试者: {subject_name} ({processed_count+1}/{len(psg_files)})")
        
        try:
            # 1. 读取信号与标签
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = mne.io.read_raw_edf(psg_f, preload=True, verbose=False)
                annot = mne.read_annotations(hyp_f)
                raw.set_annotations(annot, emit_warning=False)
            
            # 2. 提取目标通道并滤波
            raw.pick_channels(TARGET_CHANNELS)
            raw.reorder_channels(TARGET_CHANNELS)
            raw.filter(l_freq=0.5, h_freq=30., method='fir', verbose=False) # 睡眠通常关注 0.5-30Hz
            
            # 3. 提取 Epochs (核心步骤：根据医生的标签切分 30 秒片段)
            events, _ = mne.events_from_annotations(raw, event_id=STAGE_DICT, chunk_duration=EPOCH_SEC, verbose=False)
            
            epochs = mne.Epochs(raw, events, event_id=STAGE_DICT, tmin=0, tmax=EPOCH_SEC - (1/TARGET_FREQ), 
                                baseline=None, on_missing='ignore', preload=True, verbose=False)
            
            if len(epochs) > 0:
                # 获取数据形状: (片段数, 通道数, 采样点数) -> (N, 2, 3000)
                data = epochs.get_data() * 1e6  # 转微伏
                labels = epochs.events[:, -1]
                
                # 4. 对每个片段进行归一化
                for i in range(len(data)):
                    data[i] = normalize_eeg(data[i])
                    
                all_samples.append(data)
                all_labels.append(labels)
                logger.info(f"  -> 提取了 {len(data)} 个 30秒有效片段")
                
            del raw, epochs, data
            gc.collect()
            processed_count += 1
            
        except Exception as e:
            logger.error(f"处理 {subject_name} 失败: {e}")

    # ========== 合并并保存数据集 ==========
    if not all_samples:
        logger.error("未能提取到任何有效数据！")
        return
        
    logger.info("正在合并全局数据...")
    X = np.concatenate(all_samples, axis=0).astype(np.float32)
    y = np.concatenate(all_labels, axis=0).astype(np.int64)
    
    logger.info(f"全局数据形状: {X.shape}")
    logger.info(f"类别分布: W:{np.sum(y==0)}, N1:{np.sum(y==1)}, N2:{np.sum(y==2)}, N3:{np.sum(y==3)}, REM:{np.sum(y==4)}")
    
    # 随机打乱与划分 (70% 训练, 15% 验证, 15% 测试)
    n_samples = len(X)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)
    
    train_mask = np.zeros(n_samples, dtype=bool)
    val_mask = np.zeros(n_samples, dtype=bool)
    test_mask = np.zeros(n_samples, dtype=bool)
    
    train_mask[indices[:train_end]] = True
    val_mask[indices[train_end:val_end]] = True
    test_mask[indices[val_end:]] = True
    
    data_dict = {
        'samples': X,
        'labels': y,
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask,
        'sampling_rate': TARGET_FREQ,
        'channels': len(TARGET_CHANNELS),
        'description': 'Sleep-EDF 5-class Standardized Dataset'
    }
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.save(OUTPUT_PATH, data_dict)
    logger.info(f"🎉 成功保存至: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()