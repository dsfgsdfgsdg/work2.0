# preprocess_chbmit_pro.py
import os
import numpy as np
import mne
import re
import gc
import random
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ========== 全局配置参数 ==========
BASE_DATA_ROOT = r'E:/python_test/EEG2Rep-main/Dataset/CHB-MIT/chb-mit-scalp-eeg-database-1.0.0'
OUTPUT_PATH = r'E:/python_test/EEG2Rep-main/Dataset/CHBMIT/CHBMIT.npy'

TARGET_FREQ = 200
SEGMENT_SEC = 10
# 采用 CHBMIT 最通用的 18 个双极导联通道，保证所有病人的空间特征对齐！
STANDARD_CHANNELS = [
    'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 
    'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 
    'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 
    'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2', 
    'FZ-CZ', 'CZ-PZ'
]
TARGET_CHANNELS = len(STANDARD_CHANNELS)

def parse_all_summaries():
    """扫描所有 chb* 文件夹，解析摘要文件获取发作时间"""
    seizure_files_dict = {}
    
    # 自动扫描所有 chb 开头的文件夹
    patient_dirs = [d for d in os.listdir(BASE_DATA_ROOT) if d.startswith('chb') and os.path.isdir(os.path.join(BASE_DATA_ROOT, d))]
    
    for patient in sorted(patient_dirs):
        summary_path = os.path.join(BASE_DATA_ROOT, patient, f'{patient}-summary.txt')
        if not os.path.exists(summary_path):
            continue
            
        try:
            with open(summary_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 匹配文件名块
            file_blocks = re.finditer(r'File Name:\s*(chb\d+_\d+[a-z]?\.edf).*?(?=File Name:|$)', content, re.DOTALL | re.IGNORECASE)
            
            for match in file_blocks:
                block = match.group(0)
                filename = re.search(r'chb\d+_\d+[a-z]?\.edf', block).group(0)
                
                # 提取发作时间
                start_times = re.findall(r'Seizure Start Time:\s*(\d+)', block)
                end_times = re.findall(r'Seizure End Time:\s*(\d+)', block)
                
                if start_times and end_times:
                    times = [(int(s), int(e)) for s, e in zip(start_times, end_times) if int(s) < int(e)]
                    if times:
                        if patient not in seizure_files_dict:
                            seizure_files_dict[patient] = {}
                        seizure_files_dict[patient][filename] = times
                        
        except Exception as e:
            logger.error(f"解析 {patient} 摘要失败: {e}")
            
    return seizure_files_dict

def normalize_eeg(data):
    """【关键修复】对脑电信号进行 Z-Score 标准化，防止 Loss 爆炸"""
    # 1. 极端值截断 (Clip outliers) 防止伪迹干扰
    clip_val = 500  # 微伏
    data = np.clip(data, -clip_val, clip_val)
    
    # 2. 按通道进行 Z-score 标准化
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    std[std == 0] = 1e-8 # 防止除以 0
    
    normalized_data = (data - mean) / std
    return normalized_data

def process_edf_file(edf_path, seizure_times):
    """处理单个 EDF 文件 (支持智能解决通道重复和重命名问题)"""
    try:
        # 使用 warnings 模块暂时屏蔽 MNE 的重复警告，保持控制台干净
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        
        # 1. 智能通道匹配逻辑
        actual_to_target = {}
        for target in STANDARD_CHANNELS:
            # 在实际通道中寻找匹配项
            for actual in raw.ch_names:
                clean_actual = actual.upper().replace(' ', '')
                # 如果完全匹配，或者匹配 MNE 自动加后缀的情况 (如 T8-P8-0)
                if clean_actual == target or clean_actual == f"{target}-0" or clean_actual == f"{target}-1":
                    actual_to_target[actual] = target
                    break # 找到了就跳出，忽略后续的重复通道
        
        # 2. 检查是否找齐了 18 个标准通道
        if len(actual_to_target) < len(STANDARD_CHANNELS):
            missing = [ch for ch in STANDARD_CHANNELS if ch not in actual_to_target.values()]
            logger.warning(f"跳过 {os.path.basename(edf_path)}: 缺少核心通道 {missing}")
            return [], []
            
        # 3. 提取目标通道并重命名为标准名称
        picks = list(actual_to_target.keys())
        raw.pick_channels(picks)
        raw.rename_channels(actual_to_target)
        
        # 4. 强制按照标准顺序排列 (对齐空间特征)
        raw.reorder_channels(STANDARD_CHANNELS)
        
        # 5. 重采样
        if raw.info['sfreq'] != TARGET_FREQ:
            raw.resample(TARGET_FREQ)
            
        # 6. 滤波
        raw.filter(l_freq=0.5, h_freq=50., method='fir', verbose=False)
        
        # 7. 提取数据并转为微伏
        data, times = raw[:, :]
        data = data * 1e6 
        
        # 8. 核心修复：归一化！
        data = normalize_eeg(data)
        
        # 9. 切片处理
        segment_samples = TARGET_FREQ * SEGMENT_SEC
        n_segments = data.shape[1] // segment_samples
        
        seizure_segs = []
        normal_segs = []
        
        for i in range(n_segments):
            start = i * segment_samples
            end = start + segment_samples
            start_sec = start / TARGET_FREQ
            end_sec = end / TARGET_FREQ
            
            segment = data[:, start:end]
            
            is_seizure = any(not (end_sec <= sz_start or start_sec >= sz_end) for sz_start, sz_end in seizure_times)
            
            if is_seizure:
                seizure_segs.append(segment)
            else:
                normal_segs.append(segment)
                
        del raw, data
        gc.collect()
        return seizure_segs, normal_segs
        
    except Exception as e:
        logger.error(f"处理 {os.path.basename(edf_path)} 时出错: {e}")
        return [], []
def main():
    logger.info("开始扫描 CHB-MIT 数据库...")
    seizure_files = parse_all_summaries()
    
    all_seizures = []
    all_normals = []
    
    # 提取所有发作文件中的数据
    for patient, files in seizure_files.items():
        logger.info(f"处理患者: {patient}")
        for filename, times in files.items():
            path = os.path.join(BASE_DATA_ROOT, patient, filename)
            if os.path.exists(path):
                sz, nm = process_edf_file(path, times)
                all_seizures.extend(sz)
                # 为了防止内存溢出，每个发作文件只随机取少量的正常片段作为背景
                if nm:
                    all_normals.extend(random.sample(nm, min(len(nm), len(sz) * 3))) 

    # 制作 1:1 平衡数据集
    target_count = len(all_seizures)
    logger.info(f"提取完毕！总发作片段: {target_count}")
    
    if target_count == 0:
        logger.error("没有提取到数据！")
        return
        
    random.shuffle(all_normals)
    balanced_normals = all_normals[:target_count]
    
    X = np.array(all_seizures + balanced_normals, dtype=np.float32)
    y = np.array([1]*target_count + [0]*target_count, dtype=np.int64)
    
    # 打乱与划分
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]
    
    n = len(X)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    
    train_mask[:int(n*0.7)] = True
    val_mask[int(n*0.7):int(n*0.85)] = True
    test_mask[int(n*0.85):] = True
    
    data_dict = {
        'samples': X,
        'labels': y,
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask
    }
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.save(OUTPUT_PATH, data_dict)
    logger.info(f"🎉 成功保存至: {OUTPUT_PATH}")
    logger.info(f"最终形状: {X.shape}, 类别分布: 发作 {target_count} | 正常 {target_count}")

if __name__ == "__main__":
    main()