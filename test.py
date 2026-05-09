# script/test_simple_preprocess.py
"""
简单测试脚本，确保能正确加载数据
"""
import os
import mne
import numpy as np

def test_single_file():
    """测试单个文件加载"""
    test_file = "../Dataset/SleepEDF/sleep-edf-database-expanded-1.0.0/sleep-cassette/SC4001E0-PSG.edf"
    
    if not os.path.exists(test_file):
        print(f"测试文件不存在: {test_file}")
        # 查找其他文件
        data_dir = "../Dataset/SleepEDF/sleep-edf-database-expanded-1.0.0/sleep-cassette"
        files = os.listdir(data_dir)
        print(f"目录中的文件: {files[:10]}")  # 显示前10个文件
        return
    
    print(f"测试文件: {test_file}")
    
    try:
        # 尝试加载
        raw = mne.io.read_raw_edf(test_file, preload=True, verbose=False)
        print(f"成功加载!")
        print(f"通道: {raw.ch_names}")
        print(f"采样率: {raw.info['sfreq']} Hz")
        print(f"数据形状: {raw.get_data().shape}")
        
        # 尝试选择通道
        eeg_channels = [ch for ch in raw.ch_names if 'EEG' in ch]
        print(f"EEG通道: {eeg_channels}")
        
        if len(eeg_channels) > 0:
            raw.pick_channels(eeg_channels[:2])
            print(f"选择后通道: {raw.ch_names}")
            
            # 尝试滤波
            raw.filter(0.3, 35.0, verbose=False)
            print(f"滤波成功!")
            
            data = raw.get_data()
            print(f"最终数据形状: {data.shape}")
            
            # 分割测试
            segment_length = 3000  # 30秒 @ 100Hz
            num_segments = data.shape[1] // segment_length
            print(f"可分割为 {num_segments} 个片段")
            
        else:
            print("没有找到EEG通道，尝试其他通道...")
            # 使用前2个通道
            if len(raw.ch_names) >= 2:
                raw.pick_channels(raw.ch_names[:2])
                print(f"使用通道: {raw.ch_names}")
                
    except Exception as e:
        print(f"加载失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("测试Sleep-EDF文件加载...")
    test_single_file()