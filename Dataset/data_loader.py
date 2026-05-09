import os
import numpy as np
import pandas as pd
import logging
import json
from sklearn import model_selection
from scipy import signal

logger = logging.getLogger(__name__)


def load(config):

    required_config = ['data_dir', 'problem', 'Pre_Training']
    for key in required_config:
        if key not in config:
            raise KeyError(f"配置缺少必要参数: {key}")

    # Build data
    Data = {}
    
    # ========== 新增：优先识别CHBMIT数据集 ==========
    # 检查配置中是否指定CHBMIT，或数据目录包含CHBMIT
    if 'CHBMIT' in config['problem'] or 'CHBMIT' in config['data_dir']:
        logger.info("检测到CHBMIT数据集，调用专用加载函数...")
        Data = load_chbmit_data(config)
        # 补充自监督预训练需要的字段（如果是跨域模式）
        if config['Pre_Training'] == 'Cross-domain':
            # CHBMIT跨域预训练：可选加载其他数据集，或用自身数据
            logger.warning("CHBMIT跨域预训练：暂使用自身数据（无DREAMER/Crowdsource）")
            Data['pre_train_data'] = Data['All_train_data']
            Data['pre_train_label'] = Data['All_train_label']
        return Data
    # ========== CHBMIT识别结束 ==========
     # ========== 新增：识别SleepEDF数据集 ==========
    if (
        'ISRUC' not in config['problem']
        and 'isruc' not in config['data_dir'].lower()
        and (
            'SleepEDF' in config['problem']
            or 'SleepEDF' in config['data_dir']
            or 'sleep' in config['problem'].lower()
            or 'sleep' in config['data_dir'].lower()
        )
    ):
        logger.info("检测到SleepEDF数据集，调用专用加载函数...")
        Data = load_sleepedf_data(config)
        # 补充自监督预训练需要的字段
        if config['Pre_Training'] == 'Cross-domain':
            Data['pre_train_data'] = Data['All_train_data']
            Data['pre_train_label'] = Data['All_train_label']
        return Data
    # ========== SleepEDF识别结束 ==========
    
    npy_path = config['data_dir'] + '/' + config['problem'] + '.npy'
    npz_path = config['data_dir'] + '/' + config['problem'] + '.npz'

    if os.path.exists(npy_path) or os.path.exists(npz_path):
        logger.info("Loading preprocessed data ...")
        data_path = npy_path if os.path.exists(npy_path) else npz_path
        Data_npy = np.load(data_path, allow_pickle=True)

        # === 修复开始：安全地获取字典 ===
        if isinstance(Data_npy, np.lib.npyio.NpzFile):
            data_dict = {k: Data_npy[k] for k in Data_npy.files}
            if 'metadata' in data_dict and data_dict['metadata'].ndim == 0:
                try:
                    data_dict['metadata'] = json.loads(str(data_dict['metadata'].item()))
                except Exception:
                    pass
        elif isinstance(Data_npy, np.ndarray) and Data_npy.ndim == 0:
            data_dict = Data_npy.item()  # 处理 np.load 返回的0维数组情况
        else:
            data_dict = Data_npy  # 如果直接是字典，则直接使用

        # === 原有CHBMIT格式兼容（保留，防止旧数据格式）===
        if 'samples' in data_dict and 'labels' in data_dict and 'train_mask' in data_dict:
            logger.info("检测到CHBMIT格式（含掩码），正在处理...")
            
            samples = data_dict['samples']  # 形状: (1449, 14, 2000)
            labels = data_dict['labels']    # 形状: (1449,)
            
            train_mask = data_dict['train_mask']
            val_mask = data_dict['val_mask']
            test_mask = data_dict['test_mask']
            
            assert len(samples) == len(labels) == len(train_mask) == len(val_mask) == len(test_mask), \
                "数据、标签和掩码长度不一致"
            
            Data['train_data'] = samples[train_mask]
            Data['train_label'] = labels[train_mask]
            Data['val_data'] = samples[val_mask]
            Data['val_label'] = labels[val_mask]
            Data['test_data'] = samples[test_mask]
            Data['test_label'] = labels[test_mask]
            
            Data['All_train_data'] = np.concatenate([Data['train_data'], Data['val_data']], axis=0)
            Data['All_train_label'] = np.concatenate([Data['train_label'], Data['val_label']], axis=0)
            
            Data['max_len'] = samples.shape[2]  # 2000
            
            logger.info(f"CHBMIT数据提取完成:")
            logger.info(f"  训练集: {Data['train_data'].shape[0]} 样本")
            logger.info(f"  验证集: {Data['val_data'].shape[0]} 样本")
            logger.info(f"  测试集: {Data['test_data'].shape[0]} 样本")
            logger.info(f"  总训练数据: {Data['All_train_data'].shape[0]} 样本")
            
        # === 原有的判断逻辑 ===
        elif isinstance(data_dict, dict) and 'val_data' in data_dict and data_dict['val_data'].size > 0:
            Data['train_data'] = data_dict['train_data']
            Data['train_label'] = data_dict['train_label']
            Data['val_data'] = data_dict['val_data']
            Data['val_label'] = data_dict['val_label']
            Data['test_data'] = data_dict['test_data']
            Data['test_label'] = data_dict['test_label']
            Data['max_len'] = Data['train_data'].shape[2]
            Data['All_train_data'] = data_dict['All_train_data']
            Data['All_train_label'] = data_dict['All_train_label']
            if config['Pre_Training'] == 'Cross-domain':
                Data['pre_train_data'], Data['pre_train_label'] = Cross_Domain_loader(Data_npy)
                logger.info(
                    "{} samples will be used for self-supervised Pre_training".format(len(Data['pre_train_label'])))
        else:
            source_dict = data_dict if isinstance(data_dict, dict) else Data_npy.item()
            Data['train_data'], Data['train_label'], Data['val_data'], Data['val_label'] = \
                split_dataset(source_dict.get('train_data'), source_dict.get('train_label'), 0.1)
            Data['All_train_data'] = source_dict.get('train_data')
            Data['All_train_label'] = source_dict.get('train_label')
            Data['test_data'] = source_dict.get('test_data')
            Data['test_label'] = source_dict.get('test_label')
            Data['max_len'] = Data['train_data'].shape[2]
        # === 修复结束 ===

    logger.info("{} samples will be used for self-supervised training".format(len(Data['All_train_label'])))
    logger.info("{} samples will be used for fine tuning ".format(len(Data['train_label'])))
    samples, channels, time_steps = Data['train_data'].shape
    logger.info(
        "Train Data Shape is #{} samples, {} channels, {} time steps ".format(samples, channels, time_steps))
    logger.info("{} samples will be used for validation".format(len(Data['val_label'])))
    logger.info("{} samples will be used for test".format(len(Data['test_label'])))

    return Data


def Cross_Domain_loader(domain_data):
    """跨域预训练加载器 - 兼容CHBMIT"""
    try:
        All_train_data = domain_data.item().get('All_train_data')
        All_train_label = domain_data.item().get('All_train_label')
    except:
        All_train_data = domain_data.get('All_train_data', np.array([]))
        All_train_label = domain_data.get('All_train_label', np.array([]))
    
    # 加载DREAMER（可选，不存在则跳过）
    dreamer_path = 'Dataset/DREAMER/DREAMER.npy'
    if os.path.exists(dreamer_path):
        try:
            DREAMER = np.load(dreamer_path, allow_pickle=True)
            dreamer_data = DREAMER.item().get('All_train_data', np.array([]))
            dreamer_label = DREAMER.item().get('All_train_label', np.array([]))
            if len(dreamer_data) > 0 and len(dreamer_label) > 0:
                All_train_data = np.concatenate((All_train_data, dreamer_data), axis=0)
                All_train_label = np.concatenate((All_train_label, dreamer_label), axis=0)
                logger.info(f"加载DREAMER跨域数据: {len(dreamer_label)} 样本")
        except Exception as e:
            logger.warning(f"加载DREAMER失败: {e}，跳过该数据集")
    else:
        logger.warning(f"DREAMER数据集不存在: {dreamer_path}，跳过")
    
    # 加载Crowdsource（可选，不存在则跳过）
    crowdsource_path = 'Dataset/Crowdsource/Crowdsource.npy'
    if os.path.exists(crowdsource_path):
        try:
            Crowdsource = np.load(crowdsource_path, allow_pickle=True)
            crowd_data = Crowdsource.item().get('All_train_data', np.array([]))
            crowd_label = Crowdsource.item().get('All_train_label', np.array([]))
            if len(crowd_data) > 0 and len(crowd_label) > 0:
                All_train_data = np.concatenate((All_train_data, crowd_data), axis=0)
                All_train_label = np.concatenate((All_train_label, crowd_label), axis=0)
                logger.info(f"加载Crowdsource跨域数据: {len(crowd_label)} 样本")
        except Exception as e:
            logger.warning(f"加载Crowdsource失败: {e}，跳过该数据集")
    else:
        logger.warning(f"Crowdsource数据集不存在: {crowdsource_path}，跳过")
    
    # 最终校验
    if len(All_train_data) == 0:
        raise ValueError("跨域预训练数据为空！请检查数据集路径")
    
    logger.info(f"跨域预训练总样本数: {len(All_train_label)}")
    return All_train_data, All_train_label

def tuev_loader(config):
    Data = {}
    data_path = config['data_dir'] + '/' + config['problem']
    Data['train_data'] = np.load(data_path + '/' + 'train_data.npy', allow_pickle=True)
    Data['train_label'] = np.load(data_path + '/' + 'train_label.npy', allow_pickle=True)
    Data['val_data'] = np.load(data_path + '/' + 'val_data.npy', allow_pickle=True)
    Data['val_label'] = np.load(data_path + '/' + 'val_label.npy', allow_pickle=True)
    Data['All_train_data'] = np.load(data_path + '/' + 'All_train_data.npy', allow_pickle=True)
    Data['All_train_label'] =np.load(data_path + '/' + 'All_train_label.npy', allow_pickle=True)
    Data['test_data'] = np.load(data_path + '/' + 'test_data.npy', allow_pickle=True)
    Data['test_label'] = np.load(data_path + '/' + 'test_label.npy', allow_pickle=True)
    Data['max_len'] = Data['train_data'].shape[1]

    logger.info("{} samples will be used for self-supervised training".format(len(Data['All_train_label'])))
    logger.info("{} samples will be used for fine tuning ".format(len(Data['train_label'])))
    samples, channels, time_steps = Data['train_data'].shape
    logger.info(
        "Train Data Shape is #{} samples, {} channels, {} time steps ".format(samples, channels, time_steps))
    logger.info("{} samples will be used for validation".format(len(Data['val_label'])))
    logger.info("{} samples will be used for test".format(len(Data['test_label'])))
    return Data


def fine_tune_data(Data, label, samples_per_class):
    # Randomly select samples from each class
    selected_indices = []
    for class_label in np.unique(label):
        indices = np.where(label == class_label)[0]
        selected_indices.extend(np.random.choice(indices, size=samples_per_class))
    # Select the corresponding data and labels
    selected_data = Data[selected_indices]
    selected_labels = label[selected_indices]

    return selected_data, selected_labels


def split_dataset(data, label, validation_ratio):
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=1234)
    train_indices, val_indices = zip(*splitter.split(X=np.zeros(len(label)), y=label))
    train_data = data[train_indices]
    train_label = label[train_indices]
    val_data = data[val_indices]
    val_label = label[val_indices]
    return train_data, train_label, val_data, val_label


def load_Preprocessed_DD(file_path, norm=True):
    Data = {}
    all_data = pd.read_csv(file_path)
    # Clean noisy recording = 'X', 'EyesCLOSEDneutral', 'EyesOPENneutral', 'LateBoredomLap'
    all_data = clean_Preprocessed_DD(all_data)
    all_labels = all_data.label__desc  # separate label
    # ------------------------------------------------------------------------------
    # Remove extra information -----------------------------------------------------
    subject_index = all_data.subject_id__desc
    col_index = find_feat_col(all_data)  # Remove description
    value = all_data[col_index]  # Remove description
    # -----------------------------------------------------------------------------
    # Split data to Train, Validation and Test -----------------------------------

    subject_uniq = subject_index.unique()
    test_subjects = subject_uniq[
        np.random.choice(len(subject_uniq), 3, replace=False)]  # Randomly select 3 subjects for testing
    valid_subject = np.random.choice(subject_uniq, 1)  # Randomly select 1 subject for validation

    test_subject_index = np.isin(subject_index, test_subjects)
    valid_subject_index = np.array(subject_index == valid_subject[0])

    test_data = value[test_subject_index]
    test_label = all_labels[test_subject_index]

    valid_data = value[valid_subject_index]
    valid_label = all_labels[valid_subject_index]

    # The remaining subjects will be used for validation
    train_subject_index = ~(test_subject_index | valid_subject_index)
    train_data = value[train_subject_index]
    train_label = all_labels[train_subject_index]

    test_data = reshape_DD(test_data)
    valid_data = reshape_DD(valid_data)
    train_data = reshape_DD(train_data)
    '''
    test_data = preprocess_eeg_data(reshape_DD(test_data), high_freq=50, low_freq=0.1, fs=128)
    valid_data = preprocess_eeg_data(reshape_DD(valid_data), high_freq=50, low_freq=0.1, fs=128)
    train_data = preprocess_eeg_data(reshape_DD(train_data), high_freq=50, low_freq=0.1, fs=128)
    '''


    logger.info("{} samples will be used for training".format(len(train_label)))
    logger.info("{} samples will be used for validation".format(len(valid_label)))
    logger.info("{} samples will be used for testing".format(len(test_label)))

    Data['max_len'] = train_data.shape[-1]
    Data['All_train_data'] = np.concatenate([train_data, valid_data])
    Data['All_train_label'] = np.concatenate([train_label.to_numpy(), valid_label.to_numpy()])
    Data['train_data'] = train_data
    Data['train_label'] = train_label.to_numpy()
    Data['val_data'] = valid_data
    Data['val_label'] = valid_label.to_numpy()
    Data['test_data'] = test_data
    Data['test_label'] = test_label.to_numpy()
    return Data


def load_Crowdsource(file_path):
    Data = {}
    all_data = pd.read_csv(file_path)
    label_type = all_data.labels_i.unique()
    all_data.labels_i = all_data.labels_i.replace(label_type[1], 1)
    all_data.labels_i = all_data.labels_i.replace(label_type[0], 0)

    all_labels = all_data.labels_i
    # Remove extra information -----------------------------------------------------
    subject_index = all_data.subject_id__desc
    col_index = find_feat_col(all_data)  # Remove description
    value = all_data[col_index]  # Remove description

    subject_uniq = subject_index.unique()
    test_subjects = subject_uniq[
        np.random.choice(len(subject_uniq), 3, replace=False)]  # Randomly select 3 subjects for testing

    valid_subject = test_subjects[-1]
    test_subjects = test_subjects[0:-1]

    test_subject_index = np.isin(subject_index, test_subjects)
    valid_subject_index = np.array(subject_index == valid_subject)

    test_data = value[test_subject_index]
    test_label = all_labels[test_subject_index]

    valid_data = value[valid_subject_index]
    valid_label = all_labels[valid_subject_index]

    # The remaining subjects will be used for validation
    train_subject_index = ~(test_subject_index | valid_subject_index)
    train_data = value[train_subject_index]
    train_label = all_labels[train_subject_index]

    test_data = reshape_DD(test_data)
    valid_data = reshape_DD(valid_data)
    train_data = reshape_DD(train_data)

    logger.info("{} samples will be used for training".format(len(train_label)))
    logger.info("{} samples will be used for validation".format(len(valid_label)))
    logger.info("{} samples will be used for testing".format(len(test_label)))

    Data['max_len'] = train_data.shape[-1]
    Data['All_train_data'] = np.concatenate([train_data, valid_data])
    Data['All_train_label'] = np.concatenate([train_label.to_numpy(), valid_label.to_numpy()])
    Data['train_data'] = train_data
    Data['train_label'] = train_label.to_numpy()
    Data['val_data'] = valid_data
    Data['val_label'] = valid_label.to_numpy()
    Data['test_data'] = test_data
    Data['test_label'] = test_label.to_numpy()

    return Data


def find_feat_col(data):
    column_list = data.columns.values.tolist()
    filter_col = filter(lambda a: 'feat' in a, column_list)
    index = list(filter_col)
    return index


def clean_Preprocessed_DD(all_data):
    # Drop other class data ------------------------------------------------------------------------------
    noise_class = ['x', 'EyesCLOSEDneutral', 'EyesOPENneutral', 'LateBoredomLap']
    all_labels = all_data.label__desc  # spliting the labels
    all_data = all_data.drop(np.squeeze(np.where(np.isin(all_labels, noise_class))))  # dropping the other classes

    # Added by Saad Irtza ---------------------------------------------------------
    cq_boolean = np.array(all_data['minimum_cq__desc'] > 3)
    all_data = all_data[cq_boolean]
    # ----------------------------------------------------------------------------
    Distraction = all_data.label__desc.unique()
    Distraction = np.setdiff1d(Distraction, 'Driving')
    Distraction = np.setdiff1d(Distraction, 'BoredomLap')
    all_data.label__desc = all_data.label__desc.replace(Distraction, 1)
    all_data.label__desc = all_data.label__desc.replace('Driving', 0)
    all_data.label__desc = all_data.label__desc.replace('BoredomLap', 0)
    return all_data


def reshape_DD(data):
    data = data.values.reshape(data.shape[0], 14, 256)  # Reshape to 2D
    return data


def preprocess_eeg_data(eeg_data, high_freq, low_freq, fs):
    """
    Preprocess EEG data by applying high-pass and low-pass filters and normalization.

    Args:
        eeg_data (np.ndarray): EEG data tensor of shape (num_samples, num_channels, length).
        high_freq (float): High-pass filter cutoff frequency in Hz.
        low_freq (float): Low-pass filter cutoff frequency in Hz.
        fs (float): Sampling rate in Hz.

    Returns:
        preprocessed_data (np.ndarray): Preprocessed EEG data.
    """
    num_samples, num_channels, length = eeg_data.shape
    preprocessed_data = np.zeros_like(eeg_data)

    for channel in range(num_channels):
        # High-pass filter
        b_high, a_high = signal.butter(4, high_freq, btype='high', fs=fs)
        for sample in range(num_samples):
            eeg_data[sample, channel, :] = signal.lfilter(b_high, a_high, eeg_data[sample, channel, :])

        # Low-pass filter
        b_low, a_low = signal.butter(4, low_freq, btype='low', fs=fs)
        for sample in range(num_samples):
            eeg_data[sample, channel, :] = signal.lfilter(b_low, a_low, eeg_data[sample, channel, :])

        # Normalize using min-max scaling
        min_val = np.min(eeg_data[:, channel, :])
        max_val = np.max(eeg_data[:, channel, :])
        preprocessed_data[:, channel, :] = (eeg_data[:, channel, :] - min_val) / (max_val - min_val)

    return preprocessed_data

def load_chbmit_data(config):
    """专门加载CHBMIT癫痫数据集"""
    Data = {}
    
    # CHBMIT的.npy文件路径（兼容config配置）
    if 'CHBMIT.npy' in config['data_dir']:
        data_path = config['data_dir']
    else:
        data_path = os.path.join(config['data_dir'], 'CHBMIT.npy')
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"CHBMIT数据文件不存在: {data_path}\n请检查预处理是否完成，或路径是否正确")
    
    logger.info(f"加载CHBMIT数据: {data_path}")
    
    # 加载数据
    data_dict = np.load(data_path, allow_pickle=True)
    
    # 处理可能的numpy数组包装
    if isinstance(data_dict, np.ndarray) and data_dict.ndim == 0:
        data_dict = data_dict.item()
    
    # 检查是否是字典格式
    if not isinstance(data_dict, dict):
        raise ValueError(f"CHBMIT数据格式错误，期望字典格式，得到: {type(data_dict)}")
    
    # 提取核心数据
    samples = data_dict['samples']  # 预处理后应为 (n_samples, 64, 16)
    labels = data_dict['labels']    # 形状: (n_samples,)
    
    # 校验关键字段
    required_keys = ['samples', 'labels', 'train_mask', 'val_mask', 'test_mask']
    for key in required_keys:
        if key not in data_dict:
            raise KeyError(f"CHBMIT数据缺少关键字段: {key}")
    
    # 获取掩码
    train_mask = data_dict['train_mask']
    val_mask = data_dict['val_mask']
    test_mask = data_dict['test_mask']
    
    # 形状校验和适配
    logger.info(f"原始CHBMIT样本形状: {samples.shape}")
    if len(samples.shape) == 3:
        # 情况1：已处理为EEG2Rep格式 (n_samples, 64, 16)
        if samples.shape[1:] == (64, 16):
            logger.info("CHBMIT数据已适配EEG2Rep格式 (n_samples, 64, 16)")
        # 情况2：原始预处理格式 (n_samples, 14, 2000)
        elif samples.shape[1:] == (14, 2000):
            logger.info("CHBMIT数据为原始格式 (n_samples, 14, 2000)，训练时InputEmbedding会自动处理")
        else:
            logger.warning(f"CHBMIT样本形状非标准: {samples.shape}，请确认预处理是否正确")
    else:
        raise ValueError(f"CHBMIT样本形状错误，期望3维数组，得到: {samples.shape}")
    
    # 验证掩码长度
    mask_len_check = [len(train_mask), len(val_mask), len(test_mask), len(samples), len(labels)]
    if len(set(mask_len_check)) != 1:
        raise ValueError(f"数据长度不匹配：\n"
                         f"样本数: {len(samples)}, 标签数: {len(labels)}\n"
                         f"训练掩码: {len(train_mask)}, 验证掩码: {len(val_mask)}, 测试掩码: {len(test_mask)}")
    
    # 填充Data字典（核心训练数据）
    Data['train_data'] = samples[train_mask]
    Data['train_label'] = labels[train_mask]
    Data['val_data'] = samples[val_mask]
    Data['val_label'] = labels[val_mask]
    Data['test_data'] = samples[test_mask]
    Data['test_label'] = labels[test_mask]
    
    # 合并训练+验证作为自监督预训练数据
    Data['All_train_data'] = np.concatenate([Data['train_data'], Data['val_data']], axis=0)
    Data['All_train_label'] = np.concatenate([Data['train_label'], Data['val_label']], axis=0)
    
    # 设置max_len（适配EEG2Rep的InputEmbedding）
    if samples.shape[1:] == (64, 16):
        Data['max_len'] = 64  # 片段数
    else:
        Data['max_len'] = samples.shape[2]  # 原始时间步 2000
    
    # 补充CHBMIT特有信息
    Data['sampling_rate'] = data_dict.get('sampling_rate', 200)
    Data['channels'] = data_dict.get('channels', 14)
    
    # 打印加载信息
    logger.info(f"CHBMIT数据加载成功:")
    logger.info(f"  总样本数: {len(samples)}")
    logger.info(f"  训练集: {len(Data['train_label'])} 样本 (发作: {np.sum(Data['train_label']==1)}, 正常: {np.sum(Data['train_label']==0)})")
    logger.info(f"  验证集: {len(Data['val_label'])} 样本 (发作: {np.sum(Data['val_label']==1)}, 正常: {np.sum(Data['val_label']==0)})")
    logger.info(f"  测试集: {len(Data['test_label'])} 样本 (发作: {np.sum(Data['test_label']==1)}, 正常: {np.sum(Data['test_label']==0)})")
    logger.info(f"  总训练数据: {len(Data['All_train_label'])} 样本")
    logger.info(f"  样本形状: {samples.shape}")
    logger.info(f"  采样率: {Data['sampling_rate']}Hz, 通道数: {Data['channels']}")

    # 在load_chbmit_data()的日志中，保持和原有load()一致的格式：
    logger.info("{} samples will be used for self-supervised training".format(len(Data['All_train_label'])))
    logger.info("{} samples will be used for fine tuning ".format(len(Data['train_label'])))
    if len(Data['train_data'].shape) == 3:
        samples, channels, time_steps = Data['train_data'].shape
        logger.info(
            "Train Data Shape is #{} samples, {} channels, {} time steps ".format(samples, channels, time_steps))
    logger.info("{} samples will be used for validation".format(len(Data['val_label'])))
    logger.info("{} samples will be used for test".format(len(Data['test_label'])))
        
    return Data

def load_sleepedf_data(config):
    """专门加载Sleep-EDF数据集"""
    Data = {}
    
    # SleepEDF的.npy文件路径
    if 'SleepEDF.npy' in config['data_dir']:
        data_path = config['data_dir']
    else:
        data_path = os.path.join(config['data_dir'], 'SleepEDF.npy')
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"SleepEDF数据文件不存在: {data_path}")
    
    logger.info(f"加载SleepEDF数据: {data_path}")
    
    # 加载数据
    data_dict = np.load(data_path, allow_pickle=True)
    
    # 处理可能的numpy数组包装
    if isinstance(data_dict, np.ndarray) and data_dict.ndim == 0:
        data_dict = data_dict.item()
    
    if not isinstance(data_dict, dict):
        raise ValueError(f"SleepEDF数据格式错误，期望字典格式，得到: {type(data_dict)}")
    
    # ========== 支持两种格式 ==========
    # 格式A: 掩码格式
    if 'samples' in data_dict and 'labels' in data_dict and 'train_mask' in data_dict:
        logger.info("使用格式A（掩码格式）加载SleepEDF数据")
        
        samples = data_dict['samples']
        labels = data_dict['labels']
        train_mask = data_dict['train_mask']
        val_mask = data_dict.get('val_mask', None)
        test_mask = data_dict.get('test_mask', None)
        
        # 如果没有提供val_mask和test_mask，自动创建
        if val_mask is None or test_mask is None:
            logger.info("自动创建验证和测试掩码...")
            n_samples = len(samples)
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            n_train = int(0.7 * n_samples)
            n_val = int(0.15 * n_samples)
            
            train_mask = np.zeros(n_samples, dtype=bool)
            val_mask = np.zeros(n_samples, dtype=bool)
            test_mask = np.zeros(n_samples, dtype=bool)
            
            train_mask[indices[:n_train]] = True
            val_mask[indices[n_train:n_train+n_val]] = True
            test_mask[indices[n_train+n_val:]] = True
        
        # 填充Data字典
        Data['train_data'] = samples[train_mask]
        Data['train_label'] = labels[train_mask]
        Data['val_data'] = samples[val_mask]
        Data['val_label'] = labels[val_mask]
        Data['test_data'] = samples[test_mask]
        Data['test_label'] = labels[test_mask]
        
        # 合并训练+验证
        Data['All_train_data'] = np.concatenate([Data['train_data'], Data['val_data']], axis=0)
        Data['All_train_label'] = np.concatenate([Data['train_label'], Data['val_label']], axis=0)
        
    # 格式B: 分割格式
    elif 'train_data' in data_dict and 'train_label' in data_dict:
        logger.info("使用格式B（分割格式）加载SleepEDF数据")
        
        Data['train_data'] = data_dict['train_data']
        Data['train_label'] = data_dict['train_label']
        Data['val_data'] = data_dict['val_data']
        Data['val_label'] = data_dict['val_label']
        Data['test_data'] = data_dict['test_data']
        Data['test_label'] = data_dict['test_label']
        
        # 检查是否有All_train_data，如果没有则创建
        if 'All_train_data' in data_dict and 'All_train_label' in data_dict:
            Data['All_train_data'] = data_dict['All_train_data']
            Data['All_train_label'] = data_dict['All_train_label']
        else:
            Data['All_train_data'] = np.concatenate([Data['train_data'], Data['val_data']], axis=0)
            Data['All_train_label'] = np.concatenate([Data['train_label'], Data['val_label']], axis=0)
    
    else:
        raise ValueError("SleepEDF数据格式不支持！必须包含'samples/labels'或'train_data/train_label'")
    
    # 设置max_len
    if len(Data['train_data'].shape) == 3:
        Data['max_len'] = Data['train_data'].shape[2]  # 时间步长
    else:
        Data['max_len'] = Data['train_data'].shape[1]
    
    # 添加元数据
    Data['sampling_rate'] = data_dict.get('metadata', {}).get('sampling_rate', 100)
    Data['channels'] = data_dict.get('metadata', {}).get('n_channels', 2)
    Data['segment_duration'] = data_dict.get('metadata', {}).get('segment_duration', 30)
    
    # 打印加载信息
    logger.info(f"SleepEDF数据加载成功:")
    logger.info(f"  总训练数据: {len(Data['All_train_label'])} 样本")
    logger.info(f"  训练集: {len(Data['train_label'])} 样本 (0={np.sum(Data['train_label']==0)}, 1={np.sum(Data['train_label']==1)})")
    logger.info(f"  验证集: {len(Data['val_label'])} 样本 (0={np.sum(Data['val_label']==0)}, 1={np.sum(Data['val_label']==1)})")
    logger.info(f"  测试集: {len(Data['test_label'])} 样本 (0={np.sum(Data['test_label']==0)}, 1={np.sum(Data['test_label']==1)})")
    logger.info(f"  样本形状: {Data['train_data'].shape}")
    logger.info(f"  采样率: {Data['sampling_rate']}Hz, 通道数: {Data['channels']}, 时长: {Data['segment_duration']}秒")
    
    # 保持和原有load()一致的日志格式
    logger.info("{} samples will be used for self-supervised training".format(len(Data['All_train_label'])))
    logger.info("{} samples will be used for fine tuning ".format(len(Data['train_label'])))
    if len(Data['train_data'].shape) == 3:
        samples, channels, time_steps = Data['train_data'].shape
        logger.info("Train Data Shape is #{} samples, {} channels, {} time steps ".format(samples, channels, time_steps))
    logger.info("{} samples will be used for validation".format(len(Data['val_label'])))
    logger.info("{} samples will be used for test".format(len(Data['test_label'])))
    
    return Data
