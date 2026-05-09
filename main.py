import os
import numpy as np
import pandas as pd
import argparse
import logging
from running import Rep_Learning, Supervised

# Import Project Modules -----------------------------------------------------------------------------------------------
from utils import Setup, Initialization, Data_Loader, print_title

logger = logging.getLogger('__main__')
parser = argparse.ArgumentParser()
# ----------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------ System --------------------------------------------------------
parser.add_argument('--gpu', type=int, default='0', help='GPU index, -1 for CPU')
parser.add_argument('--console', action='store_true', help="Optimize printout for console output; otherwise for file")
parser.add_argument('--seed', default=1234, type=int, help='Seed used for splitting sets')
# --------------------------------------------------- I/O --------------------------------------------------------------
# 修改这里：移除choices限制，支持任意目录
parser.add_argument('--data_dir', default='Dataset/Crowdsource', 
                   help='Data directory')  # 移除choices列表
# 修改这里：添加SleepEDF作为problem选项
parser.add_argument('--problem', type=str, default='DREAMER', 
                   choices=[
                       'DREAMER', 'Crowdsource', 'STEW', 'CHBMIT', 'TUAB', 'TUEV',
                       'SleepEDF', 'SEED', 'DEAP', 'BCI2A', 'ISRUC'
                   ],
                   help='Problem name for data loading')
parser.add_argument('--output_dir', default='Results',
                    help='Root output directory. Time-stamped directories will be created inside.')
parser.add_argument('--print_interval', type=int, default=10, help='Print batch info every this many batches')
# ----------------------------------------------------------------------------------------------------------------------
# ----------------------------------------- Parameters and Hyperparameter ----------------------------------------------
parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=128, help='Training batch size')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.1, help='Dropout regularization ratio')
parser.add_argument('--Norm', type=bool, default=False, help='Data Normalization')
parser.add_argument('--val_ratio', type=float, default=0.2, help="Proportion of the train-set to be used as validation")
parser.add_argument('--val_interval', type=int, default=2, help='Evaluate on validation every XX epochs. Must be >= 1')
parser.add_argument('--key_metric', choices={'loss', 'accuracy'}, default='loss', help='Metric used for best epoch')
# -------------------------------------------------- EEG-JEPA ----------------------------------------------------------
parser.add_argument('--Training_mode', default='Rep-Learning', choices={'Rep-Learning', 'Initialization', 'Supervised'})
parser.add_argument('--Pre_Training', default='In-domain', choices={'In-domain', 'Cross-domain'})
parser.add_argument('--Input_Embedding', default=['C'], choices=['T', 'C', 'C-T'], help="Input Embedding Architecture")
parser.add_argument('--Pos_Embedding', default=['Sin'], choices=['Sin', 'Emb'], help="Position Embedding Architecture")

parser.add_argument('--Encoder', default=['T'], choices=['T', 'C', 'C-T'], help="Context/Target Encoder Architecture")
parser.add_argument('--layers', type=int, default=4, help="Number of layers for the context/target encoders")

parser.add_argument('--pre_layers', type=int, default=2, help="Number of layers for the Predictor")
parser.add_argument('--mask_ratio', type=float, default=0.5, help=" masking ratio")
parser.add_argument('--momentum', type=float, default=0.99, help="Beta coefficient for EMA update")

parser.add_argument('--patch_size', type=int, default=8, help='size')
parser.add_argument('--emb_size', type=int, default=16, help='Internal dimension of transformer embeddings')
parser.add_argument('--dim_ff', type=int, default=256, help='Dimension of feedforward network of transformer layer')
parser.add_argument('--num_heads', type=int, default=8, help='Number of multi-headed attention heads')
#添加低频和高频分界 
parser.add_argument('--low_freq', type=float, default=0.5)
parser.add_argument('--high_freq', type=float, default=40.0)
parser.add_argument('--ssl_variant', type=str, default='enhanced', choices=['original', 'enhanced'],
                   help='Use original EEG2Rep setting or the enhanced variant')
parser.add_argument('--eeg2rep_method', type=str, default=None, choices=['original', 'enhanced'],
                   help='Ablation switch: choose original EEG2Rep or enhanced method (overrides --ssl_variant)')
parser.add_argument('--mask_strategy', type=str, default='topk', choices=['random', 'threshold', 'topk'],
                   help='Masking strategy for pretraining')
parser.add_argument('--samg_entropy_weight', type=float, default=0.0,
                   help='Weight of SAMG mask entropy regularization')
parser.add_argument('--samg_spectral_fusion', type=str, default='gated', choices=['none', 'add', 'gated'],
                   help='How SAMG fuses spectral prior into mask logits.')
parser.add_argument('--samg_spectral_scale', type=float, default=1.0,
                   help='Scale factor for spectral prior when fusing into SAMG.')
parser.add_argument('--samg_spectral_align_weight', type=float, default=0.05,
                   help='Weight for aligning SAMG mask probability with spectral prior.')
parser.add_argument('--samg_semantic_source', type=str, default='shallow', choices=['raw', 'shallow', 'deep'],
                   help='Semantic source used by SAMG mask generator.')
parser.add_argument('--samg_semantic_layers', type=int, default=1,
                   help='Number of shallow encoder layers used when samg_semantic_source=shallow.')
parser.add_argument('--samg_spectral_guidance_epochs', type=int, default=20,
                   help='Number of early epochs where spectral prior actively guides SAMG.')
parser.add_argument('--hard_negative_k', type=int, default=0,
                   help='Top-k hard negatives for MoCo loss. 0 disables hard negative mining (Route-1 default).')
parser.add_argument('--use_samg', type=int, default=1, choices=[0, 1], help='Enable semantic-aware masking')
parser.add_argument('--use_temporal', type=int, default=0, choices=[0, 1], help='Enable temporal consistency branch')
parser.add_argument('--use_vicreg', type=int, default=0, choices=[0, 1], help='Enable VICReg regularization')
parser.add_argument('--use_orthogonal', type=int, default=0, choices=[0, 1], help='Enable content-style orthogonal loss')
parser.add_argument('--use_band', type=int, default=1, choices=[0, 1], help='Enable spectral consistency branch')
parser.add_argument('--spectral_module', type=str, default='afta', choices=['none', 'band', 'afta'],
                   help='Spectral branch used for ablation. Route-1 default is afta.')
parser.add_argument('--use_content', type=int, default=0, choices=[0, 1], help='Use content subspace for projector/probe')
parser.add_argument('--classifier_mode', type=str, default='full_spectral',
                   choices=['full', 'content', 'content_spectral', 'full_spectral'],
                   help='Feature mode used by supervised classifier head.')
parser.add_argument('--finetune_lr', type=float, default=5e-5,
                   help='Learning rate used in supervised finetuning stage.')
parser.add_argument('--finetune_head_lr_mult', type=float, default=5.0,
                   help='LR multiplier for classifier head during finetuning.')
parser.add_argument('--finetune_weight_decay', type=float, default=1e-4,
                   help='Weight decay used in supervised finetuning stage.')
parser.add_argument('--finetune_freeze_backbone', type=int, default=0, choices=[0, 1],
                   help='Freeze pretrained encoder/spectral modules and train only classifier head during finetuning.')
# ----------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------
args = parser.parse_args()
All_Results = np.array([['Datasets', 'FC_layer']])

if __name__ == '__main__':
    # ========== EEG2Rep方法总开关（消融） ==========
    if args.eeg2rep_method is not None:
        args.ssl_variant = args.eeg2rep_method

    # 使用原始EEG2Rep时，统一关闭增强模块，避免参数冲突
    if args.ssl_variant == 'original':
        args.use_samg = 0
        args.use_temporal = 0
        args.use_vicreg = 0
        args.use_orthogonal = 0
        args.use_band = 0
        args.spectral_module = 'none'
        args.use_content = 0
        args.mask_strategy = 'random'
        args.samg_spectral_fusion = 'none'
        args.samg_spectral_align_weight = 0.0
        args.samg_semantic_source = 'raw'
        args.samg_semantic_layers = 0
        args.samg_spectral_guidance_epochs = 0
        args.classifier_mode = 'full'
        args.hard_negative_k = 0
    else:
        args.use_band = 0 if args.spectral_module == 'none' else 1
        if args.spectral_module == 'none':
            args.samg_spectral_fusion = 'none'
            args.samg_spectral_align_weight = 0.0
        if args.classifier_mode in ('content', 'content_spectral') and args.use_content == 0:
            args.classifier_mode = 'full_spectral' if args.classifier_mode == 'content_spectral' else 'full'
        if args.classifier_mode in ('content_spectral', 'full_spectral') and args.spectral_module == 'none':
            if args.classifier_mode == 'content_spectral':
                args.classifier_mode = 'content' if args.use_content == 1 else 'full'
            else:
                args.classifier_mode = 'full'

    logger.info(
        f"EEG2Rep method: {args.ssl_variant} | "
        f"SAMG={args.use_samg}, Temporal={args.use_temporal}, VICReg={args.use_vicreg}, "
        f"Orthogonal={args.use_orthogonal}, Spectral={args.spectral_module}, Content={args.use_content}, "
        f"Mask={args.mask_strategy}, SAMG_entropy_w={args.samg_entropy_weight}, "
        f"SAMG_spec_fusion={args.samg_spectral_fusion}, SAMG_spec_align_w={args.samg_spectral_align_weight}, "
        f"Classifier={args.classifier_mode}, HardNegK={args.hard_negative_k}"
    )

    # ========== 自动检测数据集类型 ==========
    data_dir_lower = args.data_dir.lower()
    
    # CHBMIT检测（保持原有逻辑）
    if 'CHBMIT' in args.data_dir or 'chbmit' in data_dir_lower or 'chb-mit' in data_dir_lower:
        args.problem = 'CHBMIT'  # 自动设置problem为CHBMIT
        logger.info(f"检测到CHBMIT数据集，自动设置 --problem={args.problem}")
    
    # ========== 新增：SleepEDF检测 ==========
    elif (
        'sleepedf' in data_dir_lower
        or args.problem == 'SleepEDF'
        or ('sleep' in data_dir_lower and args.problem not in ['ISRUC'])
    ):
        args.problem = 'SleepEDF'
        logger.info(f"检测到SleepEDF数据集，自动设置 --problem={args.problem}")
        
        # 如果用户手动指定了SleepEDF但data_dir不包含sleep，尝试自动查找
        if 'sleep' not in data_dir_lower:
            possible_paths = [
                'Dataset/SleepEDF',
                'SleepEDF',
                '../Dataset/SleepEDF',
                './Dataset/SleepEDF',
                args.data_dir  # 保持用户指定的目录
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    args.data_dir = path
                    logger.info(f"自动设置data_dir为: {args.data_dir}")
                    break
                # 检查是否有.npy文件
                elif os.path.exists(os.path.join(path, 'SleepEDF.npy')):
                    args.data_dir = path
                    logger.info(f"自动设置data_dir为: {args.data_dir} (找到SleepEDF.npy)")
                    break
    
    # ========== 如果用户手动指定了problem，则使用用户指定的 ==========
    # 但已在上面的检测中处理了CHBMIT和SleepEDF
    
    # 打印最终配置
    logger.info(f"最终配置: data_dir={args.data_dir}, problem={args.problem}")
    
    # ========== 检查SleepEDF数据文件是否存在 ==========
    if args.problem == 'SleepEDF':
        sleepedf_npy_path = os.path.join(args.data_dir, 'SleepEDF.npy')
        if not os.path.exists(sleepedf_npy_path):
            logger.warning(f"SleepEDF.npy文件不存在: {sleepedf_npy_path}")
            logger.warning("请确保已经运行了预处理脚本并生成了SleepEDF.npy文件")
            logger.warning("尝试在以下位置查找:")
            for root, dirs, files in os.walk('.'):
                for file in files:
                    if file == 'SleepEDF.npy':
                        logger.warning(f"  找到: {os.path.join(root, file)}")
                        # 自动更新路径
                        args.data_dir = root
                        logger.info(f"自动更新data_dir为: {args.data_dir}")
                        break
    
    config = Setup(args)
    config['device'] = Initialization(config)
    
    # ========== 添加SleepEDF标题打印 ==========
    if config['problem'] == 'SleepEDF':
        print_title('SleepEDF')
    else:
        print_title(config['problem'])
    
    logger.info("Loading Data ...")
    Data = Data_Loader(config)
    
    # ================= Sampling Rate Configuration =================
    # EEG sampling rate for each dataset (Hz)
    if config['problem'] == 'SleepEDF':
        config['sampling_rate'] = 100
    elif config['problem'] == 'CHBMIT':
        config['sampling_rate'] = 256
    elif config['problem'] == 'TUAB' or config['problem'] == 'TUEV':
        config['sampling_rate'] = 250
    elif config['problem'] == 'SEED':
        config['sampling_rate'] = 200
    elif config['problem'] == 'DEAP':
        config['sampling_rate'] = 128
    elif config['problem'] == 'BCI2A':
        config['sampling_rate'] = 250
    elif config['problem'] == 'ISRUC':
        config['sampling_rate'] = 200
    elif config['problem'] in ['DREAMER', 'Crowdsource', 'STEW']:
        config['sampling_rate'] = 128
    else:
        config['sampling_rate'] = 256

    logger.info(f"Sampling rate set to {config['sampling_rate']} Hz")
    # 根据数据集自动调整默认频段
    if config['problem'] == 'SleepEDF':
        config['freq_bands'] = [
            (0.5, 4.0),   # delta
            (4.0, 8.0),   # theta
            (8.0, 13.0),  # alpha
            (13.0, 30.0)  # beta
        ]

    elif config['problem'] == 'CHBMIT':
        config['freq_bands'] = [
            (0.5, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 50.0)
        ]


    elif config['problem'] == 'BCI2A':
        config['freq_bands'] = [
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 45.0)
        ]

    elif config['problem'] == 'ISRUC':
        config['freq_bands'] = [
            (0.5, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0)
        ]

    elif config['problem'] in ['DREAMER', 'Crowdsource', 'STEW']:
        config['freq_bands'] = [
            (1.0, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 45.0)
        ]

    else:
        config['freq_bands'] = [
            (args.low_freq, args.high_freq)
        ]



    best_aggr_metrics_test = {}
    all_metrics = {}
    if config['Training_mode'] == 'Rep-Learning':
        best_aggr_metrics_test, all_metrics = Rep_Learning(config, Data)
    elif config['Training_mode'] == 'Supervised':
        best_aggr_metrics_test, all_metrics = Supervised(config, Data)

    print_str = 'Best Model Test Summary: '
    for k, v in best_aggr_metrics_test.items():
        print_str += '{}: {} | '.format(k, v)
    
    # ========== 添加SleepEDF标题打印 ==========
    if config['problem'] == 'SleepEDF':
        print_title('SleepEDF')
    else:
        print_title(config['problem'])
    
    print(print_str)
    
    # 修正：确保all_metrics有'total_accuracy'键
    total_accuracy = all_metrics.get('total_accuracy', 'N/A')
    dic_position_results = [config['problem'], total_accuracy]
    All_Results = np.vstack((All_Results, dic_position_results))

    # 保存CSV
    All_Results_df = pd.DataFrame(All_Results)
    
    # ========== 修改：根据数据集类型保存不同的CSV文件 ==========
    if config['problem'] == 'SleepEDF':
        csv_filename = os.path.join(config['output_dir'], config['Training_mode'] + '_SleepEDF.csv')
    elif config['problem'] == 'CHBMIT':
        csv_filename = os.path.join(config['output_dir'], config['Training_mode'] + '_CHBMIT.csv')
    else:
        csv_filename = os.path.join(config['output_dir'], config['Training_mode'] + '_' + config['problem'] + '.csv')
    
    All_Results_df.to_csv(csv_filename, index=False, header=False)
    logger.info(f"结果已保存到: {csv_filename}")
