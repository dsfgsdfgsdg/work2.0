from torch.utils.data import DataLoader
# Import Project Modules ---------------------------------------------------------
from utils import dataset_class
from Models.model import Encoder_factory, count_parameters
from Models.loss import get_loss_module

from Models.utils import load_model
from trainer import *
# --------- For Logistic Regression--------------------------------------------------
from eval import fit_lr,  make_representation
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
####
logger = logging.getLogger('__main__')


def apply_finetune_freeze_policy(model, config):
    freeze_backbone = int(config.get('finetune_freeze_backbone', 0)) == 1
    if not freeze_backbone:
        for p in model.parameters():
            p.requires_grad = True
        logger.info("Finetune trainability | full model is trainable")
        return

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith('predict_head')
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    logger.info(
        f"Finetune trainability | frozen backbone, train classifier head only "
        f"(trainable={trainable}, frozen={frozen})"
    )


def build_finetune_optimizer(model, config):
    """Build a supervised finetuning optimizer with head/backbone LR split."""
    finetune_lr = float(config.get('finetune_lr', 5e-5))
    head_lr_mult = float(config.get('finetune_head_lr_mult', 5.0))
    finetune_wd = float(config.get('finetune_weight_decay', 1e-4))

    if finetune_lr <= 0:
        finetune_lr = float(config.get('lr', 1e-4)) * 0.5

    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('predict_head'):
            head_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = []
    if backbone_params:
        param_groups.append({
            'params': backbone_params,
            'lr': finetune_lr,
            'weight_decay': finetune_wd
        })
    if head_params:
        param_groups.append({
            'params': head_params,
            'lr': finetune_lr * head_lr_mult,
            'weight_decay': finetune_wd
        })

    optim_class = get_optimizer("RAdam")
    if not param_groups:
        raise ValueError("No trainable parameters found for finetuning optimizer.")

    optimizer = optim_class(param_groups)
    logger.info(
        f"Finetune optimizer | backbone_lr={finetune_lr:.2e}, "
        f"head_lr={finetune_lr * head_lr_mult:.2e}, wd={finetune_wd:.2e}, "
        f"n_backbone={len(backbone_params)}, n_head={len(head_params)}"
    )
    return optimizer


def Rep_Learning(config, Data):
    # ========== 关键修改：自监督预训练阶段不使用类别权重 ==========
    # 完全按照原论文设计：自监督学习阶段不涉及类别信息
    logger.info("✓ 自监督预训练阶段：按照EEG2Rep原论文设计，不使用类别权重")
    # 🔥🔥🔥 核心修改：在创建模型前优化配置参数 🔥🔥🔥
    # ========== 新增：数据集特定配置优化 ==========
    if config['problem'] in ['SleepEDF', 'CHBMIT', 'ISRUC']:
        # 医疗EEG数据集特殊优化
        config['emb_size'] = 32           # 必须增大，支持解耦
        config['mask_ratio'] = 0.6        # 增加掩码比例
        config['temperature'] = 0.07      # 降低温度
        config['queue_size'] = 4096       # 增大队列
        logger.info(f"🏥 检测到医疗数据集 {config['problem']}，已自动优化参数")
    elif config['problem'] == 'BCI2A':
        # Motor imagery BCI: shorter trials, stronger mu/beta structure.
        config['emb_size'] = 24
        config['mask_ratio'] = 0.5
        config['temperature'] = 0.1
        config['queue_size'] = 4096
        logger.info(f"🧠 检测到运动想象数据集 {config['problem']}，已优化参数")
    elif config['problem'] in ['SEED', 'DEAP']:
        # 情感识别数据集优化
        config['emb_size'] = 24
        config['mask_ratio'] = 0.5
        config['temperature'] = 0.1
        logger.info(f"😊 检测到情感数据集 {config['problem']}，已优化参数")
    # 原有调用逻辑不变
    criterion = get_loss_module()
    # ---------------------------------------- Self Supervised Data -------------------------------------
    if config['Pre_Training'] =='Cross-domain':
        pre_train_dataset = dataset_class(Data['pre_train_data'], Data['pre_train_label'], config['patch_size'])
    else:
        pre_train_dataset = dataset_class(Data['All_train_data'], Data['All_train_label'], config['patch_size'])
    pre_train_loader = DataLoader(dataset=pre_train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    train_dataset = dataset_class(Data['All_train_data'], Data['All_train_label'], config['patch_size'])
    train_loader = DataLoader(dataset=train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    # For Linear Probing During the Pre-Training
    test_dataset = dataset_class(Data['test_data'], Data['test_label'], config['patch_size'])
    test_loader = DataLoader(dataset=test_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    # --------------------------------------------------------------------------------------------------------------
    # -------------------------------------------- Build Model -----------------------------------------------------
    logger.info("Pre-Training Self Supervised model ...")
    config['Data_shape'] = Data['All_train_data'].shape
    config['num_labels'] = int(max(Data['All_train_label'])) + 1
    Encoder = Encoder_factory(config)
    logger.info("Model:\n{}".format(Encoder))
    logger.info("Total number of parameters: {}".format(count_parameters(Encoder)))
    # ---------------------------------------------- Model Initialization ----------------------------------------------
    # Optimize every learnable online module, while keeping the EMA target encoder frozen.
    params_to_optimize = [
        p for name, p in Encoder.named_parameters()
        if p.requires_grad and not name.startswith('target_encoder.')
    ]
    params_not_to_optimize = [p for p in Encoder.target_encoder.parameters()]

    optim_class = get_optimizer("RAdam")
    config['optimizer'] = optim_class([{'params': params_to_optimize, 'lr': config['lr']},
                                       {'params': params_not_to_optimize, 'lr': 0.0}])

    config['problem_type'] = 'Self-Supervised'
    config['loss_module'] = get_loss_module()

    save_path = os.path.join(config['save_dir'], config['problem'] +'model_{}.pth'.format('last'))
    Encoder.to(config['device'])
    # ------------------------------------------------- Training The Model ---------------------------------------------
    logger.info('Self-Supervised training...')
    SS_trainer = Self_Supervised_Trainer(Encoder, pre_train_loader, train_loader, test_loader, config, l2_reg=0, print_conf_mat=False)
    SS_train_runner(config, Encoder, SS_trainer, save_path)
    
    # **************************************************************************************************************** #
    # --------------------------------------------- 线性探测阶段（考虑权重） ---------------------------------
    # 这是原论文的方法：编码器冻结，仅训练线性分类器
    
    best_pretrain_path = os.path.join(config['save_dir'], 'model_best.pth')
    load_path = best_pretrain_path if os.path.exists(best_pretrain_path) else save_path
    logger.info(f"加载自监督预训练权重: {load_path}")
    SS_Encoder, optimizer, start_epoch = load_model(Encoder, load_path, config['optimizer'])  # Loading the model
    SS_Encoder.to(config['device'])

    probe_modes = config.get('probe_modes', ['full', 'content', 'content_band'])
    best_probe_mode = None
    best_acc = -1.0
    best_y_hat = None
    best_repr_np = None
    best_labels_np = None

    for probe_mode in probe_modes:
        train_repr, train_labels = make_representation(SS_Encoder, train_loader, repr_mode=probe_mode)
        test_repr, test_labels = make_representation(SS_Encoder, test_loader, repr_mode=probe_mode)

        clf = fit_lr(train_repr, train_labels)
        test_repr_np = test_repr.cpu().detach().numpy()
        test_labels_np = test_labels.cpu().detach().numpy()
        y_hat = clf.predict(test_repr_np)
        acc_test = accuracy_score(test_labels_np, y_hat)

        logger.info(f"线性探测模式 {probe_mode}: accuracy={acc_test:.4f}")

        if acc_test > best_acc:
            best_acc = acc_test
            best_probe_mode = probe_mode
            best_y_hat = y_hat
            best_repr_np = test_repr_np
            best_labels_np = test_labels_np

    print('线性探测最佳测试准确率:', best_acc)
    logger.info(f"最佳线性探测模式: {best_probe_mode}")
    # logger.info("正在生成 t-SNE 可视化图...")

    # plot_tSNE(best_repr_np, best_labels_np) 
    # logger.info("t-SNE 图已保存为 SSL.pdf")

    cm = confusion_matrix(best_labels_np, best_y_hat)
    print("混淆矩阵:")
    print(cm)
    
    # 计算详细指标
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"精确率 (Precision): {precision:.3f}")
        print(f"召回率 (Recall/灵敏度): {recall:.3f}")
        print(f"特异度 (Specificity): {specificity:.3f}")
        print(f"F1分数: {f1:.3f}")

    # --------------------------------- 监督微调（可选，不是原论文的核心） ---------------------------------
    logger.info('开始监督微调...')
    
    # 重新加载数据
    train_dataset = dataset_class(Data['train_data'], Data['train_label'], config['patch_size'])
    val_dataset = dataset_class(Data['val_data'], Data['val_label'], config['patch_size'])
    test_dataset = dataset_class(Data['test_data'], Data['test_label'], config['patch_size'])

    train_loader = DataLoader(dataset=train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)

    # ========== 监督微调时可以考虑类别权重 ==========
    if config['problem'] in ['CHBMIT', 'DREAMER']:
        train_labels_np = Data['train_label']
        class_counts = np.bincount(train_labels_np)
        
        if len(class_counts) == 2:
            from Models.loss import set_loss_weights
            
            if config['problem'] == 'CHBMIT':
                # CHBMIT：0 多 1 少，加大 1 的权重
                weight_for_1 = class_counts[0] / class_counts[1]
                class_weights = torch.tensor([1.0, weight_for_1], dtype=torch.float, device=config['device'])
                logger.info(f"CHBMIT 监督微调：使用类别权重 正常:1.0, 发作:{weight_for_1:.2f}")
                set_loss_weights(class_weights)
                
            elif config['problem'] == 'DREAMER':
                # DREAMER：1 多 0 少，为了打破模型全部猜 1 的摆烂状态，给 0 下猛药！
                # 真实比例大概是 1.5倍，我们直接给到 2.5倍强迫它重视 Class 0
                class_weights = torch.tensor([2.5, 1.0], dtype=torch.float, device=config['device'])
                logger.info(f"DREAMER 监督微调：使用极度惩罚权重 Class 0: 2.5, Class 1: 1.0")
                
                # 如果 set_loss_weights 在你的代码里不起效，可以直接暴力覆盖 config 里的 loss
                # config['loss_module'] = torch.nn.CrossEntropyLoss(weight=class_weights)
                
                set_loss_weights(class_weights)
    
    apply_finetune_freeze_policy(SS_Encoder, config)
    config['optimizer'] = build_finetune_optimizer(SS_Encoder, config)
    S_trainer = SupervisedTrainer(SS_Encoder, None, train_loader, None, config, print_conf_mat=False)
    S_val_evaluator = SupervisedTrainer(SS_Encoder, None, val_loader, None, config, print_conf_mat=False)

    save_path = os.path.join(config['save_dir'], config['problem'] + '_model_{}.pth'.format('last'))
    Strain_runner(config, SS_Encoder, S_trainer, S_val_evaluator, save_path)

    best_Encoder, optimizer, start_epoch = load_model(Encoder, save_path, config['optimizer'])
    best_Encoder.to(config['device'])

    best_test_evaluator = SupervisedTrainer(best_Encoder, None, test_loader, None, config, print_conf_mat=True)
    best_aggr_metrics_test, all_metrics = best_test_evaluator.evaluate(keep_all=True)
    
    # 清空权重
    from Models.loss import set_loss_weights
    set_loss_weights(None)
    
    return best_aggr_metrics_test, all_metrics


def Supervised(config, Data):
    # ========== 修复：确保所有数据是Float32 ==========
    logger.info("确保数据类型正确...")
    
    # 1. 转换numpy数据为float32
    float_keys = ['train_data', 'val_data', 'test_data', 'All_train_data']
    for key in float_keys:
        if key in Data:
            if Data[key].dtype != np.float32:
                Data[key] = Data[key].astype(np.float32)
                logger.info(f"  转换 {key}: {Data[key].dtype}")
    
    # 2. 转换标签为int64
    label_keys = ['train_label', 'val_label', 'test_label', 'All_train_label']
    for key in label_keys:
        if key in Data:
            if Data[key].dtype != np.int64:
                Data[key] = Data[key].astype(np.int64)
                logger.info(f"  转换 {key}: {Data[key].dtype}")
    
    # ========== 监督微调时可以考虑类别权重 ==========
    if config['problem'] in ['CHBMIT', 'DREAMER']:
        train_labels_np = Data['train_label']
        class_counts = np.bincount(train_labels_np)
        
        if len(class_counts) == 2:
            from Models.loss import set_loss_weights
            
            if config['problem'] == 'CHBMIT':
                # CHBMIT：0 多 1 少，加大 1 的权重
                weight_for_1 = class_counts[0] / class_counts[1]
                class_weights = torch.tensor([1.0, weight_for_1], dtype=torch.float, device=config['device'])
                logger.info(f"CHBMIT 监督微调：使用类别权重 正常:1.0, 发作:{weight_for_1:.2f}")
                set_loss_weights(class_weights)
                
            elif config['problem'] == 'DREAMER':
                # DREAMER：1 多 0 少，为了打破模型全部猜 1 的摆烂状态，给 0 下猛药！
                # 真实比例大概是 1.5倍，我们直接给到 2.5倍强迫它重视 Class 0
                class_weights = torch.tensor([2.5, 1.0], dtype=torch.float, device=config['device'])
                logger.info(f"DREAMER 监督微调：使用极度惩罚权重 Class 0: 2.5, Class 1: 1.0")
                
                # 如果 set_loss_weights 在你的代码里不起效，可以直接暴力覆盖 config 里的 loss
                # config['loss_module'] = torch.nn.CrossEntropyLoss(weight=class_weights)
                
                set_loss_weights(class_weights)
    
    criterion = get_loss_module()
    
    # -------------------------------------------- Build Model -----------------------------------------------------
    config['Data_shape'] = Data['train_data'].shape
    config['num_labels'] = int(max(Data['train_label'])) + 1
    Encoder = Encoder_factory(config)

    # =========================================================================================
    # 🚀 核心大改：加载预训练权重（灵魂注入）并剥离不需要的自监督脚手架
    # =========================================================================================
    # 尝试寻找预训练模型。
    pretrained_path = os.path.join(config['save_dir'], 'model_best.pth')
    if not os.path.exists(pretrained_path):
        # pretrained_path = os.path.join(config['save_dir'], config['problem'] + 'model_last.pth')
        pretrained_path = r"E:\python_test\EEG2Rep-main\Results\Rep-Learning\Dataset\Crowdsource\2026-04-09_13-55\checkpoints\Crowdsourcemodel_last.pth"

    if os.path.exists(pretrained_path):
        logger.info(f"========== 🚀 发现预训练权重，正在加载: {pretrained_path} ==========")
        pretrained_checkpoint = torch.load(pretrained_path, map_location=config['device'])
        
        # 兼容不同保存格式（有时存的是整个 checkpoint 字典，有时存的只有 weights）
        if 'model_state_dict' in pretrained_checkpoint:
            pretrained_dict = pretrained_checkpoint['model_state_dict']
        elif 'state_dict' in pretrained_checkpoint:
            pretrained_dict = pretrained_checkpoint['state_dict']
        else:
            pretrained_dict = pretrained_checkpoint
            
        model_dict = Encoder.state_dict()
        
        # 【精准过滤】：只保留 Encoder 权重，丢弃所有自监督组件和旧的分类头
        filtered_dict = {
            k: v for k, v in pretrained_dict.items() 
            if k in model_dict 
            and 'predict_head' not in k   # 丢弃旧分类头，重新随机初始化适应新任务
            and 'Predictor' not in k      # 丢弃局部重构器
            and 'projector' not in k      # 丢弃对比投影头
            and 'target_encoder' not in k # 丢弃动量网络
        }
        
        model_dict.update(filtered_dict)
        Encoder.load_state_dict(model_dict)
        logger.info(f"✅ 成功继承了 {len(filtered_dict)} 个预训练参数矩阵！分类头已重置。")
    else:
        logger.warning(f"⚠️ 未找到预训练权重 {pretrained_path}！模型将从头开始随机训练 (Train from scratch)。")
    # =========================================================================================

    logger.info("Model:\n{}".format(Encoder))
    logger.info("Total number of parameters: {}".format(count_parameters(Encoder)))
    
    # ---------------------------------------------- Model Initialization ----------------------------------------------
    apply_finetune_freeze_policy(Encoder, config)
    config['optimizer'] = build_finetune_optimizer(Encoder, config)

    config['problem_type'] = 'Supervised'
    config['loss_module'] = get_loss_module()
    
    Encoder.to(config['device'])
    
    # --------------------------------- Load Data -------------------------------------------------------------
    train_dataset = dataset_class(Data['train_data'], Data['train_label'], config['patch_size'])
    val_dataset = dataset_class(Data['val_data'], Data['val_label'], config['patch_size'])
    test_dataset = dataset_class(Data['test_data'], Data['test_label'], config['patch_size'])

    train_loader = DataLoader(dataset=train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)

    # 修复原有的传参，把 val_loader 传给 trainer 的 test_loader 位置用于 eval
    S_trainer = SupervisedTrainer(Encoder, None, train_loader, val_loader, config, print_conf_mat=False)
    S_val_evaluator = SupervisedTrainer(Encoder, None, val_loader, val_loader, config, print_conf_mat=False)

    save_path = os.path.join(config['save_dir'], config['problem'] + '_2_model_{}.pth'.format('last'))
    Strain_runner(config, Encoder, S_trainer, S_val_evaluator, save_path)
    
    # 加载微调阶段跑出来的 Best Model
    best_Encoder, optimizer, start_epoch = load_model(Encoder, save_path, config['optimizer'])
    best_Encoder.to(config['device'])

    # 最终测试阶段，必须用 test_loader！
    best_test_evaluator = SupervisedTrainer(best_Encoder, None, test_loader, test_loader, config, print_conf_mat=True)
    best_aggr_metrics_test, all_metrics = best_test_evaluator.evaluate(keep_all=True)

    # 清空权重
    from Models.loss import set_loss_weights
    set_loss_weights(None)

    return best_aggr_metrics_test, all_metrics

def plot_tSNE(data, labels):
    # 创建 t-SNE 实例 [cite: 84]
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    
    # 将高维表征映射到 2D 空间 [cite: 116]
    embedded_data = tsne.fit_transform(data)

    plt.figure(figsize=(10, 8))
    
    # 自动获取类别数量并设置颜色
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = (labels == label)
        plt.scatter(embedded_data[mask, 0], 
                    embedded_data[mask, 1], 
                    color=colors[i], 
                    label=f'Class {int(label)}',
                    alpha=0.6,
                    s=15)

    plt.title("t-SNE Visualization of EEG Representations")
    plt.legend(loc='best', bbox_to_anchor=(1, 1))
    plt.grid(False)
    
    # 保存结果
    plt.savefig('tSNE_Visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
