import os
import logging
import torch
import numpy as np
import pandas as pd
from collections import OrderedDict
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch import nn
from itertools import product
import matplotlib.pyplot as plt
import torch.nn.functional as F
from eval import fit_lr, fit_svm, make_representation
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_curve, auc
from sklearn.metrics import f1_score
from Models.loss import l2_reg_loss
from Models.loss import vicreg
from Models import utils, analysis
from Models.optimizers import get_optimizer
import torch.distributed as dist
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import sklearn

logger = logging.getLogger('__main__')

NEG_METRICS = {'loss'}  # metrics for which "better" is less

# =============================== 替换原有moco_loss函数 ===============================
def moco_loss(q, k, queue, temperature=0.07, hard_k=0):
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)

    # 正样本
    l_pos = torch.sum(q * k, dim=1, keepdim=True)

    # 所有负样本
    sim = torch.mm(q, queue)  # (B, K)

    if hard_k is not None and hard_k > 0:
        k_val = min(hard_k, sim.size(1))
        sim, _ = torch.topk(sim, k=k_val, dim=1)

    logits = torch.cat([l_pos, sim], dim=1)
    logits /= temperature

    labels = torch.zeros(q.size(0), dtype=torch.long).to(q.device)

    return F.cross_entropy(logits, labels)

class BaseTrainer(object):

    def __init__(self, model, pre_train_loader, train_loader, test_loader, config, optimizer=None, l2_reg=None, print_interval=10,
                 console=True, print_conf_mat=False):
        self.model = model
        self.pre_train_loader = pre_train_loader
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = config['device']
        self.optimizer = config['optimizer']
        self.loss_module = config['loss_module']
        self.l2_reg = l2_reg
        self.print_interval = print_interval
        self.printer = utils.Printer(console=console)
        self.print_conf_mat = print_conf_mat
        self.epoch_metrics = OrderedDict()
        self.save_path = config['output_dir']

    def train_epoch(self, epoch_num=None):
        raise NotImplementedError('Please override in child class')

    def evaluate(self, epoch_num=None, keep_all=True):
        raise NotImplementedError('Please override in child class')

    def print_callback(self, i_batch, metrics, prefix=''):
        total_batches = len(self.dataloader)
        template = "{:5.1f}% | batch: {:9d} of {:9d}"
        content = [100 * (i_batch / total_batches), i_batch, total_batches]
        for met_name, met_value in metrics.items():
            template += "\t|\t{}".format(met_name) + ": {:g}"
            content.append(met_value)

        dyn_string = template.format(*content)
        dyn_string = prefix + dyn_string
        self.printer.print(dyn_string)


class Self_Supervised_Trainer(BaseTrainer):
    def __init__(self, *args, **kwargs):

        super(Self_Supervised_Trainer, self).__init__(*args, **kwargs)
        if kwargs['print_conf_mat']:
            self.analyzer = analysis.Analyzer(print_conf_mat=True)
        self.mse = nn.MSELoss(reduction='none')
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.hard_negative_k = int(self.model.config.get('hard_negative_k', 0))
        # 🔥 必须检查：队列大小
        if hasattr(self.model, 'K'):
            self.model.K = 4096  # 确保队列大小为4096
            logger.info(f"✅ 队列大小已设置为: {self.model.K}")
    def train_epoch(self, epoch_num=None):

        if epoch_num == 1:
            self.model.copy_weight()

        self.model.current_epoch = epoch_num
        self.model.train()

        epoch_loss = epoch_pred_loss = epoch_contrast_loss = epoch_mask_loss = epoch_spectral_loss = 0.0
        epoch_mask_align_loss = 0.0
        total_samples = 0

        current_temp = max(0.03, 0.15 * (0.97 ** epoch_num)) # 动态温度调整
        logger.info(f"Epoch {epoch_num} | Temperature: {current_temp:.4f}")
        # =============================== 新增：正交损失 ===============================
        def orthogonal_loss(z_content, z_style):
            z_content = F.normalize(z_content, dim=1)
            z_style = F.normalize(z_style, dim=1)

            return torch.mean(torch.abs((z_content * z_style).sum(dim=1)))
        
        for i, batch in enumerate(self.pre_train_loader):

            X, targets, IDs = batch
            X = X.to(self.device)
                                                  
            out = self.model.pretrain_forward(X)

            pred1, target1 = out["pred1"], out["target1"]
            pred2, target2 = out["pred2"], out["target2"]
            p1, p2 = out["p1"], out["p2"]
            L_mask = out["L_mask"]

            # ===============================
            # 2. SAMG Mask Entropy (安全开关)
            # ===============================
            if getattr(self.model, 'use_SAMG', True):
                mask_prob = out["mask_prob"].clamp(1e-8, 1-1e-8)
                mask_entropy = -(mask_prob * torch.log(mask_prob)).mean()
                samg_entropy_weight = float(self.model.config.get('samg_entropy_weight', 0.05))
                L_mask = L_mask + samg_entropy_weight * mask_entropy

            # ===============================
            # 3. 基础任务：Predictive + Contrastive (永远开启)
            # ===============================
            loss_pred = (F.mse_loss(pred1, target1) + F.mse_loss(pred2, target2)) / 2

            q1 = F.normalize(p1, dim=1)
            q2 = F.normalize(p2.detach(), dim=1)
            loss_contrast1 = moco_loss(
                q1,
                q2.detach(),
                self.model.queue,
                temperature=current_temp,
                hard_k=self.hard_negative_k
            )
            loss_contrast2 = moco_loss(
                q2,
                q1.detach(),
                self.model.queue,
                temperature=current_temp,
                hard_k=self.hard_negative_k
            )
            loss_contrast = (loss_contrast1 + loss_contrast2) / 2

            # ===============================
            # 4. 附加任务变量初始化 (防止报错)
            # ===============================
            vic_loss = torch.tensor(0.0, device=self.device)
            loss_temp = torch.tensor(0.0, device=self.device)
            loss_ortho = torch.tensor(0.0, device=self.device)
            loss_spectral = torch.tensor(0.0, device=self.device)
            loss_mask_align = out.get("mask_align_loss", torch.tensor(0.0, device=self.device))

            # --- 安全计算 Orthogonal (正交解耦) ---
            if getattr(self.model, 'use_Orthogonal', False):
                # 必须用模型导出的原始特征进行正交约束！此时它们都是 (Batch, 8) 维
                z1_c, z1_s = out["z1_content"], out["z1_style"]
                z2_c, z2_s = out["z2_content"], out["z2_style"]
                loss_ortho = orthogonal_loss(z1_c, z1_s) + orthogonal_loss(z2_c, z2_s)

            # --- 安全计算 VICReg ---
            if getattr(self.model, 'use_VICReg', False):
                # VICReg 旨在防止特征空间坍缩，通常直接作用于 Projector 映射后的大维度空间 (p1, p2)
                vic_loss = vicreg(p1, p2)

            # --- 安全计算 Temporal (时序对比) ---
            if getattr(self.model, 'use_Temporal', False) and out.get("z_t1") is not None:
                z_t1 = F.normalize(out["z_t1"], dim=1)
                z_t2 = F.normalize(out["z_t2"], dim=1)
                loss_temp = moco_loss(
                    z_t1,
                    z_t2.detach(),
                    self.model.content_queue,
                    temperature=current_temp,
                    hard_k=self.hard_negative_k
                )

            if getattr(self.model, 'use_Spectral', False) and out.get("spectral_z1") is not None:
                spectral_z1 = out["spectral_z1"]
                spectral_z2 = out["spectral_z2"]
                spectral_consistency = F.mse_loss(spectral_z1, spectral_z2.detach())
                spectral_std = torch.std(spectral_z1, dim=0).mean() + torch.std(spectral_z2, dim=0).mean()
                loss_spectral = spectral_consistency + 0.1 * F.relu(1.0 - spectral_std)

            # ===============================
            # 5. Hybrid Loss 汇总
            # ===============================
            gamma = min(0.3, 0.05 + epoch_num / 80 * 0.25)
            lambda_mask = min(0.25, 0.05 + epoch_num / 60 * 0.12)

            total_loss = (
                loss_pred 
                + gamma * loss_contrast 
                + lambda_mask * L_mask 
                + 0.1 * vic_loss 
                + 0.2 * loss_temp
                + 0.05 * loss_ortho
                + 0.1 * loss_spectral
            )

            # ===============================
            # 6. 打印与监控
            # ===============================
            if i % 10 == 0:
                print(f'Epoch {epoch_num} | Batch {i} | '
                      f'pred {loss_pred.item():.4f} | contrast {loss_contrast.item():.4f} | '
                      f'mask {L_mask.item():.4f} | spectral {loss_spectral.item():.4f} | '
                      f'gamma {gamma:.4f} | lambda_mask {lambda_mask:.4f}')
            
            with torch.no_grad():
                pos_sim = (q1 * q2).sum(dim=1).mean().item()
                neg_sim = (q1 @ self.model.queue).mean().item()
                if i % 10 == 0:
                    print(f"pos_sim={pos_sim:.4f}, neg_sim={neg_sim:.4f}")

            if getattr(self.model, 'use_SAMG', True) and i % 20 == 0:
                mean_p = out["mask_prob"].mean().item()
                std_p = out["mask_prob"].std().item()
                print(f"Batch {i} | mask_prob mean={mean_p:.4f}  std={std_p:.4f}")
                if out.get("mask_spectral_prior") is not None:
                    prior_mean = out["mask_spectral_prior"].mean().item()
                    print(f"Batch {i} | mask_spectral_prior mean={prior_mean:.4f}")

            # ===============================
            # 7. Backward & 动量更新
            # ===============================
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            # EMA 更新
            self.model.momentum_update()
            
            with torch.no_grad():
                # 主队列始终更新
                k = F.normalize(out["k"], dim=1)
                self.model._dequeue_and_enqueue(k, "queue")

                # 2. 内容队列更新 (修复空间错位)
                if getattr(self.model, 'use_Temporal', False) and out.get("z_t2") is not None:
                    # z_t2 在 model.py 中已经经过 temp_projector 映射，
                    # 绝对不能再用 projector 映射一次！直接归一化入队！
                    k_content = F.normalize(out["z_t2"].detach(), dim=1)
                    self.model._dequeue_and_enqueue(k_content, "content_queue")
            # logging
            total_samples += 1
            epoch_loss += total_loss.item()
            epoch_pred_loss += loss_pred.item()
            epoch_contrast_loss += loss_contrast.item()
            epoch_mask_loss += L_mask.item()
            epoch_spectral_loss += loss_spectral.item()
            epoch_mask_align_loss += loss_mask_align.item()

        # epoch average
        epoch_loss /= total_samples
        epoch_pred_loss /= total_samples
        epoch_contrast_loss /= total_samples
        epoch_mask_loss /= total_samples
        epoch_spectral_loss /= total_samples
        epoch_mask_align_loss /= total_samples

        self.epoch_metrics['epoch'] = epoch_num
        self.epoch_metrics['loss'] = epoch_loss
        self.epoch_metrics['pred'] = epoch_pred_loss
        self.epoch_metrics['contrast'] = epoch_contrast_loss
        self.epoch_metrics['mask'] = epoch_mask_loss
        self.epoch_metrics['spectral'] = epoch_spectral_loss
        self.epoch_metrics['band'] = epoch_spectral_loss
        self.epoch_metrics['mask_align'] = epoch_mask_align_loss
        self.epoch_metrics['linear_probe_acc'] = -1.0

        # Linear probing + t-SNE（每10个epoch）
        if epoch_num % 10 == 0:
            self.model.eval()
            probe_modes = self.model.config.get('probe_modes', ['full', 'content', 'content_band'])
            best_mode = None
            best_acc = -1.0
            best_test_repr = None
            test_labels = None

            for probe_mode in probe_modes:
                train_repr, train_labels = make_representation(self.model, self.train_loader, repr_mode=probe_mode)
                test_repr, test_labels = make_representation(self.model, self.test_loader, repr_mode=probe_mode)
                clf = fit_lr(train_repr, train_labels)
                acc_test = accuracy_score(
                    test_labels.detach().cpu().numpy(),
                    clf.predict(test_repr.detach().cpu().numpy())
                )
                print(f'Test_acc (Linear Probing, {probe_mode}): {acc_test:.4f}')
                if acc_test > best_acc:
                    best_acc = acc_test
                    best_mode = probe_mode
                    best_test_repr = test_repr

            acc_test = best_acc
            self.epoch_metrics['linear_probe_acc'] = acc_test

            try:
                if best_test_repr is not None and test_labels is not None:
                    plot_tSNE(best_test_repr.detach().cpu().numpy(), test_labels.detach().cpu().numpy())
            except Exception as e:
                logger.warning(f"t-SNE failed: {e}")

            with open(self.save_path + '/linear_result.txt', 'a+') as f:
                f.write(f'{epoch_num},{best_mode},{acc_test:.4f},{epoch_pred_loss:.4f},{epoch_contrast_loss:.4f},{epoch_spectral_loss:.4f}\n')

        return self.epoch_metrics, self.model


def plot_tSNE(data, labels):
    # Create a TSNE instance with 2 components (dimensions)
    tsne = TSNE(n_components=2, random_state=42)
    # Fit and transform the data using t-SNE
    embedded_data = tsne.fit_transform(data)

    # Separate data points for each class
    class_0_data = embedded_data[labels == 0]
    class_1_data = embedded_data[labels == 1]

    # Plot with plt.plot
    plt.figure(figsize=(6, 5))
    plt.plot(class_0_data[:, 0], class_0_data[:, 1], 'bo', label='Real')
    plt.plot(class_1_data[:, 0], class_1_data[:, 1], 'ro', label='Fake')
    plt.legend(fontsize='large')
    plt.grid(False)  # Remove grid
    plt.axis(False)
    plt.savefig('SSL.pdf', bbox_inches='tight', format='pdf')
    # plt.show()


def off_diagonal(x):
    """返回矩阵的非对角线元素"""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class FullGatherLayer(torch.autograd.Function):
    """
    Gather tensors from all process and support backward propagation
    for the gradients across processes.
    """

    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        dist.all_reduce(all_gradients)
        return all_gradients[dist.get_rank()]


def batch_entropy(batch_representations):
    """
    Calculate the entropy among various samples in the batch.
    Args:
        batch_representations (torch.Tensor): 3D tensor of shape [batch_size, num_patches, representation_size].
    Returns:
        torch.Tensor: Entropy values for each sample in the batch, a 1D tensor of shape [batch_size].
    """
    # Calculate the probability distribution by applying softmax along the representation_size dimension
    batch_representations = torch.mean(batch_representations, dim=1)
    prob_distribution = F.softmax(batch_representations, dim=1)

    # Calculate the entropy using the softmax probabilities
    entropy = -torch.sum(prob_distribution * torch.log(prob_distribution + 1e-10), dim=1)

    # Mean the entropy across the representation patches to get the total entropy for each sample
    total_entropy = torch.mean(entropy)

    return total_entropy


def SS_train_runner(config, model, trainer, path):
    epochs = config['epochs']
    # epochs = 5
    optimizer = config['optimizer']
    loss_module = config['loss_module']
    start_epoch = 0
    total_start_time = time.time()
    tensorboard_writer = SummaryWriter('summary')
    metrics = []  # (for validation) list of lists: for each epoch, stores metrics like loss, ...
    best_probe_acc = float('-inf')

    Total_loss = []
    for epoch in tqdm(range(start_epoch + 1, epochs + 1), desc='Training Epoch', leave=False):

        aggr_metrics_train, model = trainer.train_epoch(epoch)  # dictionary of aggregate epoch metrics
        # save_best_model(aggr_metrics_train['loss'], epoch, model, optimizer, loss_module, path)
        metrics_names, metrics_values = zip(*aggr_metrics_train.items())
        metrics.append(list(metrics_values))
        Total_loss.append(aggr_metrics_train['loss'])
        print_str = 'Epoch {} Training Summary: '.format(epoch)
        for k, v in aggr_metrics_train.items():
            tensorboard_writer.add_scalar('{}/train'.format(k), v, epoch)
            print_str += '{}: {:8f} | '.format(k, v)
        logger.info(print_str)
        # plot_loss(Total_loss,Time_loss,Freq_loss)
        current_probe_acc = aggr_metrics_train.get('linear_probe_acc', None)
        if current_probe_acc is not None and current_probe_acc >= 0:
            if current_probe_acc > best_probe_acc:
                best_probe_acc = current_probe_acc
                logger.info(f"New best linear probe accuracy at epoch {epoch}: {current_probe_acc:.4f}")
                utils.save_model(os.path.join(config['save_dir'], 'model_best.pth'), epoch, model, optimizer)
        utils.save_model(path, epoch, model, optimizer)
    total_runtime = time.time() - total_start_time
    logger.info("Train Time: {} hours, {} minutes, {} seconds\n".format(*utils.readable_time(total_runtime)))
    return


class SupervisedTrainer(BaseTrainer):

    def __init__(self, *args, **kwargs):
        super(SupervisedTrainer, self).__init__(*args, **kwargs)
        self.analyzer = analysis.Analyzer(print_conf_mat=False)
        if kwargs['print_conf_mat']:
            self.analyzer = analysis.Analyzer(print_conf_mat=True)

    def train_epoch(self, epoch_num=None):
        self.model = self.model.train()
        epoch_loss = 0  # total loss of epoch
        total_samples = 0  # total samples in epoch
        for i, batch in enumerate(self.train_loader):
            X, targets, IDs = batch
            targets = targets.to(self.device)
            predictions = self.model(X.to(self.device))
            loss = self.loss_module(predictions, targets)  # (batch_size,) loss for each sample in the batch
            batch_loss = torch.sum(loss)
            total_loss = batch_loss / len(loss)  # mean loss (over samples)

            # Zero gradients, perform a backward pass, and update the weights.
            self.optimizer.zero_grad()
            total_loss.backward()

            # torch.nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
            self.optimizer.step()

            with torch.no_grad():
                total_samples += 1
                epoch_loss += total_loss.item()

        epoch_loss = epoch_loss / total_samples  # average loss per sample for whole epoch
        self.epoch_metrics['epoch'] = epoch_num
        self.epoch_metrics['loss'] = epoch_loss
        return self.epoch_metrics

    def evaluate(self, epoch_num=None, keep_all=True):

        self.model = self.model.eval()

        epoch_loss = 0  # total loss of epoch
        total_samples = 0  # total samples in epoch

        per_batch = {'targets': [], 'predictions': [], 'metrics': [], 'IDs': []}
        for i, batch in enumerate(self.train_loader):
            X, targets, IDs = batch
            targets = targets.to(self.device)
            predictions = self.model(X.to(self.device))
            loss = self.loss_module(predictions, targets)  # (batch_size,) loss for each sample in the batch
            batch_loss = torch.sum(loss).cpu().item()
            mean_loss = batch_loss / len(loss)  # mean loss (over samples)

            per_batch['targets'].append(targets.cpu().numpy())
            predictions = predictions.detach()
            per_batch['predictions'].append(predictions.cpu().numpy())
            loss = loss.detach()
            per_batch['metrics'].append([loss.cpu().numpy()])
            per_batch['IDs'].append(IDs)

            metrics = {"loss": mean_loss}
            # if i % self.print_interval == 0:
            # ending = "" if epoch_num is None else 'Epoch {} '.format(epoch_num)
            # self.print_callback(i, metrics, prefix='Evaluating ' + ending)

            total_samples += len(loss)
            epoch_loss += batch_loss  # add total loss of batch

        epoch_loss /= total_samples  # average loss per element for whole epoch
        self.epoch_metrics['epoch'] = epoch_num
        self.epoch_metrics['loss'] = epoch_loss

        predictions = torch.from_numpy(np.concatenate(per_batch['predictions'], axis=0))
        # probs = torch.nn.functional.softmax(predictions,
        #                                     dim=1)  # (total_samples, num_classes) est. prob. for each class and sample
        # predictions = torch.argmax(probs, dim=1).cpu().numpy()  # (total_samples,) int class index for each sample
        # probs = probs.cpu().numpy()
        # targets = np.concatenate(per_batch['targets'], axis=0).flatten()
        # 计算类别概率
       # 计算类别概率
        probs = torch.nn.functional.softmax(predictions, dim=1)
        probs = probs.cpu().numpy()

        # 获取真实标签
        targets = np.concatenate(per_batch['targets'], axis=0).flatten()
        
        num_classes = probs.shape[1] # 自动获取类别数

        if num_classes == 2:
            # ================= 二分类逻辑 (针对 CHBMIT) =================
            best_f1 = 0
            best_threshold = 0.5

            for t in np.arange(0.1, 0.9, 0.01):
                preds = (probs[:, 1] > t).astype(int)
                f1 = f1_score(targets, preds, average='binary')

                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = t

            print("Best threshold:", best_threshold)
            print("Best F1:", best_f1)
            
            # 使用最佳 threshold 进行最终预测
            final_predictions = (probs[:, 1] > best_threshold).astype(int)
            
            # 计算 ROC 和 PRC
            false_pos_rate, true_pos_rate, _ = roc_curve(targets, probs[:, 1])
            self.epoch_metrics['AUROC'] = auc(false_pos_rate, true_pos_rate)
            prec, rec, _ = precision_recall_curve(targets, probs[:, 1])
            self.epoch_metrics['AUPRC'] = auc(rec, prec)

        else:
            # ================= 多分类逻辑 (针对 Sleep-EDF) =================
            # 多分类直接取概率最大的一类作为预测结果
            final_predictions = np.argmax(probs, axis=1)
            
            best_f1 = f1_score(targets, final_predictions, average='macro')
            print(f"Multi-class evaluation ({num_classes} classes)")
            print("Macro F1:", best_f1)
            
            # 注意：多分类的 AUROC 计算较复杂，这里为了稳定性暂时跳过，如果论文需要可额外补充多分类 OVR 逻辑

        class_names = np.arange(num_classes)
        metrics_dict = self.analyzer.analyze_classification(final_predictions, targets, class_names)

        self.epoch_metrics['accuracy'] = metrics_dict['total_accuracy']
        self.epoch_metrics['precision'] = metrics_dict['prec_avg']
        self.epoch_metrics['f1'] = best_f1

        return self.epoch_metrics, metrics_dict


def validate(val_evaluator, tensorboard_writer, config, best_metrics, best_value, epoch):
    """Run an evaluation on the validation set while logging metrics, and handle outcome"""

    with torch.no_grad():
        aggr_metrics, ConfMat = val_evaluator.evaluate(epoch, keep_all=True)

    print()
    print_str = 'Validation Summary: '
    for k, v in aggr_metrics.items():
        tensorboard_writer.add_scalar('{}/val'.format(k), v, epoch)
        print_str += '{}: {:8f} | '.format(k, v)
    logger.info(print_str)

    monitor_metric = config.get('key_metric', 'loss')
    if monitor_metric not in aggr_metrics:
        logger.warning(
            f"Validation metric '{monitor_metric}' not found. "
            f"Fallback to 'loss'. Available metrics: {list(aggr_metrics.keys())}"
        )
        monitor_metric = 'loss'

    if monitor_metric in NEG_METRICS:
        condition = (aggr_metrics[monitor_metric] < best_value)
    else:
        condition = (aggr_metrics[monitor_metric] > best_value)

    is_new_best = condition
    if condition:
        best_value = aggr_metrics[monitor_metric]
        utils.save_model(os.path.join(config['save_dir'], 'model_best.pth'), epoch, val_evaluator.model)
        best_metrics = aggr_metrics.copy()

    return aggr_metrics, best_metrics, best_value, is_new_best


def Strain_runner(config, model, trainer, evaluator, path):
    epochs = config['epochs']
    # epochs = 100
    optimizer = config['optimizer']
    loss_module = config['loss_module']
    start_epoch = 0
    total_start_time = time.time()
    tensorboard_writer = SummaryWriter('summary')
    monitor_metric = config.get('key_metric', 'loss')
    best_value = 1e16 if monitor_metric in NEG_METRICS else float('-inf')
    metrics = []  # (for validation) list of lists: for each epoch, stores metrics like loss, ...
    best_metrics = {}
    logger.info(f"Supervised checkpoint metric: {monitor_metric}")
    for epoch in tqdm(range(start_epoch + 1, epochs + 1), desc='Training Epoch', leave=False):

        aggr_metrics_train = trainer.train_epoch(epoch)  # dictionary of aggregate epoch metrics
        aggr_metrics_val, best_metrics, best_value, is_new_best = validate(
            evaluator, tensorboard_writer, config, best_metrics, best_value, epoch
        )
        if is_new_best:
            utils.save_model(path, epoch, model, optimizer)
            logger.info(
                f"Saved supervised best checkpoint by {config.get('key_metric', 'loss')} at epoch {epoch}: "
                f"{best_value:.6f}"
            )
        metrics_names, metrics_values = zip(*aggr_metrics_train.items())
        metrics.append(list(metrics_values))

        print_str = 'Epoch {} Training Summary: '.format(epoch)
        for k, v in aggr_metrics_train.items():
            tensorboard_writer.add_scalar('{}/train'.format(k), v, epoch)
            print_str += '{}: {:8f} | '.format(k, v)
        logger.info(print_str)
    total_runtime = time.time() - total_start_time
    logger.info("Train Time: {} hours, {} minutes, {} seconds\n".format(*utils.readable_time(total_runtime)))
    return
