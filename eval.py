import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, train_test_split


def fit_svm(features, y, MAX_SAMPLES=10000):
    nb_classes = np.unique(y, return_counts=True)[1].shape[0]
    train_size = features.shape[0]

    svm = SVC(C=np.inf, gamma='scale')
    if train_size // nb_classes < 5 or train_size < 50:
        return svm.fit(features, y)
    else:
        grid_search = GridSearchCV(
            svm, {
                'C': [
                    0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000,
                    np.inf
                ],
                'kernel': ['rbf'],
                'degree': [3],
                'gamma': ['scale'],
                'coef0': [0],
                'shrinking': [True],
                'probability': [False],
                'tol': [0.001],
                'cache_size': [200],
                'class_weight': [None],
                'verbose': [False],
                'max_iter': [10000000],
                'decision_function_shape': ['ovr'],
                'random_state': [None]
            },
            cv=5, n_jobs=5
        )
        # If the training set is too large, subsample MAX_SAMPLES examples
        if train_size > MAX_SAMPLES:
            split = train_test_split(
                features, y,
                train_size=MAX_SAMPLES, random_state=0, stratify=y
            )
            features = split[0]
            y = split[2]

        grid_search.fit(features, y)
        return grid_search.best_estimator_


def fit_lr(features, y, MAX_SAMPLES=100000):
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    # If the training set is too large, subsample MAX_SAMPLES examples
    if features.shape[0] > MAX_SAMPLES:
        split = train_test_split(
            features, y,
            train_size=MAX_SAMPLES, random_state=0, stratify=y
        )
        features = split[0]
        y = split[2]

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            random_state=3407,
            max_iter=1000000,
            multi_class='ovr'
        )
    )
    pipe.fit(features, y)
    return pipe


def fit_knn(features, y):
    pipe = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=1)
    )
    pipe.fit(features, y)
    return pipe


def fit_ridge(train_features, train_y, valid_features, valid_y, MAX_SAMPLES=100000):
    # If the training set is too large, subsample MAX_SAMPLES examples
    if train_features.shape[0] > MAX_SAMPLES:
        split = train_test_split(
            train_features, train_y,
            train_size=MAX_SAMPLES, random_state=0
        )
        train_features = split[0]
        train_y = split[2]
    if valid_features.shape[0] > MAX_SAMPLES:
        split = train_test_split(
            valid_features, valid_y,
            train_size=MAX_SAMPLES, random_state=0
        )
        valid_features = split[0]
        valid_y = split[2]

    alphas = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    valid_results = []
    for alpha in alphas:
        lr = Ridge(alpha=alpha).fit(train_features, train_y)
        valid_pred = lr.predict(valid_features)
        score = np.sqrt(((valid_pred - valid_y) ** 2).mean()) + np.abs(valid_pred - valid_y).mean()
        valid_results.append(score)
    best_alpha = alphas[np.argmin(valid_results)]

    lr = Ridge(alpha=best_alpha)
    lr.fit(train_features, train_y)
    return lr


def make_representation(model, loader, repr_mode='full'):
    """
    提取自监督训练好的 Encoder 输出的干净表征 z。
    适用于 Linear probing 或 t-SNE。
    """
    model.eval()
    out = []
    labels = []
    
    with torch.no_grad():
        for batch in loader:
            # 处理 batch 格式
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                data, label = batch[0], batch[1]
            else:
                data = batch
                label = None
            
            # 转为张量并送入设备
            if not isinstance(data, torch.Tensor):
                data = torch.tensor(data)
            data = data.float().to(model.device)
            
            if label is not None:
                if not isinstance(label, torch.Tensor):
                    label = torch.tensor(label)
                label = label.to(model.device)
            
            # 🔥 核心修改：用 linear_prob 提取干净表征
            if hasattr(model, 'linear_prob'):
                z = model.linear_prob(data, mode=repr_mode)
            else:
                # 兼容其他模型
                z = model(data)
            
            # 保证输出是 2D [batch, features]
            if z.dim() == 1:
                z = z.unsqueeze(0)
            elif z.dim() > 2:
                z = z.view(z.size(0), -1)
            
            out.append(z.cpu())
            if label is not None:
                labels.append(label.cpu())
    
    # 拼接所有 batch
    if len(out) > 0:
        out = torch.cat(out, dim=0)
    else:
        out = torch.tensor([])

    if len(labels) > 0:
        labels = torch.cat(labels, dim=0)
    else:
        labels = torch.tensor([])

    return out, labels
