#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAE-BP 模型用于TOC预测
结合卷积自编码器与BP神经网络进行特征提取和预测
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# 设置随机种子以确保结果可重复
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

# 检查是否可用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ----------------- 数据加载与预处理 -----------------
def load_data(supervised_file, unsupervised_file):
    """
    加载监督学习数据和无监督学习数据
    
    参数:
    supervised_file: 含有标签的监督学习数据文件路径
    unsupervised_file: 无标签的无监督学习数据文件路径
    
    返回:
    X_supervised: 监督学习特征 (GR, AC, CNL, DEN)
    y_supervised: 监督学习标签 (TOC)
    X_unsupervised: 无监督学习特征
    feature_cols: 特征列名称
    """
    try:
        # 加载监督学习数据
        print(f"正在加载监督学习数据: {supervised_file}")
        supervised_data = pd.read_excel(supervised_file)
        
        # 检查文件中的列名
        print(f"监督学习数据列名: {supervised_data.columns.tolist()}")
        
        # 查找特征列和标签列
        feature_cols = []
        toc_col = None
        
        # 寻找常见的测井曲线列名
        possible_gr = ['GR', 'Gr', 'gr', 'gamma', 'GAMMA', 'GR1', 'Gamma']
        possible_ac = ['AC', 'Ac', 'ac', 'DT', 'dt', 'SONIC', 'sonic', 'DT1']
        possible_cnl = ['CNL', 'Cnl', 'cnl', 'NEUTRON', 'neutron', 'NPHI', 'nphi']
        possible_den = ['DEN', 'Den', 'den', 'DENSITY', 'density', 'RHOB', 'rhob']
        possible_toc = ['TOC', 'Toc', 'toc', 'total_organic_carbon', 'TOTAL_ORGANIC_CARBON']
        
        # 寻找伽马射线列
        gr_col = next((col for col in supervised_data.columns if col in possible_gr), None)
        if gr_col:
            feature_cols.append(gr_col)
        
        # 寻找声波时差列
        ac_col = next((col for col in supervised_data.columns if col in possible_ac), None)
        if ac_col:
            feature_cols.append(ac_col)
        
        # 寻找中子孔隙度列
        cnl_col = next((col for col in supervised_data.columns if col in possible_cnl), None)
        if cnl_col:
            feature_cols.append(cnl_col)
        
        # 寻找密度列
        den_col = next((col for col in supervised_data.columns if col in possible_den), None)
        if den_col:
            feature_cols.append(den_col)
        
        # 寻找TOC列
        toc_col = next((col for col in supervised_data.columns if col in possible_toc), None)
        
        # 如果没有找到所有需要的列，尝试使用默认列名
        if not all([gr_col, ac_col, cnl_col, den_col, toc_col]):
            print("警告: 未找到所有需要的列，将尝试使用默认列名")
            feature_cols = ['GR', 'AC', 'CNL', 'DEN']
            toc_col = 'TOC'
        
        print(f"使用的特征列: {feature_cols}")
        print(f"使用的目标列: {toc_col}")
        
        # 提取特征和标签
        X_supervised = supervised_data[feature_cols].values
        y_supervised = supervised_data[toc_col].values
        
        # 检查是否有缺失值
        if np.isnan(X_supervised).any() or np.isnan(y_supervised).any():
            print("警告: 监督学习数据中存在缺失值，将进行处理")
            # 移除包含缺失值的行
            mask = ~np.isnan(X_supervised).any(axis=1) & ~np.isnan(y_supervised)
            X_supervised = X_supervised[mask]
            y_supervised = y_supervised[mask]
            print(f"处理后的数据大小: {X_supervised.shape}")
        
        # 加载无监督学习数据
        print(f"正在加载无监督学习数据: {unsupervised_file}")
        unsupervised_data = pd.read_excel(unsupervised_file)
        print(f"无监督学习数据列名: {unsupervised_data.columns.tolist()}")
        
        # 使用相同的特征列
        try:
            X_unsupervised = unsupervised_data[feature_cols].values
        except KeyError:
            print("警告: 无监督数据中找不到相同的特征列，尝试根据位置进行匹配")
            # 如果列名不同，尝试使用前四列作为特征
            X_unsupervised = unsupervised_data.iloc[:, :4].values
        
        # 检查是否有缺失值
        if np.isnan(X_unsupervised).any():
            print("警告: 无监督学习数据中存在缺失值，将进行处理")
            # 移除包含缺失值的行
            mask = ~np.isnan(X_unsupervised).any(axis=1)
            X_unsupervised = X_unsupervised[mask]
            print(f"处理后的数据大小: {X_unsupervised.shape}")
        
        return X_supervised, y_supervised, X_unsupervised, feature_cols
    
    except Exception as e:
        print(f"加载数据时出错: {str(e)}")
        raise

def preprocess_data(X_supervised, y_supervised, X_unsupervised, test_size=0.2):
    """
    数据预处理: 标准化特征并划分训练/测试集
    
    参数:
    X_supervised: 监督学习特征
    y_supervised: 监督学习标签
    X_unsupervised: 无监督学习特征
    test_size: 测试集比例
    
    返回:
    训练集和测试集数据，以及标准化器
    """
    # 标准化特征
    scaler_X = StandardScaler()
    X_supervised_scaled = scaler_X.fit_transform(X_supervised)
    X_unsupervised_scaled = scaler_X.transform(X_unsupervised)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_supervised_scaled, y_supervised, test_size=test_size, random_state=42
    )
    
    # 标准化标签
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    return X_train, X_test, y_train_scaled, y_test_scaled, X_unsupervised_scaled, scaler_X, scaler_y

# ----------------- 卷积自编码器模型定义 -----------------
class Encoder(nn.Module):
    """
    编码器部分
    """
    def __init__(self, input_dim=4):
        super(Encoder, self).__init__()
        
        # 对输入数据进行一维卷积处理
        # 输入通道为1，因为我们将特征视为一个序列
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        
        # 批归一化层
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(32)
        self.bn3 = nn.BatchNorm1d(16)
        self.bn4 = nn.BatchNorm1d(8)
        
        # 池化层 - 使用更小的核尺寸，并添加足够的填充
        self.pool = nn.MaxPool1d(kernel_size=2, stride=1, padding=1)
        
        # Dropout层
        self.dropout = nn.Dropout(0.2)
        
        # 激活函数
        self.leaky_relu = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        # 输入形状: [batch_size, features]
        # 调整为卷积所需形状: [batch_size, 1, features]
        x = x.unsqueeze(1)  # [batch_size, 1, features]
        
        # 进行特征提取
        x = self.conv1(x)  # [batch_size, 64, features]
        x = self.bn1(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.conv2(x)  # [batch_size, 32, features]
        x = self.bn2(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.conv3(x)  # [batch_size, 16, features]
        x = self.bn3(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.conv4(x)  # [batch_size, 8, features]
        x = self.bn4(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # 返回编码后的特征
        return x

class Decoder(nn.Module):
    """
    解码器部分
    """
    def __init__(self, input_dim=4):
        super(Decoder, self).__init__()
        
        # 全连接层，用于将编码后的特征转换回原始维度
        # 首先我们将卷积特征展平，然后通过全连接层恢复成原始输入的形状
        self.fc = nn.Linear(8 * (input_dim + 4), input_dim)  # 考虑池化层影响
        
        # 激活函数
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # 展平编码器输出
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # 通过全连接层恢复原始维度
        x = self.fc(x)
        x = self.tanh(x)
        
        # 输出形状: [batch_size, input_dim]
        return x

class ConvAutoencoder(nn.Module):
    """
    完整的卷积自编码器模型
    """
    def __init__(self, input_dim=4):
        super(ConvAutoencoder, self).__init__()
        self.encoder = Encoder(input_dim)
        self.decoder = Decoder(input_dim)
        self.input_dim = input_dim
        
    def forward(self, x):
        # 编码
        encoded = self.encoder(x)
        # 解码
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        """单独使用编码器"""
        return self.encoder(x)

# ----------------- 残差网络分支 -----------------
class ResidualBranch(nn.Module):
    """
    残差分支模型
    """
    def __init__(self, input_dim=4):
        super(ResidualBranch, self).__init__()
        
        # 卷积层 - 输入通道为1
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(16, 4, kernel_size=3, padding=1)
        
        # 全连接层输出
        self.fc = nn.Linear(4 * input_dim, 1)  # 考虑卷积后的特征数量
        
    def forward(self, x):
        # 输入形状调整: [batch_size, features] -> [batch_size, 1, features]
        x = x.unsqueeze(1)  # [batch_size, 1, features]
        
        # 卷积处理
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # 形状调整用于全连接层
        x = x.view(x.size(0), -1)
        
        # 输出预测
        x = self.fc(x)
        
        return x

# ----------------- BP神经网络预测器 -----------------
class BPNN(nn.Module):
    """
    BP神经网络预测器
    """
    def __init__(self, encoded_features, input_dim=4):
        super(BPNN, self).__init__()
        
        # 计算编码后的特征维度
        # 编码器的输出形状是 [batch_size, 8, features-n]
        # 其中n是由于池化操作导致的特征降维
        self.encoded_dim = encoded_features
        
        # 全连接层
        self.fc1 = nn.Linear(self.encoded_dim, 32)
        self.fc2 = nn.Linear(32, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, 1)  # 输出层
        
        # 批归一化层
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(32)
        
        # Dropout层
        self.dropout = nn.Dropout(0.2)
        
        # 激活函数
        self.leaky_relu = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        # 输入是编码器输出的特征
        # 需要先将特征展平
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)
        
        x = self.fc4(x)
        x = self.bn4(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)
        
        x = self.fc5(x)
        
        return x

# ----------------- 完整的CAE-BPNN模型 -----------------
class CAE_BPNN(nn.Module):
    """
    完整的CAE-BPNN模型，组合了自编码器的编码部分、BP神经网络和残差分支
    """
    def __init__(self, input_dim=4):
        super(CAE_BPNN, self).__init__()
        
        # 编码器
        self.encoder = Encoder(input_dim)
        
        # 计算编码后的特征维度
        # 由于有4个池化层，每层使用padding=1，核大小=2，步长=1
        # 特征长度会稍微增加，这里先预估一个值，后续动态调整
        feature_size = input_dim + 4  # 每个池化层可能增加1个单位
        self.encoded_dim = 8 * feature_size  # 8是最后一层卷积的通道数
        
        # BP神经网络预测器
        self.bpnn = BPNN(self.encoded_dim, input_dim)
        
        # 残差分支
        self.residual_branch = ResidualBranch(input_dim)
        
    def forward(self, x):
        # 通过编码器
        encoded_features = self.encoder(x)
        
        # BP网络预测（主输出）
        main_output = self.bpnn(encoded_features)
        
        # 残差分支预测
        res_output = self.residual_branch(x)
        
        # 总预测 = 主输出 + 残差输出
        total_output = main_output + res_output
        
        return total_output, main_output, res_output

# ----------------- 数据增强 -----------------
def data_augmentation(X, noise_level=0.1, mask_prob=0.1):
    """
    对训练数据进行增强
    
    参数:
    X: 输入特征
    noise_level: 添加的噪声水平
    mask_prob: 特征掩码的概率
    
    返回:
    增强后的数据
    """
    # 复制原始数据
    X_aug = X.copy()
    
    # 添加随机噪声
    noise = np.random.normal(0, noise_level, X.shape)
    X_aug += noise
    
    # 特征掩码（随机将某些特征置为0）
    mask = np.random.rand(*X.shape) < mask_prob
    X_aug[mask] = 0
    
    # 特征扰动（随机交换特征）
    for i in range(len(X_aug)):
        if np.random.rand() < 0.2:  # 20%概率进行特征扰动
            idx = np.random.choice(X.shape[1], 2, replace=False)
            X_aug[i, idx[0]], X_aug[i, idx[1]] = X_aug[i, idx[1]], X_aug[i, idx[0]]
    
    return X_aug

# ----------------- 训练函数 -----------------
def train_autoencoder(model, X_unsupervised, batch_size=32, epochs=100, learning_rate=0.001):
    """
    训练自编码器模型
    
    参数:
    model: 自编码器模型
    X_unsupervised: 无监督数据
    batch_size: 批大小
    epochs: 训练轮数
    learning_rate: 学习率
    
    返回:
    训练好的自编码器模型
    """
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    
    # 准备数据加载器
    X_tensor = torch.FloatTensor(X_unsupervised).to(device)
    dataset = TensorDataset(X_tensor, X_tensor)  # 输入和目标相同
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 训练循环
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in data_loader:
            # 前向传播
            outputs = model(batch_x)
            
            # 计算损失
            loss = criterion(outputs, batch_x)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        # 更新学习率
        scheduler.step()
        
        # 打印训练进度
        if (epoch + 1) % 10 == 0:
            print(f'自编码器 - 轮次 {epoch+1}/{epochs}, 损失: {total_loss/len(data_loader):.6f}')
    
    return model

def train_cae_bpnn(model, X_train, y_train, X_test, y_test, batch_size=32, epochs=200, 
                   learning_rate=0.001, patience=30, n_splits=5):
    """
    训练CAE-BPNN模型，使用K折交叉验证
    
    参数:
    model: CAE-BPNN模型
    X_train, y_train: 训练数据和标签
    X_test, y_test: 测试数据和标签
    batch_size: 批大小
    epochs: 训练轮数
    learning_rate: 学习率
    patience: 早停耐心值
    n_splits: 交叉验证折数
    
    返回:
    训练好的模型和验证结果
    """
    model.to(device)
    criterion = nn.MSELoss()
    best_val_loss = float('inf')
    best_model = None
    early_stop_counter = 0
    
    # 准备K折交叉验证
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"训练第 {fold+1} 折...")
        
        # 分割训练集和验证集
        X_train_fold = X_train[train_idx]
        y_train_fold = y_train[train_idx]
        X_val_fold = X_train[val_idx]
        y_val_fold = y_train[val_idx]
        
        # 数据增强
        X_train_aug = data_augmentation(X_train_fold)
        X_train_combined = np.vstack([X_train_fold, X_train_aug])
        y_train_combined = np.concatenate([y_train_fold, y_train_fold])
        
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train_combined).to(device)
        y_train_tensor = torch.FloatTensor(y_train_combined).reshape(-1, 1).to(device)
        X_val_tensor = torch.FloatTensor(X_val_fold).to(device)
        y_val_tensor = torch.FloatTensor(y_val_fold).reshape(-1, 1).to(device)
        
        # 准备数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 初始化优化器和学习率调度器
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # 训练循环
        model.train()
        early_stop_counter = 0
        fold_best_val_loss = float('inf')
        
        for epoch in range(epochs):
            total_train_loss = 0
            
            for batch_x, batch_y in train_loader:
                # 前向传播
                total_output, main_output, res_output = model(batch_x)
                
                # 计算损失
                loss = criterion(total_output, batch_y)
                
                # 反向传播和优化
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_train_loss += loss.item()
            
            # 验证
            model.eval()
            with torch.no_grad():
                total_output, _, _ = model(X_val_tensor)
                val_loss = criterion(total_output, y_val_tensor).item()
            model.train()
            
            # 更新学习率
            scheduler.step()
            
            # 早停检查
            if val_loss < fold_best_val_loss:
                fold_best_val_loss = val_loss
                early_stop_counter = 0
            else:
                early_stop_counter += 1
            
            if early_stop_counter >= patience:
                print(f"早停在轮次 {epoch+1}")
                break
            
            # 打印训练进度
            if (epoch + 1) % 10 == 0:
                print(f'轮次 {epoch+1}/{epochs}, 训练损失: {total_train_loss/len(train_loader):.6f}, '
                      f'验证损失: {val_loss:.6f}')
        
        # 在验证集上评估
        model.eval()
        with torch.no_grad():
            total_val_output, _, _ = model(X_val_tensor)
            val_predictions = total_val_output.cpu().numpy()
            val_r2 = r2_score(y_val_fold, val_predictions)
            val_rmse = np.sqrt(mean_squared_error(y_val_fold, val_predictions))
        
        # 保存此折的结果
        fold_results.append({
            'fold': fold + 1,
            'val_loss': fold_best_val_loss,
            'val_r2': val_r2,
            'val_rmse': val_rmse
        })
        
        # 检查是否是全局最佳模型
        if fold_best_val_loss < best_val_loss:
            best_val_loss = fold_best_val_loss
            best_model = model.state_dict().copy()
    
    # 加载最佳模型
    if best_model is not None:
        model.load_state_dict(best_model)
    
    # 在测试集上进行最终评估
    model.eval()
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1).to(device)
    
    with torch.no_grad():
        total_test_output, _, _ = model(X_test_tensor)
        test_predictions = total_test_output.cpu().numpy()
        test_r2 = r2_score(y_test, test_predictions)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    
    print(f"测试集 R² 分数: {test_r2:.4f}")
    print(f"测试集 RMSE: {test_rmse:.4f}")
    
    return model, fold_results, test_predictions, test_r2, test_rmse

# ----------------- 结果可视化和保存 -----------------
def visualize_results(y_true, y_pred, title='TOC预测结果', save_path=None):
    """
    可视化预测结果
    
    参数:
    y_true: 真实值
    y_pred: 预测值
    title: 图表标题
    save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    
    # 添加对角线（理想预测线）
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel('实际TOC')
    plt.ylabel('预测TOC')
    plt.title(title)
    
    # 添加R²信息
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    plt.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.4f}', 
             transform=plt.gca().transAxes, fontsize=12, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    
    plt.grid(True, linestyle='--', alpha=0.7)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def save_results_to_excel(y_true, y_pred, scaler_y, file_path):
    """
    将预测结果保存到Excel文件
    
    参数:
    y_true: 缩放后的真实值
    y_pred: 缩放后的预测值
    scaler_y: 用于反向转换的标准化器
    file_path: 保存路径
    """
    # 反向转换标准化的值
    y_true_original = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()
    y_pred_original = scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    
    # 创建DataFrame
    results_df = pd.DataFrame({
        'TOC_真实值': y_true_original,
        'TOC_预测值': y_pred_original,
        '绝对误差': np.abs(y_true_original - y_pred_original),
        '相对误差(%)': np.abs((y_true_original - y_pred_original) / y_true_original) * 100
    })
    
    # 计算评价指标
    r2 = r2_score(y_true_original, y_pred_original)
    rmse = np.sqrt(mean_squared_error(y_true_original, y_pred_original))
    
    # 添加评价指标到DataFrame
    metrics_df = pd.DataFrame({
        '指标': ['R²', 'RMSE'],
        '值': [r2, rmse]
    })
    
    # 保存到Excel
    with pd.ExcelWriter(file_path) as writer:
        results_df.to_excel(writer, sheet_name='预测结果', index=False)
        metrics_df.to_excel(writer, sheet_name='评价指标', index=False)
    
    print(f"结果已保存到 {file_path}")

# ----------------- 主函数 -----------------
def main():
    # 设置输出文件夹
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    
    # 文件路径
    supervised_file = 'data/玛页1井筛除.xlsx'
    unsupervised_file = 'data/无监督数据.xlsx'
    
    # 加载数据
    print("加载数据...")
    X_supervised, y_supervised, X_unsupervised, feature_cols = load_data(supervised_file, unsupervised_file)
    
    # 数据预处理
    print("数据预处理...")
    X_train, X_test, y_train, y_test, X_unsupervised_scaled, scaler_X, scaler_y = preprocess_data(
        X_supervised, y_supervised, X_unsupervised
    )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    print(f"无监督数据大小: {len(X_unsupervised_scaled)}")
    
    # 训练自编码器
    print("训练卷积自编码器...")
    autoencoder = ConvAutoencoder(input_dim=X_supervised.shape[1])
    autoencoder = train_autoencoder(autoencoder, X_unsupervised_scaled, batch_size=32, epochs=100)
    
    # 保存自编码器模型
    torch.save(autoencoder.state_dict(), os.path.join(output_dir, 'autoencoder_model.pth'))
    
    # 构建和训练CAE-BPNN模型
    print("训练CAE-BPNN模型...")
    cae_bpnn_model = CAE_BPNN(input_dim=X_supervised.shape[1])
    # 从预训练的自编码器加载编码器权重
    encoder_dict = autoencoder.encoder.state_dict()
    model_dict = cae_bpnn_model.encoder.state_dict()
    model_dict.update(encoder_dict)
    cae_bpnn_model.encoder.load_state_dict(model_dict)
    
    # 重新计算BPNN
    feature_size = X_supervised.shape[1] + 4  # 考虑池化层的影响
    encoded_dim = 8 * feature_size  # 8是最后一层卷积的通道数
    print(f"预计编码维度: {encoded_dim}")
    cae_bpnn_model.encoded_dim = encoded_dim
    cae_bpnn_model.bpnn = BPNN(cae_bpnn_model.encoded_dim, X_supervised.shape[1]).to(device)
    
    # 训练模型（使用K折交叉验证）
    model, fold_results, test_predictions, test_r2, test_rmse = train_cae_bpnn(
        cae_bpnn_model, X_train, y_train, X_test, y_test, batch_size=32, epochs=200, patience=30
    )
    
    # 保存模型
    torch.save(model.state_dict(), os.path.join(output_dir, 'cae_bpnn_model.pth'))
    
    # 反向转换预测值和真实值
    y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_original = scaler_y.inverse_transform(test_predictions.reshape(-1, 1)).flatten()
    
    # 可视化结果
    visualize_results(y_test_original, y_pred_original, 
                      title='CAE-BPNN TOC预测结果', 
                      save_path=os.path.join(output_dir, 'cae_bpnn_prediction.png'))
    
    # 保存结果到Excel
    save_results_to_excel(y_test, test_predictions.flatten(), scaler_y, 
                          os.path.join(output_dir, 'CAE-BP（MY2）_results.xlsx'))
    
    print("模型训练和评估完成！")
    print(f"测试集 R² 分数: {test_r2:.4f}")
    print(f"测试集 RMSE: {test_rmse:.4f}")
    
    return model, scaler_X, scaler_y, feature_cols

if __name__ == "__main__":
    main()
