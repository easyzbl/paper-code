#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用训练好的CAE-BP模型进行TOC预测
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# 导入模型定义
from ae_bp_toc_prediction import CAE_BPNN, load_data

def load_trained_model(model_path, input_dim=4):
    """
    加载训练好的模型
    
    参数:
    model_path: 模型文件路径
    input_dim: 输入特征维度
    
    返回:
    加载的模型
    """
    # 创建模型实例
    model = CAE_BPNN(input_dim=input_dim)
    
    # 加载保存的参数
    model.load_state_dict(torch.load(model_path))
    
    # 设置为评估模式
    model.eval()
    
    return model

def prepare_data(file_path, feature_cols, scaler=None):
    """
    准备预测数据
    
    参数:
    file_path: 数据文件路径
    feature_cols: 特征列名称
    scaler: 标准化器（如果已有）
    
    返回:
    处理后的数据和标准化器
    """
    # 加载数据
    data = pd.read_excel(file_path)
    
    # 尝试获取特征
    try:
        X = data[feature_cols].values
    except KeyError:
        print(f"警告: 数据文件中找不到特定的特征列 {feature_cols}")
        print(f"可用的列: {data.columns.tolist()}")
        # 尝试使用前几列作为特征
        X = data.iloc[:, :len(feature_cols)].values
        print(f"使用前 {len(feature_cols)} 列作为特征")
    
    # 标准化特征
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    
    return X_scaled, scaler

def predict_toc(model, X, device='cpu'):
    """
    使用模型预测TOC
    
    参数:
    model: 训练好的模型
    X: 输入特征
    device: 计算设备
    
    返回:
    预测的TOC值
    """
    # 转换为张量
    X_tensor = torch.FloatTensor(X).to(device)
    
    # 预测
    with torch.no_grad():
        total_output, _, _ = model(X_tensor)
        predictions = total_output.cpu().numpy()
    
    return predictions

def main():
    # 设置参数
    model_path = 'output/cae_bpnn_model.pth'
    training_data_path = 'data/玛页1井筛除.xlsx'
    unsupervised_data_path = 'data/无监督数据.xlsx'
    prediction_data_path = input("请输入要进行预测的数据文件路径: ")
    output_file = input("请输入保存结果的文件名: ")
    
    # 加载训练数据以获取特征列和标准化器
    X_train, y_train, _, feature_cols = load_data(training_data_path, unsupervised_data_path)
    print(f"使用特征列: {feature_cols}")
    
    # 创建标准化器
    scaler_X = StandardScaler()
    scaler_X.fit(X_train)
    
    scaler_y = StandardScaler()
    scaler_y.fit(y_train.reshape(-1, 1))
    
    # 加载模型
    model = load_trained_model(model_path, input_dim=len(feature_cols))
    print(f"模型已加载: {model_path}")
    
    # 准备预测数据
    X_pred, _ = prepare_data(prediction_data_path, feature_cols, scaler_X)
    
    # 进行预测
    predictions = predict_toc(model, X_pred)
    
    # 反标准化预测结果
    predictions_original = scaler_y.inverse_transform(predictions)
    
    # 将预测结果添加到原始数据中
    pred_data = pd.read_excel(prediction_data_path)
    pred_data['TOC预测值'] = predictions_original
    
    # 保存结果
    output_path = f"output/{output_file}"
    pred_data.to_excel(output_path, index=False)
    print(f"预测结果已保存到: {output_path}")
    
    # 如果原始数据中有TOC列，计算评价指标
    toc_cols = ['TOC', 'Toc', 'toc', 'total_organic_carbon', 'TOTAL_ORGANIC_CARBON']
    actual_toc_col = None
    
    for col in toc_cols:
        if col in pred_data.columns:
            actual_toc_col = col
            break
    
    if actual_toc_col:
        y_true = pred_data[actual_toc_col].values
        y_pred = predictions_original.flatten()
        
        # 排除缺失值
        mask = ~np.isnan(y_true)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) > 0:
            r2 = r2_score(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            
            print(f"评价指标:")
            print(f"R² 分数: {r2:.4f}")
            print(f"RMSE: {rmse:.4f}")
            
            # 可视化结果
            plt.figure(figsize=(10, 6))
            plt.scatter(y_true, y_pred, alpha=0.7)
            
            # 添加对角线
            min_val = min(np.min(y_true), np.min(y_pred))
            max_val = max(np.max(y_true), np.max(y_pred))
            plt.plot([min_val, max_val], [min_val, max_val], 'r--')
            
            plt.xlabel('实际TOC')
            plt.ylabel('预测TOC')
            plt.title('TOC预测结果')
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.4f}', 
                     transform=plt.gca().transAxes, fontsize=12, 
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
            
            # 保存图像
            plt.savefig(f"output/{os.path.splitext(output_file)[0]}_scatter.png", dpi=300, bbox_inches='tight')
            plt.show()

if __name__ == "__main__":
    main()
