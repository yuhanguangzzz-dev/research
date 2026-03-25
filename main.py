import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import mean_squared_error
from multiprocessing import Pool
import matplotlib.pyplot as plt

# 导入自定义模块
from parametric_models import BSModel, AHBSModel, HestonModel, CWModel, QuantLibHestonModel
from nn_models import PyramidNN
from two_step import MachineCorrectionEngine
from data_processor import DataProcessor


def calculate_ivrmse(y_true, y_pred):
    """计算隐含波动率均方根误差 (IVRMSE) %"""
    return np.sqrt(mean_squared_error(y_true, y_pred)) * 100


def evaluate_core(train_df, test_df, train_date, test_date):
    """
    核心评估逻辑：包含参数模型拟合 (Step 1) 和 神经网络修正 (Step 2)
    """
    torch.set_num_threads(1)  # 并行时限制单进程线程，防止CPU过载
    results = []

    # 基础样本量过滤，确保校准稳定性
    if len(train_df) < 20 or len(test_df) < 5:
        return results

    # 定义论文中的四种基准模型
    parametric_models = {
        "BS": BSModel,
        "AHBS": AHBSModel,
        "Heston": QuantLibHestonModel,  # 使用优化后的 QuantLib 版本
        "CW": CWModel
    }
    # 论文中的五种金字塔架构
    nn_architectures = ["NN1", "NN2", "NN3", "NN4", "NN5"]

    for p_name, p_class in parametric_models.items():
        p_model = p_class()
        model_type = type(p_model).__name__

        # --- Step 1: 拟合参数模型并计算基准误差 (NoNN) ---
        if model_type == 'QuantLibHestonModel':
            # Heston 校准需要额外的 S, r, q 和日期信息
            p_model.fit(train_df['m'].values, train_df['tau'].values, train_df['iv'].values,
                        S=train_df['S'].iloc[0], r=train_df['r'].iloc[0], q=train_df['q'].iloc[0], date_str=train_date)
            iv_fitted_test = p_model.predict(test_df['m'].values, test_df['tau'].values,
                                             S=test_df['S'].iloc[0], r=test_df['r'].iloc[0], q=test_df['q'].iloc[0],
                                             date_str=test_date)
            iv_fitted_train = p_model.predict(train_df['m'].values, train_df['tau'].values,
                                              S=train_df['S'].iloc[0], r=train_df['r'].iloc[0],
                                              q=train_df['q'].iloc[0], date_str=train_date)
        else:
            # BS, AHBS, CW 模型的标准拟合
            p_model.fit(train_df['m'].values, train_df['tau'].values, train_df['iv'].values)
            iv_fitted_test = p_model.predict(test_df['m'].values, test_df['tau'].values)
            iv_fitted_train = p_model.predict(train_df['m'].values, train_df['tau'].values)

        # 记录不加修正的原始模型误差
        error_no_nn = calculate_ivrmse(test_df['iv'].values, iv_fitted_test)
        results.append({"Model": p_name, "NN": "NoNN", "IVRMSE": error_no_nn})

        # --- Step 2: 训练神经网络修正残差 ---
        # 计算训练集的定价误差（残差）作为 NN 的目标
        epsilon_train = train_df['iv'].values - iv_fitted_train

        for nn_name in nn_architectures:
            nn_model = PyramidNN(arch_type=nn_name)
            # 使用 MachineCorrectionEngine 处理标准化和缩放
            engine = MachineCorrectionEngine(p_model, nn_model)
            engine.train_step(train_df, epsilon_p=epsilon_train)

            # 预测修正后的隐含波动率
            y_pred_final = engine.predict(test_df, date_str=test_date)
            error_nn = calculate_ivrmse(test_df['iv'], y_pred_final)
            results.append({"Model": p_name, "NN": nn_name, "IVRMSE": error_nn})

    return results


def process_panel_a(task_data):
    """处理 Panel A: 同日内插 (训练/测试 = 60/40)"""
    date, daily_df = task_data
    train_df, test_df = DataProcessor.split_same_day(daily_df)
    return evaluate_core(train_df, test_df, str(date), str(date))


def process_panel_h(task_data):
    """处理 Panel B/C/D: 跨日外推 (用今日预测未来)"""
    date_train, train_df, date_test, test_df = task_data
    return evaluate_core(train_df, test_df, str(date_train), str(date_test))


def print_panel(results_list, panel_name):
    """格式化输出结果表格，对标 Table 2 格式"""
    df_res = pd.DataFrame(results_list)
    if df_res.empty: return

    summary = df_res.groupby(['Model', 'NN'])['IVRMSE'].mean().unstack(level='NN')
    model_order = ["BS", "AHBS", "Heston", "CW"]
    nn_order = ["NoNN", "NN1", "NN2", "NN3", "NN4", "NN5"]
    summary = summary.reindex(index=model_order, columns=nn_order)

    print(f"\n{panel_name}")
    print("=" * 70)
    print(summary.round(2))
    print("=" * 70)


def run_replication():
    # 1. 数据预处理
    try:
        raw_df = pd.read_csv("Option.csv")
    except FileNotFoundError:
        print("Error: Option.csv not found.")
        return

    processor = DataProcessor(raw_df)
    df = processor.process()

    # 统一量纲与字段
    df['tau'] = df['calendar_maturity'] / 365.0
    df['iv'] = df['impl_volatility']
    df['S'] = df['St']
    df['r'] = df['risk_free_rate_by_forward'] / 100.0
    df['q'] = df['dividend'] / 100.0

    unique_dates = sorted(df['date'].unique())

    # 2. 构造四组实验任务
    tasks_a = [(d, df[df['date'] == d].copy()) for d in unique_dates]
    tasks_b, tasks_c, tasks_d = [], [], []

    for i in range(len(unique_dates)):
        date_t = unique_dates[i]
        df_t = df[df['date'] == date_t].copy()

        # Panel B: 1-day ahead
        if i + 1 < len(unique_dates):
            tasks_b.append((date_t, df_t, unique_dates[i + 1], df[df['date'] == unique_dates[i + 1]].copy()))
        # Panel C: 5-day ahead
        if i + 5 < len(unique_dates):
            tasks_c.append((date_t, df_t, unique_dates[i + 5], df[df['date'] == unique_dates[i + 5]].copy()))
        # Panel D: 21-day ahead
        if i + 21 < len(unique_dates):
            tasks_d.append((date_t, df_t, unique_dates[i + 21], df[df['date'] == unique_dates[i + 21]].copy()))

    # 3. 并行执行与汇总
    num_processes = 12
    results_a, results_b, results_c, results_d = [], [], [], []

    with Pool(processes=num_processes) as pool:
        # 依次运行四个 Panel 的实验
        for res in tqdm(pool.imap_unordered(process_panel_a, tasks_a), total=len(tasks_a), desc="Running Panel A"):
            results_a.extend(res)
        for res in tqdm(pool.imap_unordered(process_panel_h, tasks_b), total=len(tasks_b), desc="Running Panel B"):
            results_b.extend(res)
        for res in tqdm(pool.imap_unordered(process_panel_h, tasks_c), total=len(tasks_c), desc="Running Panel C"):
            results_c.extend(res)
        for res in tqdm(pool.imap_unordered(process_panel_h, tasks_d), total=len(tasks_d), desc="Running Panel D"):
            results_d.extend(res)

    # 4. 最终展示
    print_panel(results_a, "Table 2: Panel A - Same-day Interpolation")
    print_panel(results_b, "Table 2: Panel B - 1-day ahead Prediction")
    print_panel(results_c, "Table 2: Panel C - 5-day ahead Prediction")
    print_panel(results_d, "Table 2: Panel D - 21-day ahead Prediction")


if __name__ == "__main__":
    run_replication()