import pandas as pd
import numpy as np
from datetime import datetime
import warnings
from lightgbm import LGBMRegressor

# 全局配置
warnings.filterwarnings("ignore")
MIN_DATA_DAYS = 60        # 最小训练历史天数
MIN_AMOUNT_THRESHOLD = 10000  # 预测金额下限
PREDICT_MONTH_DAYS = 30   # 预测9月总天数
PRED_START_DATE = "20140901"
LAG_LIST = [1, 3, 7, 14]

print("=" * 40)
print("        余额宝申赎总量预测程序启动")
print("=" * 40)

try:
    # 工具函数
    def clean_numeric(series):
        """统一清洗文本数字，去千分位逗号、空格，转浮点，缺失填充0"""
        series = series.astype(str).str.replace("，", "", regex=False).str.replace(" ", "", regex=False).str.strip()
        return pd.to_numeric(series, errors="coerce").fillna(0)

    def print_data_info(name, df):
        """统一打印数据集基础信息"""
        print(f"\n【{name}】数据行数：{len(df)}")
        if "report_date" in df.columns:
            print(f"时间跨度：{df['report_date'].min()} ~ {df['report_date'].max()}")

    #  1. 读取用户画像表
    print("\n【1/4】加载 user_profile_table.csv")
    df_user = pd.read_csv("user_profile_table.csv")
    # 星座转分类编码
    df_user["constellation"] = df_user["constellation"].astype("category").cat.codes
    print_data_info("用户画像", df_user)

    # 2. 读取每日申赎流水
    print("\n【2/4】加载 user_balance_table.csv")
    df_balance = pd.read_csv("user_balance_table.csv")
    df_balance["report_date"] = pd.to_datetime(df_balance["report_date"], format="%Y%m%d")

    amount_cols = [
        "tBalance", "yBalance", "total_purchase_amt", "direct_purchase_amt",
        "purchase_bal_amt", "purchase_bank_amt", "total_redeem_amt",
        "consume_amt", "transfer_amt", "tftobal_amt", "tftocard_amt", "share_amt",
        "category1", "category2", "category3", "category4"
    ]
    # 批量清洗金额字段
    for col in amount_cols:
        df_balance[col] = clean_numeric(df_balance[col])
    print_data_info("用户流水", df_balance)

    # 3. 七日年化收益率表
    print("\n【3/4】加载 mfd_day_share_interest.csv")
    df_yield = pd.read_csv("mfd_day_share_interest.csv")
    df_yield["mfd_date"] = pd.to_datetime(df_yield["mfd_date"], format="%Y%m%d")
    df_yield.rename(columns={"mfd_date": "report_date"}, inplace=True)
    df_yield["mfd_daily_yield"] = clean_numeric(df_yield["mfd_daily_yield"])
    df_yield["mfd_7daily_yield"] = clean_numeric(df_yield["mfd_7daily_yield"])

    # 4. Shibor利率表
    print("\n【4/4】加载 mfd_bank_shibor.csv")
    df_shibor = pd.read_csv("mfd_bank_shibor.csv")
    df_shibor["mfd_date"] = pd.to_datetime(df_shibor["mfd_date"], format="%Y%m%d")
    df_shibor.rename(columns={"mfd_date": "report_date"}, inplace=True)
    shibor_cols = ["Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M",
                   "Interest_3_M", "Interest_6_M", "Interest_9_M", "Interest_1_Y"]
    for col in shibor_cols:
        df_shibor[col] = clean_numeric(df_shibor[col])

    # 日度全平台聚合
    print("\n" + "-" * 35)
    print("            聚合日度全平台资金总量")
    print("-" * 35)
    daily_agg = df_balance.groupby("report_date").agg(
        total_purchase=("total_purchase_amt", "sum"),
        total_redeem=("total_redeem_amt", "sum"),
        total_balance=("tBalance", "sum"),
        total_consume=("consume_amt", "sum")
    ).reset_index()
    print(f"聚合后有效历史天数：{len(daily_agg)}")

    # 校验历史数据长度
    if len(daily_agg) < MIN_DATA_DAYS:
        raise Exception(f"历史数据仅{len(daily_agg)}天，不足{MIN_DATA_DAYS}天，无法训练模型！")

    # 合并宏观利率、收益率特征
    df_macro = pd.merge(df_yield, df_shibor, on="report_date", how="outer")
    df_train_base = pd.merge(daily_agg, df_macro, on="report_date", how="left")
    df_train_base = df_train_base.sort_values("report_date").reset_index(drop=True)
    # 宏观缺失填充0
    macro_fill_cols = list(df_macro.columns)
    macro_fill_cols.remove("report_date")
    df_train_base[macro_fill_cols] = df_train_base[macro_fill_cols].fillna(0)

    #构造时序滞后特征
    lag_base_feats = [
        "total_balance", "total_consume", "mfd_daily_yield", "mfd_7daily_yield",
        "Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M",
        "Interest_3_M", "Interest_6_M", "Interest_9_M", "Interest_1_Y"
    ]
    print(f"\n开始构造滞后特征：滞后周期 {LAG_LIST}")
    for lag in LAG_LIST:
        for feat in lag_base_feats:
            lag_col = f"{feat}_lag{lag}"
            df_train_base[lag_col] = clean_numeric(df_train_base[feat].shift(lag))

    # 删除存在滞后空值的行
    df_train_base = df_train_base.dropna().reset_index(drop=True)
    print(f"剔除滞后空样本后训练集行数：{len(df_train_base)}")

    # 时间衍生特征
    df_train_base["month"] = df_train_base["report_date"].dt.month
    df_train_base["weekday"] = df_train_base["report_date"].dt.weekday

    #  划分特征与标签
    drop_cols = ["report_date", "total_purchase", "total_redeem"]
    feature_cols = [col for col in df_train_base.columns if col not in drop_cols]
    X = df_train_base[feature_cols].astype(np.float64)
    y_pur = df_train_base["total_purchase"].astype(np.float64)
    y_red = df_train_base["total_redeem"].astype(np.float64)

    # 训练LightGBM双模型
    print("\n" + "-" * 35)
    print("            训练LightGBM预测模型")
    print("-" * 35)
    # 申购模型
    model_purchase = LGBMRegressor(
        n_estimators=350, max_depth=8, learning_rate=0.04,
        random_state=42, verbose=-1, objective="regression"
    )
    model_purchase.fit(X, y_pur)
    print(" 申购总量模型训练完成")

    # 赎回模型（更高树数量，优先级更高）
    model_redeem = LGBMRegressor(
        n_estimators=400, max_depth=9, learning_rate=0.03,
        random_state=42, verbose=-1, objective="regression"
    )
    model_redeem.fit(X, y_red)
    print("赎回总量模型训练完成")

    # 打印前15个重要特征，辅助调参
    print("\n【申购模型Top15特征重要性】")
    pur_importance = pd.DataFrame({
        "feat": feature_cols,
        "importance": model_purchase.feature_importances_
    }).sort_values("importance", ascending=False).head(15)
    print(pur_importance.to_string(index=False))

    print("\n【赎回模型Top15特征重要性】")
    red_importance = pd.DataFrame({
        "feat": feature_cols,
        "importance": model_redeem.feature_importances_
    }).sort_values("importance", ascending=False).head(15)
    print(red_importance.to_string(index=False))

    # 滚动预测9月30天
    print("\n" + "-" * 40)
    print(f"        滚动预测 {PRED_START_DATE} 起{PREDICT_MONTH_DAYS}天")
    print("-" * 40)
    pred_dates = pd.date_range(start=PRED_START_DATE, periods=PREDICT_MONTH_DAYS, freq="D")
    # 初始化滑动窗口，取最后14条历史数据
    history_win = df_train_base.tail(max(LAG_LIST)).copy()
    submit_list = []

    for step, pred_dt in enumerate(pred_dates, start=1):
        # 提取最后一行特征用于预测
        last_row = history_win.iloc[-1:][feature_cols].astype(np.float64)
        # 预测并限制下限
        pred_pur = max(int(model_purchase.predict(last_row)[0]), MIN_AMOUNT_THRESHOLD)
        pred_red = max(int(model_redeem.predict(last_row)[0]), MIN_AMOUNT_THRESHOLD)
        date_str = pred_dt.strftime("%Y%m%d")
        submit_list.append([date_str, pred_pur, pred_red])

        # 每5条打印进度
        if step % 5 == 0:
            print(f"进度 {step:2d}/{PREDICT_MONTH_DAYS} | {date_str} | 申购:{pred_pur:>10,d} 赎回:{pred_red:>10,d}")

        # 构造新一天样本，滑动窗口更新滞后特征
        new_sample = history_win.iloc[-1].copy()
        new_sample["report_date"] = pred_dt
        # 基础字段先用预测值填充（时序滚动核心修正）
        new_sample["total_purchase"] = pred_pur
        new_sample["total_redeem"] = pred_red

        # 滑动更新所有lag特征
        for lag in LAG_LIST:
            for feat in lag_base_feats:
                lag_col = f"{feat}_lag{lag}"
                # 整体窗口后移，lag1=上一日原值，lag3=3日前原值，依次更新
                lag_vals = history_win[feat].tolist() + [new_sample[feat]]
                new_sample[lag_col] = lag_vals[-lag] if len(lag_vals) >= lag else 0

        # 更新时间特征
        new_sample["month"] = pred_dt.month
        new_sample["weekday"] = pred_dt.weekday()

        # 窗口滑出最早一条，追加新样本
        history_win = pd.concat([history_win, pd.DataFrame([new_sample])], ignore_index=True)
        history_win = history_win.iloc[1:].reset_index(drop=True)

    # 输出提交文件
    print("\n" + "-" * 40)
    print("        预测完成，生成竞赛提交文件")
    print("-" * 40)
    df_out = pd.DataFrame(submit_list, columns=["report_date", "purchase", "redeem"])
    # 竞赛无表头版本
    df_out.to_csv("tc_comp_predict_table.csv", index=False, header=False)
    # 额外输出带表头版本方便查看
    df_out.to_csv("predict_result_with_header.csv", index=False)
    print("已生成两个文件：")
    print("  1. tc_comp_predict_table.csv （竞赛提交标准，无表头）")
    print("  2. predict_result_with_header.csv （带表头，本地查看）")

    # 打印前10行预览
    print("\n========== 预测结果前10行预览 ==========")
    print("report_date |   purchase |     redeem")
    print("-" * 35)
    for row in submit_list[:10]:
        d, p, r = row
        print(f"{d}      | {p:>10,d} | {r:>10,d}")

    print("\n程序全部执行完毕！")

except FileNotFoundError as e:
    print(f"\n  文件缺失错误：{e}")
    print("请确认csv文件和代码放在同一文件夹下！")
except Exception as err:
    print(f"\n  运行异常：{err}")
    import traceback
    traceback.print_exc()

# 防止运行窗口闪退
input("\n按回车键关闭窗口...")
