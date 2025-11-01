import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataCleaner:
    """数据清洗器，处理噪声和异常值"""
    
    @staticmethod
    def detect_outliers_iqr(df, column):
        """使用IQR方法检测异常值"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    
    @staticmethod
    def handle_outliers(df, column, method='cap'):
        """
        处理异常值
        method: 'cap' - 截断, 'remove' - 删除, 'median' - 用中位数替换
        """
        _, lower_bound, upper_bound = DataCleaner.detect_outliers_iqr(df, column)
        
        if method == 'cap':
            df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
            df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
        elif method == 'remove':
            df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
        elif method == 'median':
            median_val = df[column].median()
            df[column] = np.where((df[column] < lower_bound) | (df[column] > upper_bound), 
                                 median_val, df[column])
        
        return df
    
    @staticmethod
    def add_noise_to_data(df, columns, noise_level=0.05):
        """向数据添加随机噪声，模拟真实数据的不确定性"""
        df_noisy = df.copy()
        for col in columns:
            if col in df.columns:
                noise = np.random.normal(0, noise_level * df[col].std(), len(df))
                df_noisy[col] = df[col] + noise
        return df_noisy

def load_and_clean_real_data(add_noise=True, noise_level=0.03):
    """加载并清洗真实数据，处理噪声和异常值"""
    
    # 读取数据
    try:
        weather_df = pd.read_csv('data/weather.csv')
        bike_df = pd.read_csv('data/bike_usage.csv')
        disease_df = pd.read_csv('data/disease.csv')
        print("✓ 数据文件加载成功")
    except FileNotFoundError as e:
        print(f"✗ 数据文件加载失败: {e}")
        return None, None
    
    # 数据质量检查
    print("\n=== 数据质量检查 ===")
    for name, df in [('气象数据', weather_df), ('单车数据', bike_df), ('疾病数据', disease_df)]:
        print(f"{name}: {len(df)} 行, {len(df.columns)} 列")
        print(f"  缺失值: {df.isnull().sum().sum()}")
    
    # 转换日期格式
    for df in [weather_df, bike_df, disease_df]:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df.set_index('date', inplace=True)
    
    # 处理缺失值
    cleaner = DataCleaner()
    
    # 气象数据缺失值处理
    weather_df = weather_df.fillna(method='ffill').fillna(method='bfill')
    
    # 单车数据异常值处理（使用截断方法）
    if 'bike_usage_count' in bike_df.columns:
        original_count = len(bike_df)
        bike_df = cleaner.handle_outliers(bike_df, 'bike_usage_count', method='cap')
        removed_count = original_count - len(bike_df)
        if removed_count > 0:
            print(f"✓ 单车数据异常值处理: 截断了 {removed_count} 个异常值")
    
    # 疾病数据异常值处理（用中位数替换）
    if 'incidence_rate' in disease_df.columns:
        disease_df = cleaner.handle_outliers(disease_df, 'incidence_rate', method='median')
        print("✓ 疾病数据异常值处理: 使用中位数替换异常值")
    
    # 合并数据
    merged_df = weather_df.join(bike_df, how='inner')
    merged_df = merged_df.join(disease_df[['incidence_rate']], how='inner')
    
    # 添加随机噪声模拟真实数据
    if add_noise:
        numeric_cols = ['avg_temperature', 'precipitation', 'humidity', 
                       'bike_usage_count', 'avg_duration_min', 'incidence_rate']
        numeric_cols = [col for col in numeric_cols if col in merged_df.columns]
        
        merged_df = cleaner.add_noise_to_data(merged_df, numeric_cols, noise_level)
        print(f"✓ 添加随机噪声 (level: {noise_level}) 模拟真实数据不确定性")
    
    # 添加时间特征
    merged_df['month'] = merged_df.index.month
    merged_df['year'] = merged_df.index.year
    merged_df['quarter'] = merged_df.index.quarter
    merged_df['season'] = merged_df['month'].apply(lambda x: 
        'Spring' if 3 <= x <= 5 else
        'Summer' if 6 <= x <= 8 else
        'Autumn' if 9 <= x <= 11 else 'Winter'
    )
    
    # 数据标准化
    from sklearn.preprocessing import StandardScaler, RobustScaler
    
    scaler = RobustScaler()  # 使用RobustScaler对异常值更鲁棒
    numeric_cols = [col for col in ['avg_temperature', 'precipitation', 'humidity', 
                                   'bike_usage_count', 'incidence_rate'] 
                   if col in merged_df.columns]
    
    if numeric_cols:
        merged_df[numeric_cols] = scaler.fit_transform(merged_df[numeric_cols])
        print("✓ 使用RobustScaler进行数据标准化")
    
    print(f"\n✓ 数据预处理完成，最终数据形状: {merged_df.shape}")
    print(f"✓ 数据时间范围: {merged_df.index.min()} 到 {merged_df.index.max()}")
    
    return merged_df, scaler

def data_quality_report(df):
    """生成数据质量报告"""
    print("\n" + "="*50)
    print("数据质量报告")
    print("="*50)
    
    report_data = []
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            col_data = {
                '字段': col,
                '类型': df[col].dtype,
                '缺失值': df[col].isnull().sum(),
                '缺失比例': f"{(df[col].isnull().sum() / len(df) * 100):.2f}%",
                '均值': df[col].mean(),
                '标准差': df[col].std(),
                '最小值': df[col].min(),
                '25%分位数': df[col].quantile(0.25),
                '中位数': df[col].quantile(0.5),
                '75%分位数': df[col].quantile(0.75),
                '最大值': df[col].max(),
                '偏度': df[col].skew(),
                '峰度': df[col].kurtosis()
            }
            report_data.append(col_data)
    
    report_df = pd.DataFrame(report_data)
    return report_df

if __name__ == "__main__":
    df, scaler = load_and_clean_real_data(add_noise=True, noise_level=0.02)
    if df is not None:
        quality_report = data_quality_report(df)
        print(quality_report.round(3))
        
        # 保存处理后的数据
        df.to_csv('data/cleaned_data.csv')
        print("\n✓ 清洗后的数据已保存至: data/cleaned_data.csv")