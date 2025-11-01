import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
import scipy.stats as stats
import warnings
warnings.filterwarnings('ignore')

class RobustAnalyzer:
    """鲁棒性分析器"""
    
    @staticmethod
    def bootstrap_correlation(df, col1, col2, n_bootstrap=1000):
        """使用自助法计算相关性的置信区间"""
        correlations = []
        n_samples = len(df)
        
        for _ in range(n_bootstrap):
            # 有放回抽样
            sample_idx = np.random.choice(n_samples, n_samples, replace=True)
            sample_df = df.iloc[sample_idx]
            corr, _ = stats.pearsonr(sample_df[col1], sample_df[col2])
            correlations.append(corr)
        
        ci_lower = np.percentile(correlations, 2.5)
        ci_upper = np.percentile(correlations, 97.5)
        return np.mean(correlations), ci_lower, ci_upper
    
    @staticmethod
    def robust_correlation_analysis(df, method='pearson'):
        """鲁棒性相关性分析"""
        print("=== 鲁棒性相关性分析 ===")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr(method=method)
        
        # 计算主要关系的置信区间
        key_pairs = [('avg_temperature', 'bike_usage_count'), 
                    ('avg_temperature', 'incidence_rate')]
        
        bootstrap_results = {}
        for col1, col2 in key_pairs:
            if col1 in df.columns and col2 in df.columns:
                mean_corr, ci_lower, ci_upper = RobustAnalyzer.bootstrap_correlation(df, col1, col2)
                bootstrap_results[f"{col1}_{col2}"] = {
                    'mean_correlation': mean_corr,
                    'confidence_interval': (ci_lower, ci_upper)
                }
                print(f"{col1} vs {col2}: {mean_corr:.3f} (95% CI: [{ci_lower:.3f}, {ci_upper:.3f}])")
        
        return corr_matrix, bootstrap_results

def enhanced_correlation_analysis(df):
    """增强版相关性分析"""
    print("=== 多方法相关性分析 ===")
    
    analysis_results = {}
    
    # 检查所需列是否存在
    required_cols = ['avg_temperature', 'bike_usage_count', 'incidence_rate']
    available_cols = [col for col in required_cols if col in df.columns]
    
    if len(available_cols) < 2:
        print("警告: 可用于分析的列不足")
        return analysis_results
    
    # 多种相关性计算方法
    methods = {
        'pearson': lambda x, y: stats.pearsonr(x, y)[0],
        'spearman': lambda x, y: stats.spearmanr(x, y)[0],
        'kendall': lambda x, y: stats.kendalltau(x, y)[0]
    }
    
    for method_name, method_func in methods.items():
        print(f"\n--- {method_name.upper()} 相关性 ---")
        try:
            if 'avg_temperature' in available_cols and 'bike_usage_count' in available_cols:
                corr_val = method_func(df['avg_temperature'], df['bike_usage_count'])
                p_val = stats.pearsonr(df['avg_temperature'], df['bike_usage_count'])[1]
                print(f"温度-单车使用量: {corr_val:.3f} (p-value: {p_val:.3e})")
                analysis_results[f'temp_bike_{method_name}'] = (corr_val, p_val)
            
            if 'avg_temperature' in available_cols and 'incidence_rate' in available_cols:
                corr_val = method_func(df['avg_temperature'], df['incidence_rate'])
                p_val = stats.pearsonr(df['avg_temperature'], df['incidence_rate'])[1]
                print(f"温度-发病率: {corr_val:.3f} (p-value: {p_val:.3e})")
                analysis_results[f'temp_disease_{method_name}'] = (corr_val, p_val)
                
        except Exception as e:
            print(f"{method_name} 相关性计算失败: {e}")
    
    return analysis_results

def robust_regression_modeling(df):
    """鲁棒性回归建模"""
    print("\n=== 鲁棒性回归建模 ===")
    
    # 准备特征和目标变量
    feature_cols = [col for col in ['avg_temperature', 'precipitation', 'humidity', 'month'] 
                   if col in df.columns]
    
    if not feature_cols:
        print("错误: 没有可用的特征列")
        return {}
    
    modeling_results = {}
    
    # 模型1: 预测单车使用量
    if 'bike_usage_count' in df.columns:
        X = df[feature_cols]
        y_bike = df['bike_usage_count']
        
        # 移除缺失值
        valid_idx = ~(X.isnull().any(axis=1) | y_bike.isnull())
        X_clean = X[valid_idx]
        y_bike_clean = y_bike[valid_idx]
        
        if len(X_clean) > 10:  # 确保有足够的数据
            models = {
                'LinearRegression': LinearRegression(),
                'Ridge': Ridge(alpha=1.0),
                'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42)
            }
            
            print(f"\n单车使用量预测 (样本数: {len(X_clean)})")
            for name, model in models.items():
                # 交叉验证
                cv_scores = cross_val_score(model, X_clean, y_bike_clean, 
                                          cv=min(5, len(X_clean)), scoring='r2')
                
                # 训练最终模型
                model.fit(X_clean, y_bike_clean)
                
                print(f"{name}: 平均R² = {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
                
                modeling_results[f'bike_{name}'] = {
                    'model': model,
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std()
                }
    
    # 模型2: 预测发病率
    if 'incidence_rate' in df.columns:
        X = df[feature_cols]
        y_disease = df['incidence_rate']
        
        # 移除缺失值
        valid_idx = ~(X.isnull().any(axis=1) | y_disease.isnull())
        X_clean = X[valid_idx]
        y_disease_clean = y_disease[valid_idx]
        
        if len(X_clean) > 10:
            models = {
                'LinearRegression': LinearRegression(),
                'Ridge': Ridge(alpha=1.0),
                'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42)
            }
            
            print(f"\n发病率预测 (样本数: {len(X_clean)})")
            for name, model in models.items():
                cv_scores = cross_val_score(model, X_clean, y_disease_clean, 
                                          cv=min(5, len(X_clean)), scoring='r2')
                
                model.fit(X_clean, y_disease_clean)
                
                print(f"{name}: 平均R² = {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
                
                modeling_results[f'disease_{name}'] = {
                    'model': model,
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std()
                }
    
    return modeling_results

def time_series_robustness_check(df, target_col, window=3):
    """时间序列鲁棒性检查"""
    if target_col not in df.columns:
        return None
    
    print(f"\n=== {target_col} 时间序列鲁棒性检查 ===")
    
    # 计算移动平均平滑数据
    df_smooth = df[target_col].rolling(window=window, center=True).mean()
    
    # 计算原始数据与平滑数据的相关性
    valid_idx = ~df_smooth.isnull()
    if valid_idx.sum() > 0:
        corr, p_value = stats.pearsonr(df[target_col][valid_idx], df_smooth[valid_idx])
        print(f"原始数据与{window}期移动平均的相关性: {corr:.3f} (p-value: {p_value:.3e})")
        
        # 检测趋势变化
        from scipy.signal import detrend
        detrended = detrend(df[target_col][valid_idx])
        trend_strength = 1 - (np.var(detrended) / np.var(df[target_col][valid_idx]))
        print(f"趋势强度: {trend_strength:.3f}")
        
        return {
            'smoothing_correlation': corr,
            'trend_strength': trend_strength
        }
    
    return None

if __name__ == "__main__":
    from data_preprocessing_enhanced import load_and_clean_real_data
    
    df, _ = load_and_clean_real_data(add_noise=True, noise_level=0.02)
    if df is not None:
        # 多方法相关性分析
        corr_results = enhanced_correlation_analysis(df)
        
        # 鲁棒性相关性分析
        corr_matrix, bootstrap_results = RobustAnalyzer.robust_correlation_analysis(df)
        
        # 鲁棒性回归建模
        model_results = robust_regression_modeling(df)
        
        # 时间序列鲁棒性检查
        if 'bike_usage_count' in df.columns:
            bike_ts_check = time_series_robustness_check(df, 'bike_usage_count')
        if 'incidence_rate' in df.columns:
            disease_ts_check = time_series_robustness_check(df, 'incidence_rate')