"""
青岛城市动态系统多源数据融合分析 - 增强版
气象与城市系统多维度关联分析
具备处理真实数据噪声和异常值的能力
"""

import os
import sys
from datetime import datetime
import numpy as np

def setup_environment():
    """设置运行环境"""
    # 创建必要的目录
    directories = ['data', 'results', 'logs', 'models']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✓ 环境设置完成")

def main():
    """主函数 - 增强版"""
    print("="*60)
    print("青岛城市动态系统多源数据融合分析 - 增强版")
    print("="*60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 设置环境
        setup_environment()
        
        # 导入增强版模块
        from data_preprocessing_enhanced import load_and_clean_real_data, data_quality_report
        from analysis_enhanced import enhanced_correlation_analysis, robust_regression_modeling, time_series_robustness_check
        from visualization_enhanced import create_robust_visualizations, create_advanced_interactive_dashboard
        
        # 1. 数据预处理（添加噪声模拟真实数据）
        print("\n1. 数据预处理与质量检查...")
        df, scaler = load_and_clean_real_data(
            add_noise=True, 
            noise_level=0.02  # 2%的噪声水平
        )
        
        if df is None:
            print("错误: 数据加载失败，程序退出")
            return
        
        # 生成数据质量报告
        quality_report = data_quality_report(df)
        quality_report.to_csv('results/data_quality_report.csv', encoding='utf-8-sig')
        print("✓ 数据质量报告已保存")
        
        # 2. 增强版数据分析
        print("\n2. 增强版数据分析...")
        
        # 多方法相关性分析
        corr_results = enhanced_correlation_analysis(df)
        
        # 鲁棒性回归建模
        model_results = robust_regression_modeling(df)
        
        # 时间序列鲁棒性检查
        ts_results = {}
        if 'bike_usage_count' in df.columns:
            ts_results['bike'] = time_series_robustness_check(df, 'bike_usage_count')
        if 'incidence_rate' in df.columns:
            ts_results['disease'] = time_series_robustness_check(df, 'incidence_rate')
        
        # 3. 增强版可视化
        print("\n3. 增强版数据可视化...")
        
        # 计算相关性矩阵
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr() if len(numeric_cols) > 0 else None
        
        # 创建可视化图表
        create_robust_visualizations(df, corr_matrix)
        create_advanced_interactive_dashboard(df, model_results)
        
        # 4. 保存结果和模型
        print("\n4. 保存分析结果...")
        
        # 保存处理后的数据
        df.to_csv('data/final_cleaned_data.csv')
        
        # 保存相关性矩阵
        if corr_matrix is not None:
            corr_matrix.to_csv('results/correlation_matrix.csv')
        
        print("\n" + "="*60)
        print("分析完成！")
        print("="*60)
        print("生成的文件:")
        print("- data/final_cleaned_data.csv (清洗后的数据)")
        print("- results/data_quality_report.csv (数据质量报告)")
        print("- results/robust_visualizations.png (静态图表)")
        print("- results/advanced_dashboard.html (交互式仪表盘)")
        print("- results/correlation_matrix.csv (相关性矩阵)")
        print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n错误: 程序执行过程中出现异常 - {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()