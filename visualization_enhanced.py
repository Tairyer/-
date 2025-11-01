import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

def create_robust_visualizations(df, corr_matrix=None):
    """创建鲁棒性可视化图表"""
    setup_plot_style()
    
    # 创建子图布局
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('青岛城市动态系统多源数据融合分析 - 鲁棒性可视化', fontsize=16, fontweight='bold')
    
    # 图1: 温度与单车使用量关系（带置信区间）
    if 'avg_temperature' in df.columns and 'bike_usage_count' in df.columns:
        ax = axes[0, 0]
        sns.regplot(x='avg_temperature', y='bike_usage_count', data=df, 
                   ax=ax, scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
        ax.set_xlabel('平均温度 (标准化)')
        ax.set_ylabel('单车使用量 (标准化)')
        ax.set_title('温度 vs 单车使用量 (带回归线)')
        ax.grid(True, alpha=0.3)
    
    # 图2: 温度与发病率关系（带置信区间）
    if 'avg_temperature' in df.columns and 'incidence_rate' in df.columns:
        ax = axes[0, 1]
        sns.regplot(x='avg_temperature', y='incidence_rate', data=df, 
                   ax=ax, scatter_kws={'alpha':0.6, 'color':'red'}, 
                   line_kws={'color':'blue'})
        ax.set_xlabel('平均温度 (标准化)')
        ax.set_ylabel('发病率 (标准化)')
        ax.set_title('温度 vs 发病率 (带回归线)')
        ax.grid(True, alpha=0.3)
    
    # 图3: 箱线图 - 季节性模式
    if 'season' in df.columns and 'bike_usage_count' in df.columns:
        ax = axes[0, 2]
        df_boxplot = df.reset_index()
        sns.boxplot(x='season', y='bike_usage_count', data=df_boxplot, ax=ax)
        ax.set_xlabel('季节')
        ax.set_ylabel('单车使用量 (标准化)')
        ax.set_title('各季节单车使用量分布')
        ax.grid(True, alpha=0.3)
    
    # 图4: 时间序列分解
    if 'bike_usage_count' in df.columns:
        ax = axes[1, 0]
        # 简单移动平均平滑
        window = 3
        df_smooth = df['bike_usage_count'].rolling(window=window, center=True).mean()
        
        ax.plot(df.index, df['bike_usage_count'], 'o-', alpha=0.5, label='原始数据')
        ax.plot(df.index, df_smooth, 'r-', linewidth=2, label=f'{window}期移动平均')
        ax.set_xlabel('时间')
        ax.set_ylabel('单车使用量 (标准化)')
        ax.set_title('时间序列趋势与平滑')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 图5: 残差分析图（如果已经建立了模型）
    if 'avg_temperature' in df.columns and 'bike_usage_count' in df.columns:
        ax = axes[1, 1]
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        X = df[['avg_temperature']].values.reshape(-1, 1)
        y = df['bike_usage_count'].values
        
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        residuals = y - y_pred
        
        ax.scatter(y_pred, residuals, alpha=0.6)
        ax.axhline(y=0, color='red', linestyle='--')
        ax.set_xlabel('预测值')
        ax.set_ylabel('残差')
        ax.set_title('残差分析图')
        ax.grid(True, alpha=0.3)
        
        # 添加R²值
        r2 = r2_score(y, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes, 
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 图6: 相关性热力图
    if corr_matrix is not None:
        ax = axes[1, 2]
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title('变量相关性热力图')
    
    plt.tight_layout()
    plt.savefig('results/robust_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_advanced_interactive_dashboard(df, modeling_results=None):
    """创建高级交互式仪表盘"""
    
    # 创建带多个子图的仪表盘
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=('温度与单车使用量关系', '温度与发病率关系',
                       '时间序列趋势分析', '季节性模式分析',
                       '残差分析', '变量相关性'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": True}, {"type": "box"}],
               [{"secondary_y": False}, {"type": "heatmap"}]],
        vertical_spacing=0.08,
        horizontal_spacing=0.08
    )
    
    # 图1: 温度与单车使用量关系
    if 'avg_temperature' in df.columns and 'bike_usage_count' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['avg_temperature'], y=df['bike_usage_count'],
                      mode='markers', name='单车使用量',
                      marker=dict(size=8, opacity=0.7, 
                                color=df['bike_usage_count'],
                                colorscale='Viridis',
                                showscale=True,
                                colorbar=dict(x=0.45, y=0.8, len=0.15))),
            row=1, col=1
        )
        
        # 添加趋势线
        z = np.polyfit(df['avg_temperature'], df['bike_usage_count'], 1)
        p = np.poly1d(z)
        trend_x = np.linspace(df['avg_temperature'].min(), df['avg_temperature'].max(), 100)
        fig.add_trace(
            go.Scatter(x=trend_x, y=p(trend_x), mode='lines',
                      name='趋势线', line=dict(color='red', dash='dash')),
            row=1, col=1
        )
    
    # 图2: 温度与发病率关系
    if 'avg_temperature' in df.columns and 'incidence_rate' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['avg_temperature'], y=df['incidence_rate'],
                      mode='markers', name='发病率',
                      marker=dict(size=8, opacity=0.7, color='red')),
            row=1, col=2
        )
    
    # 图3: 时间序列趋势
    if 'bike_usage_count' in df.columns and 'incidence_rate' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['bike_usage_count'],
                      name='单车使用量', line=dict(color='blue')),
            row=2, col=1, secondary_y=False
        )
        
        fig.add_trace(
            go.Scatter(x=df.index, y=df['incidence_rate'],
                      name='发病率', line=dict(color='red')),
            row=2, col=1, secondary_y=True
        )
    
    # 图4: 季节性箱型图
    if 'season' in df.columns and 'bike_usage_count' in df.columns:
        seasons = ['Spring', 'Summer', 'Autumn', 'Winter']
        colors = ['lightgreen', 'lightcoral', 'orange', 'lightblue']
        
        for i, season in enumerate(seasons):
            season_data = df[df['season'] == season]['bike_usage_count']
            fig.add_trace(
                go.Box(y=season_data, name=season, marker_color=colors[i]),
                row=2, col=2
            )
    
    # 图5: 残差分析
    if 'avg_temperature' in df.columns and 'bike_usage_count' in df.columns:
        from sklearn.linear_model import LinearRegression
        
        X = df[['avg_temperature']].values.reshape(-1, 1)
        y = df['bike_usage_count'].values
        
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        residuals = y - y_pred
        
        fig.add_trace(
            go.Scatter(x=y_pred, y=residuals, mode='markers',
                      name='残差', marker=dict(size=6, opacity=0.6)),
            row=3, col=1
        )
        
        # 添加零参考线
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=3, col=1)
    
    # 图6: 相关性热力图
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        corr_matrix = df[numeric_cols].corr().round(3)
        
        fig.add_trace(
            go.Heatmap(z=corr_matrix.values,
                      x=corr_matrix.columns,
                      y=corr_matrix.columns,
                      colorscale='RdBu',
                      zmin=-1, zmax=1,
                      text=corr_matrix.values,
                      texttemplate="%{text}",
                      showscale=True),
            row=3, col=2
        )
    
    # 更新布局
    fig.update_layout(
        title_text="青岛城市动态系统多源数据融合分析 - 高级仪表盘",
        height=1000,
        showlegend=True,
        hovermode='closest'
    )
    
    # 更新坐标轴标签
    fig.update_xaxes(title_text="平均温度 (标准化)", row=1, col=1)
    fig.update_xaxes(title_text="平均温度 (标准化)", row=1, col=2)
    fig.update_xaxes(title_text="时间", row=2, col=1)
    fig.update_xaxes(title_text="季节", row=2, col=2)
    fig.update_xaxes(title_text="预测值", row=3, col=1)
    fig.update_xaxes(title_text="变量", row=3, col=2)
    
    fig.update_yaxes(title_text="单车使用量 (标准化)", row=1, col=1)
    fig.update_yaxes(title_text="发病率 (标准化)", row=1, col=2)
    fig.update_yaxes(title_text="单车使用量 (标准化)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="发病率 (标准化)", row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="单车使用量 (标准化)", row=2, col=2)
    fig.update_yaxes(title_text="残差", row=3, col=1)
    fig.update_yaxes(title_text="变量", row=3, col=2)
    
    fig.write_html('results/advanced_dashboard.html')
    return fig

def setup_plot_style():
    """设置绘图样式"""
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300

if __name__ == "__main__":
    from data_preprocessing_enhanced import load_and_clean_real_data
    from analysis_enhanced import enhanced_correlation_analysis
    
    df, _ = load_and_clean_real_data(add_noise=True, noise_level=0.02)
    if df is not None:
        # 计算相关性矩阵用于热力图
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr() if len(numeric_cols) > 0 else None
        
        create_robust_visualizations(df, corr_matrix)
        create_advanced_interactive_dashboard(df)
        print("✓ 增强版可视化图表生成完成！")