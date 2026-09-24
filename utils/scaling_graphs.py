import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_clean_baselines(filepath, model_name):
    df = pd.read_csv(filepath, skiprows=1)
    
    df.columns = ['Method', 'Train_Bc', 'Test_Dataset', 'Test_Bc', 
                  'RMSE', 'MAE', 'AbsRel', 'd1', 
                  'Imp_RMSE', 'Imp_MAE', 'Imp_AbsRel', 'Imp_d1']
    
    df['Method'] = df['Method'].ffill()
    
    df = df.dropna(subset=['Test_Dataset'])
    df = df[df['Test_Dataset'] != 'Dataset']
    
    baselines = ['NN', 'Median Scaled', 'Point Scaled']
    df = df[df['Method'].isin(baselines)].copy()
    
    df['Method'] = df['Method'].replace({'NN': 'Unscaled'})
    
    for col in ['RMSE', 'MAE', 'AbsRel', 'd1']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    df['Base_Model'] = model_name
    
    return df

df_da3 = load_and_clean_baselines('diff_results_da3.csv', 'Depth Anything 3')
df_dp = load_and_clean_baselines('diff_results_dp.csv', 'Depth Pro')

combined_df = pd.concat([df_da3, df_dp], ignore_index=True)

melted_df = pd.melt(
    combined_df, 
    id_vars=['Base_Model', 'Method', 'Test_Dataset'], 
    value_vars=['RMSE', 'MAE', 'AbsRel', 'd1'],
    var_name='Metric', 
    value_name='Value'
)

sns.set_theme(style="whitegrid")
g = sns.catplot(
    data=melted_df, 
    kind='bar',
    x='Test_Dataset', 
    y='Value', 
    hue='Method',
    row='Metric',        # 4 rows
    col='Base_Model',    # 2 columns
    height=2.8, 
    aspect=1.4,
    palette='viridis',
    sharey=False         # Allows independent y-axis scales for each metric row
)

g.set_axis_labels("SeaThru Test Dataset", "Metric Value")
g.set_titles("{col_name} | {row_name}")

# Move legend to the bottom center with items aligned horizontally
sns.move_legend(
    g,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=3,
    title=None,
    frameon=True
)

# Adjust margins
g.fig.subplots_adjust(top=0.94, bottom=0.06)
g.fig.suptitle("Median Scaled versus Point Scaled Accuracy Across All Metrics (RMSE, MAE, AbsRel, δ1)")

# Save
plt.savefig('graph.png', dpi=300, bbox_inches='tight')
print("Graph saved as 'graph.png'")
