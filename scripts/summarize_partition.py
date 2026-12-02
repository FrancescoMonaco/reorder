import pandas as pd
p='/home/francescopio.monaco/reorder/results/results_partition.csv'
df=pd.read_csv(p)
df['algorithm']=df['perm'].str.replace('_reorder','').str.upper()
g=df.groupby('algorithm')[['edge_cut_ratio','imbalance']].agg(['mean','median','std','count'])
print(g)
print('\nBy k (edge_cut_ratio mean):')
print(df.pivot_table(index='k', columns='algorithm', values='edge_cut_ratio', aggfunc='mean').round(4))
print('\nBy k (imbalance mean):')
print(df.pivot_table(index='k', columns='algorithm', values='imbalance', aggfunc='mean').round(4))
print('\nMatrices:', df['matrix'].nunique())
