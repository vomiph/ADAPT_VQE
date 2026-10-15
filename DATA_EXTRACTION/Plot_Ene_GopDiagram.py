import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
a = 0
b = 14
r1 = df.iloc[0:89, 0]
fci1 = df.iloc[0:89, 1]
adapt1 =  df.iloc[0:89, 2]
norm_adapt1 = df.iloc[0:89, 3]
modi1 = df.iloc[0:89, 4]
norm_modi1 = df.iloc[0:89, 5]

r2 = df.iloc[0:88, 6]
fci2 = df.iloc[0:88, 7]
adapt2 =  df.iloc[0:88, 8]
norm_adapt2 = df.iloc[0:88, 9]
modi2 = df.iloc[0:88, 10]
norm_modi2 = df.iloc[0:88, 11]

r3 = df.iloc[0:120, 12]
fci3 = df.iloc[0:120, 13]
adapt3 =  df.iloc[0:120, 14]
norm_adapt3 = df.iloc[0:120, 15]
modi3 = df.iloc[0:120, 16]
norm_modi3 = df.iloc[0:120, 17]

r4 = df.iloc[0:86, 18]
fci4 = df.iloc[0:86, 19]  
adapt4 =  df.iloc[0:86, 20]
norm_adapt4 = df.iloc[0:86, 21]
modi4 = df.iloc[0:86, 22]  
norm_modi4 = df.iloc[0:86, 23]

r5 = df.iloc[0:120, 24]
fci5 = df.iloc[0:120, 25]  
adapt5 =  df.iloc[0:120, 26]
norm_adapt5 = df.iloc[0:120, 27]
modi5 = df.iloc[0:120, 28]  
norm_modi5 = df.iloc[0:120, 29]

threshold1 = []
for i in range(len(r1)):
    threshold1.append(1e-4)
threshold2 = []
for i in range(len(r2)):
    threshold2.append(1e-4)
threshold3 = []
for i in range(len(r3)):
    threshold3.append(1e-4)
threshold4 = []
for i in range(len(r4)):
    threshold4.append(1e-4)
threshold5 = []
for i in range(len(r5)):
    threshold5.append(1e-4)

size_ticks = 20
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(25, 20))
fig.supylabel('Energy Value', fontsize=30)
fig.supxlabel('Iteration', fontsize=30)
ax0 =  axes[0, 0].plot(r5, adapt5, label='Without cutting operators', color='blue', marker = 's', markersize=7) 
axes[0, 0].plot(r5, modi5, label='With cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5) 
#axes[0, 0].plot(r5, threshold5, label='Threshold', color='green', linestyle='-', markersize=7)
axes[0, 0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0,0].tick_params(axis='both', labelsize=size_ticks)
#axes[0,0].set_xticks()
#axes[0,0].set_yticks()
#subax0 = axes[0, 0].twinx()
#subax0.plot(r5, adapt5, label='E_adapt', color='blue')
#subax0.plot(r5, modi5, label='E_modify', color='orange')

axes[0, 1].plot(r2, adapt2, label='Without cutting operators', color='blue', linestyle='--', marker = 's', markersize=7)
axes[0, 1].plot(r2, modi2, label='With cutting operators', color='orange', linestyle='-.', marker='o', markersize=5)
#axes[0, 1].plot(r2, threshold2, label='Threshold', color='green', linestyle='-', markersize=7)
axes[0, 1].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0,1].legend(loc='best', fontsize=25)
axes[0,1].tick_params(axis='both', labelsize=size_ticks)
#axes[0,1].set_xticks(fontsize=15)
#axes[0,1].set_yticks(fontsize=15)

axes[1, 0].plot(r3, adapt3, label='Norm Modify - Norm Adapt', color='blue', marker='s', markersize=7)
axes[1,0].plot(r3, modi3, label='Without cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5)
#axes[1,0].plot(r3, threshold3, label='Threshold', color='green', linestyle='-', markersize=7)
axes[1,0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[1,0].tick_params(axis='both', labelsize=size_ticks)
#axes[1,0].set_xticks(fontsize=15)
#axes[1,0].set_yticks(fontsize=15)

axes[1,1].plot(r4, adapt4, label='Norm Modify - Norm Adapt', color='blue', marker='s', markersize=7)
axes[1,1].plot(r4, modi4, label='Without cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5)
#axes[1,1].plot(r4, threshold4, label='Threshold', color='green', linestyle='-', markersize=7)
axes[1,1].grid(True, which='both', linestyle=':', alpha=0.5)    
axes[1,1].tick_params(axis='both', labelsize=size_ticks)
#axes[1,1].set_xticks(fontsize=15)
#axes[1,1].set_yticks(fontsize=15)
#plt.xticks(r)
#plt.yticks(np.arange(-0.01, 0.01, 0.002))  # Điều chỉnh khoảng cách giữa các tick trên trục y

plt.tight_layout()
plt.savefig('EneOverview_plot_H6Ring_r20_r225_r25_r275_ADAPTvsModify.pdf', bbox_inches='tight')
#plt.savefig('H6Chain_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()
'''
plt.figure(figsize=(8, 6))
plt.plot(r3, adapt3, label='Without cutting operators', color='blue', linestyle='--', marker = 's', markersize=7)
plt.plot(r3, modi3, label='With cutting operators', color='orange', linestyle='-.', marker='o', markersize=5)
plt.show()
'''
