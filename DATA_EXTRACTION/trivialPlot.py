import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()


r1 = df.iloc[0:157, 0]
modi1 = df.iloc[0:157, 1]
norm_modi1 = df.iloc[0:157, 2]

r2 = df.iloc[0:154, 3]
modi2 = df.iloc[0:154, 4]
norm_modi2 = df.iloc[0:154, 5]

r3 = df.iloc[0:154, 6]
modi3 = df.iloc[0:154, 7]
norm_modi3 = df.iloc[0:154, 8]

r4 = df.iloc[0:154, 9]
modi4 = df.iloc[0:154, 10]  
norm_modi4 = df.iloc[0:154, 11]
'''
r5 = df.iloc[0:101, 24]
fci5 = df.iloc[0:101, 25]  
adapt5 =  df.iloc[0:101, 26]
norm_adapt5 = df.iloc[0:101, 27]
modi5 = df.iloc[0:101, 28]  
norm_modi5 = df.iloc[0:101, 29]

r6 = df.iloc[0:79, 30]
fci6 = df.iloc[0:79, 31]   
adapt6 =  df.iloc[0:79, 32]
norm_adapt6 = df.iloc[0:79, 33]
modi6 = df.iloc[0:79, 34]  
norm_modi6 = df.iloc[0:79, 35]

r7 = df.iloc[0:121, 36]
fci7 = df.iloc[0:121, 37]   
adapt7 = df.iloc[0:121, 38]
norm_adapt7 = df.iloc[0:121, 39]
modi7 = df.iloc[0:121, 40]  
norm_modi7 = df.iloc[0:121, 41]

r8 = df.iloc[0:97, 42]
fci8 = df.iloc[0:97, 43]
adapt8 = df.iloc[0:97, 44]
norm_adapt8 = df.iloc[0:97, 45]
modi8 = df.iloc[0:97, 46]
norm_modi8 = df.iloc[0:97, 47]
'''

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
Newthreshold1 = []
for i in range(len(r1)):
    Newthreshold1.append(1e-5)
Newthreshold2 = []
for i in range(len(r2)):
    Newthreshold2.append(1e-5)
Newthreshold3 = []
for i in range(len(r3)):
    Newthreshold3.append(1e-5)
Newthreshold4 = []
for i in range(len(r4)):
    Newthreshold4.append(1e-5)
'''
threshold5 = []
for i in range(len(r5)):
    threshold5.append(1e-4)
threshold6 = []
for i in range(len(r6)):
    threshold6.append(1e-4)
threshold7 = []
for i in range(len(r7)):
    threshold7.append(1e-4)
threshold8 = []
for i in range(len(r8)):
    threshold8.append(1e-4) 
'''

size_ticks = 30
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(30, 25))
fig.supylabel('Norm Value', fontsize=50, x=-0.01)
fig.supxlabel('Iteration', fontsize=50, y=-0.01)
for ax in axes.flat:
    # Kích hoạt định dạng số khoa học
    formatter = ticker.ScalarFormatter(useMathText=True) 
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, -3)) # Cố định số mũ là -3
    
    ax.yaxis.set_major_formatter(formatter)
    
    # Điều chỉnh font size cho các con số (ticks)
    ax.tick_params(axis='y', labelsize=15)
#axes[0, 0].plot(r1, norm_adapt1, label='Without cutting operators', color='blue', marker = 's', markersize=7) 
axes[0, 0].plot(r1, norm_modi1, label='With cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5) 
axes[0, 0].plot(r1, threshold1, label='Old Threshold (1e-4)', color='green', linestyle='-', markersize=7)
axes[0,0].plot(r1, Newthreshold1, label='New Threshold (1e-5)', color='red', linestyle='-', markersize=7)
axes[0, 0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0,0].tick_params(axis='both', labelsize=size_ticks)
vals00 = [0.0001, 0.0003, 0.0005, 0.0007]
axes[0,0].set_yticks(vals00)
axes[0,0].set_yticklabels([r'$1 . 10^{-4}$', r'$3 . 10^{-4}$', 
                            r'$5 . 10^{-4}$', r'$7 . 10^{-4}$'], fontsize=35)
#axes[0,0].set_xticks()
#axes[0,0].set_yticks()
#subax0 = axes[0, 0].twinx()
#subax0.plot(r6, adapt6, label='E_adapt', color='darkblue')
#subax0.plot(r6, modi6, label='E_modify', color='darkorange')

#axes[0, 1].plot(r2, norm_adapt2, label='Without cutting operators', color='blue', linestyle='--', marker = 's', markersize=7)
axes[0, 1].plot(r2, norm_modi2, label='With cutting operators', color='orange', linestyle='-.', marker='o', markersize=5)
axes[0, 1].plot(r2, threshold2, label='Old Threshold (1e-4)', color='green', linestyle='-', markersize=7)
axes[0, 1].plot(r2, Newthreshold2, label='New Threshold (1e-5)', color='red', linestyle='-', markersize=7)
axes[0, 1].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0,1].legend(loc='best', fontsize=40)
axes[0,1].tick_params(axis='both', labelsize=size_ticks)
vals01 = [0.0001, 0.0003, 0.0005, 0.0007, 0.0009]
axes[0,1].set_yticks(vals01)
axes[0,1].set_yticklabels([r'$1 . 10^{-4}$', r'$3 . 10^{-4}$', 
                            r'$5 . 10^{-4}$', r'$7 . 10^{-4}$', r'$9 . 10^{-4}$'], fontsize=35)
#axes[0,1].set_xticks(fontsize=15)
#axes[0,1].set_yticks(fontsize=15)

#axes[1, 0].plot(r3, norm_adapt3, label='Norm Modify - Norm Adapt', color='blue', marker='s', markersize=7)
axes[1,0].plot(r3, norm_modi3, label='Without cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5)
axes[1,0].plot(r3, threshold3, label='Old Threshold (1e-4)', color='green', linestyle='-', markersize=7)
axes[1,0].plot(r3, Newthreshold3, label='New Threshold (1e-5)', color='red', linestyle='-', markersize=7)
axes[1,0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[1,0].tick_params(axis='both', labelsize=size_ticks)
vals10 = [0.0001, 0.0003, 0.0005, 0.0007, 0.0009, 0.0011, 0.0013]
axes[1,0].set_yticks(vals10)
axes[1,0].set_yticklabels([r'$1 . 10^{-4}$', r'$3 . 10^{-4}$', 
                            r'$5 . 10^{-4}$', r'$7 . 10^{-4}$', r'$9 . 10^{-4}$', r'$11 . 10^{-4}$', r'$13 . 10^{-4}$'], fontsize=35)
#axes[1,0].set_xticks(fontsize=15)
#axes[1,0].set_yticks(fontsize=15)

#axes[1,1].plot(r4, norm_adapt4, label='Norm Modify - Norm Adapt', color='blue', marker='s', markersize=7)
axes[1,1].plot(r4, norm_modi4, label='Without cutting operators', color='orange', linestyle='--', marker = 'o', markersize=5)
axes[1,1].plot(r4, threshold4, label='Old Threshold (1e-4)', color='green', linestyle='-', markersize=7)
axes[1,1].plot(r4, Newthreshold4, label='New Threshold (1e-5)', color='red', linestyle='-', markersize=7)
axes[1,1].grid(True, which='both', linestyle=':', alpha=0.5)    
axes[1,1].tick_params(axis='both', labelsize=size_ticks)
vals11 = [0.0001, 0.0003, 0.0005, 0.0007, 0.0009, 0.0011]
axes[1,1].set_yticks(vals11)
axes[1,1].set_yticklabels([r'$1 . 10^{-4}$', r'$3 . 10^{-4}$', 
                            r'$5 . 10^{-4}$', r'$7 . 10^{-4}$', r'$9 . 10^{-4}$', r'$11 . 10^{-4}$'], fontsize=35)
#axes[1,1].set_xticks(fontsize=15)
#axes[1,1].set_yticks(fontsize=15)
#plt.xticks(r)
#plt.yticks(np.arange(-0.01, 0.01, 0.002))  # Điều chỉnh khoảng cách giữa các tick trên trục y

plt.tight_layout()
plt.savefig('Threshold1e-5_NormOverview_plot_H6_r20_r215_r25_r265.pdf', bbox_inches='tight')
#plt.savefig('Norm_H6Chain_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()
'''
plt.figure(figsize=(8, 6))
plt.plot(r3, adapt3, label='Without cutting operators', color='blue', linestyle='--', marker = 's', markersize=7)
plt.plot(r3, modi3, label='With cutting operators', color='orange', linestyle='-.', marker='o', markersize=5)
plt.show()
'''
