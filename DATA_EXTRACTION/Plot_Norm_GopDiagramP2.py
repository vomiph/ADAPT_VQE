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

r1 = df.iloc[85:186, 0]
fci1 = df.iloc[85:186, 1]
adapt1 =  df.iloc[85:186, 2]
norm_adapt1 = df.iloc[85:186, 3]
modi1 = df.iloc[85:186, 4]
norm_modi1 = df.iloc[85:186, 5]

r2 = df.iloc[85:193, 6]
fci2 = df.iloc[85:193, 7]
adapt2 =  df.iloc[85:193, 8]
norm_adapt2 = df.iloc[85:193, 9]
modi2 = df.iloc[85:193, 10]
norm_modi2 = df.iloc[85:193, 11]

threshold = []
for i in range(len(r1)):
    threshold.append(1e-4)
threshold2 = []
for i in range(len(r2)):
    threshold2.append(1e-4)

molecule = 'H6Chain'
bondlength = 225245
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(40,25))
linewidth = 3
axes[0, 0].plot(r1, norm_adapt1, label='Without operator elimination', color='blue', linestyle='--', marker = 's', markersize=20, linewidth = linewidth) 
axes[0, 0].plot(r1, norm_modi1, label='With operator elimination', color='orange', linestyle='--', marker='o', markersize=15, linewidth = 2) 
axes[0, 0].plot(r1, threshold, color='green', linestyle='-', markersize=10, linewidth = 5)
axes[0, 0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0, 0].set_ylabel('Norm Value', labelpad=30, fontsize=55)
axes[0, 0].set_xticks([])
grid_locations = np.linspace(90, 190, 6)
axes[0, 0].set_xticks(grid_locations)
axes[0, 0].tick_params(axis='x',which='both', bottom = False,top = False, labelbottom=False) 
axes[0, 0].tick_params(axis='y',which='major', labelsize=45, width=2, length=10)                                          
handles0, labels0 = axes[0, 0].get_legend_handles_labels()

vals0 = [0, 3e-4, 6e-4, 9e-4]
axes[0, 0].set_yticks(vals0)
axes[0, 0].set_yticklabels([r'$0$', r'$3 \times 10^{-4}$', r'$6 \times 10^{-4}$', r'$9 \times 10^{-4}$'], fontsize=45) 


axes[0, 1].plot(r2, norm_adapt2, label='Without operator elimination', color='blue', linestyle='--', marker = 's', markersize=20, linewidth = linewidth)
axes[0, 1].plot(r2, norm_modi2, label='With operator elimination', color='orange', linestyle='--', marker = 'o', markersize=15, linewidth = 2)
axes[0, 1].grid(True, which='both', linestyle=':', alpha=0.5)
grid_locations = np.linspace(90, 190, 6)
axes[0, 1].set_xticks(grid_locations)
axes[0, 1].tick_params(axis='x',which='both', bottom = False,top = False, labelbottom=False)
axes[0, 1].tick_params(axis='y',which='major', labelsize=40, width=2, length=10) 
axes[0, 1].plot(r2, threshold2, color='green', linestyle='-', markersize=10, linewidth = 5)

vals_y0 = [0, 3e-4, 6e-4, 9e-4]
axes[0, 1].set_yticks(vals_y0)
axes[0, 1].set_yticklabels([r'$0$', r'$3 \times 10^{-4}$', r'$6 \times 10^{-4}$', r'$9 \times 10^{-4}$'], fontsize=45)



axes[1, 0].plot(r1, adapt1, label='Without operator elimination', color='blue', linestyle='--', marker = 's', markersize=20, linewidth = linewidth) 
axes[1, 0].plot(r1, modi1, label='With operator elimination', color='orange', linestyle='--', marker='o', markersize=15, linewidth = 2) 
#axes[1, 0].plot(r1, threshold, color='green', linestyle='-', markersize=10, linewidth = 5)
axes[1, 0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[1, 0].set_ylabel('E (Hartree)', labelpad=30, fontsize=55)
axes[1, 0].set_xticks([])
grid_locations = np.linspace(90, 190, 6)
axes[1, 0].set_xticks(grid_locations)
axes[1, 0].tick_params(axis='x',which='major', labelsize = 45, width=2, length=10) 
axes[1, 0].tick_params(axis='y',which='major', labelsize=45, width=2, length=10)                                          
handles0, labels0 = axes[1, 0].get_legend_handles_labels()
axes[1, 0].legend(handles0, labels0, loc='best', fontsize=50)

vals_y1 = [-2.968284 , -2.968282, -2.968280, -2.968278 ]
axes[1, 0].set_yticks(vals_y1)
axes[1, 0].set_yticklabels([r'$0$', r'$ 2 \times 10^{-6}$', r'$ 4 \times 10^{-6}$', r'$6 \times 10^{-6}$'], fontsize=45) 
axes[1,0].set_xlabel('Iteration', fontsize=50)
axes[1,0].text(
    0, 1.05,
    r"$-2.968284\,+$",
    transform=axes[1,0].transAxes,
    fontsize=45,
    ha='left',
    va='top'
)

axes[1, 1].plot(r2, adapt2, label='Without operator elimination', color='blue', linestyle='--', marker = 's', markersize=20, linewidth = linewidth)
axes[1, 1].plot(r2, modi2, label='With operator elimination', color='orange', linestyle='--', marker = 'o', markersize=15, linewidth = 2)
axes[1, 1].grid(True, which='both', linestyle=':', alpha=0.5)
axes[1, 1].tick_params(axis='x',which='major', labelsize=40, width=2, length=10)        
axes[1, 1].tick_params(axis='y',which='major', labelsize=40, width=2, length=10) 

vals = [-2.954842, -2.954838, -2.954834, -2.954830]
axes[1, 1].set_yticks(vals)
axes[1, 1].set_yticklabels([r'$0$', r'$4 \times 10^{-6}$', r'$8 \times 10^{-6}$', r'$1.2 \times 10^{-5}$'], fontsize=45)
axes[1,1].text(
    0, 1.05,
    r"$-2.954842\,+$",
    transform=axes[1,1].transAxes,
    fontsize=45,
    ha='left',
    va='top'
)
grid_locations = np.linspace(90, 190, 6)
axes[1, 1].set_xticks(grid_locations)

plt.tight_layout()

axes[1,1].set_xlabel('Iteration', fontsize=50)

plt.savefig(f'NormDiff_{molecule}_r{bondlength:.0f}.pdf', bbox_inches='tight')
#plt.savefig('Norm_H6Chain_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()