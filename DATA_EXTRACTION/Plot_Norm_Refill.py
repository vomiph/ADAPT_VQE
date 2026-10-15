from matplotlib import ticker
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header = None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

iterAdapt = df.iloc[79:200, 0]
iterModify = df.iloc[79:183, 0]
iterRefill1 = df.iloc[79:200, 0]
iterRefill2 = df.iloc[79:200, 0]
iterRefill3 = df.iloc[79:200, 0]
iterRefill4 = df.iloc[79:200, 0]
iterRenew = df.iloc[79:200, 0]
iterthreshold = df.iloc[79:200, 0]

fci = df.iloc[79:200, 1]
fcii = df.iloc[79:183, 1]
adaptNorm = df.iloc[79:200, 3]
adaptEne = df.iloc[79:200, 2]
modifyNorm = df.iloc[79:183, 5]
modifyEne = df.iloc[79:183, 4]
refill02Norm = df.iloc[79:200, 7]
refill02Ene = df.iloc[79:200, 6]
refill03Norm = df.iloc[79:200, 9]
refill03Ene = df.iloc[79:200, 8]
refill025Norm = df.iloc[79:200, 11]
refill025Ene = df.iloc[79:200, 10]
refill022Norm = df.iloc[79:200, 13]
refill022Ene = df.iloc[79:200, 12]
renew022Norm = df.iloc[79:200, 15]
renew022Ene = df.iloc[79:200, 14]
thresholdNorm = []
for i in range(len(iterthreshold)):
    thresholdNorm.append(0.0001)
plt.figure(figsize=(10,10))

a = 1
r = 2.55
if a == 1:
    plt.plot(iterAdapt, adaptNorm,  label='Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    plt.plot(iterModify, modifyNorm, label='Elimination without Refill', color='blue', marker='o', markersize=3)
    plt.plot(iterRefill1, refill02Norm, label='Elimination with Refill (20%)', color='orange', marker='o', markersize=5)
    plt.plot(iterRefill4, refill022Norm, label='Elimination with Refill (22%)', color='brown', marker='x', markersize=3)
    plt.plot(iterRefill3, refill025Norm, label='Elimination with Refill (25%)', color='purple', marker='^', markersize=3)
    #plt.plot(iterRefill2, refill03Norm, label='Elimination with Refill (30%)', color='red', marker='d', markersize=3)
    plt.plot(iterRenew, renew022Norm, label='Elimination with Renew (22%)', color='black', marker='*', markersize=3)
    plt.plot(iterthreshold, thresholdNorm, label='_nolegend_', color='green',  linewidth = 3)

    vals = [1e-4, 3e-4, 5e-4, 7e-4, 9e-4, 1.1e-3]
    plt.yticks(vals)
    labels = [r'$1 \times 10^{-4}$', r'$3 \times 10^{-4}$', 
                            r'$5 \times 10^{-4}$', r'$7 \times 10^{-4}$', r'$9 \times 10^{-4}$', r'$1.1 \times 10^{-3}$']

    plt.xticks(fontsize=25)
    #lt.yticks(fontsize=15)
    plt.yticks(ticks=vals, labels=labels,fontsize=25)
    plt.xlabel('Iteration', fontsize=30)
    plt.ylabel('Norm Value', fontsize=30,labelpad=-20)
    plt.grid(True, which='both', linestyle=':', alpha=0.5)
    plt.legend(loc='best', fontsize=24)
    plt.savefig(f'NormRefill_H6Chain_r{r:.2f}.pdf', bbox_inches='tight')
    plt.show()
else:
    plt.plot(iterAdapt, adaptEne + 2.950441454,  label='Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    plt.plot(iterModify, modifyEne + 2.950441454, label='Elimination without Refill', color='blue', marker='o', markersize=3)
    plt.plot(iterRefill1, refill02Ene + 2.950441454, label='Elimination with Refill (20%)', color='orange', marker='o', markersize=5)
    plt.plot(iterRefill4, refill022Ene + 2.950441454, label='Elimination with Refill (22%)', color='brown', marker='x', markersize=3)
    plt.plot(iterRefill3, refill025Ene + 2.950441454, label='Elimination with Refill (25%)', color='purple', marker='^', markersize=3)
    #plt.plot(iterRefill2, refill03Ene + 2.950441454, label='Elimination with Refill (30%)', color='red', marker='d', markersize=3)
    plt.plot(iterRenew, renew022Ene + 2.950441454, label='Elimination with Renew (22%)', color='black', marker='*', markersize=3)
 
    vals = [0, 0.7e-5, 1.4e-5, 2.1e-5, 2.8e-5, 3.5e-5]
    plt.yticks(vals)
    labels = [r'$0$', r'$0.7 \times 10^{-5}$', 
                            r'$1.4 \times 10^{-5}$', r'$2.1 \times 10^{-5}$', r'$2.8 \times 10^{-5}$', r'$3.5 \times 10^{-5}$']

    

    plt.xticks(fontsize=25)
    plt.yticks(ticks=vals, labels=labels,fontsize=25)
    #plt.yticks(fontsize=15)
    plt.xlabel('Iteration', fontsize=30)
    plt.ylabel('E - $E_{min}$', fontsize=30)
    plt.grid(True, which='both', linestyle=':', alpha=0.5)
    plt.legend(loc='best', fontsize=25)
    plt.savefig(f'EneRefill_H6Chain_r{r:.2f}.pdf', bbox_inches='tight')
    plt.show()


