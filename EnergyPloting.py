import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

molecule = 'N2'
E_FILE = molecule + '_energy.txt'
E_FCI_FILE = molecule + '_energy_fci.txt'
OUTPUT_FIG = molecule + '.png'
def energy_plot():
   
    print(f"Bắt đầu vẽ đồ thị từ file '{E_FILE}'và file '{E_FCI_FILE}'")
    
    try:
        dis, e = np.loadtxt(
        E_FILE, 
        unpack=True)
        dis, e_fci = np.loadtxt(
        E_FCI_FILE, 
        unpack=True)
        
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file dữ liệu '{E_FILE}'. Không thể vẽ đồ thị.")
        return
    except pd.errors.EmptyDataError:
        print(f"Lỗi: File '{E_FILE}' rỗng hoặc không có dữ liệu hợp lệ. Không thể vẽ đồ thị.")
        return
    except Exception as e:
        print(f"Lỗi không xác định khi đọc file: {e}")
        return
    
    plt.figure(1, figsize=(10, 6))
    plt.plot(dis,e, color='green', marker = 'o', label = 'ADAPT-VQE')
    plt.plot(dis,e_fci, color='blue', linewidth = 1 ,  label = 'FCI')
    plt.title(f'Năng lượng theo khoảng cách nguyên tử trong phân tử {molecule}')
    plt.xlabel('Distance (Angstrom)')
    plt.ylabel('Energy (Hartree)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG)
    plt.show()
    


if __name__ == "__main__":
    energy_plot()