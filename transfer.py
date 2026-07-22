import pandas as pd

def process_and_export_n_columns_to_txt(input_file_path, output_file_path, n, input_sep='\t', output_sep='\t'):
    """
    Đọc một file nguồn, lấy dữ liệu của n cột đầu tiên, và ghi chúng ra một file TXT mới.

    Args:
        input_file_path (str): Đường dẫn đến file TXT/CSV nguồn.
        output_file_path (str): Đường dẫn đến file đầu ra (nên đặt tên là '.txt').
        n (int): Số lượng cột đầu tiên muốn lấy.
        input_sep (str): Ký tự phân tách các cột trong file NGUỒN (mặc định là tab '\t').
        output_sep (str): Ký tự phân tách các cột trong file ĐẦU RA (mặc định là tab '\t').
    
    Returns:
        bool: True nếu quá trình thành công, False nếu thất bại.
    """
    print(f"Bắt đầu xử lý file: {input_file_path}...")
    try:
        # 1. Đọc file vào DataFrame (sử dụng ký tự phân cách của file nguồn)
        df = pd.read_csv(input_file_path, sep=input_sep, engine='python')
        
        # 2. Kiểm tra và chọn n cột đầu tiên
        total_columns = df.shape[1]
        if n <= 0:
            print("Lỗi: Số lượng cột (n) phải lớn hơn 0.")
            return False
        
        columns_to_keep = df.columns[:n]
        df_output = df[columns_to_keep]
        
        # 3. Ghi dữ liệu ra file mới (sử dụng ký tự phân cách đầu ra)
        # Sẽ tạo file .txt với các cột được phân cách bằng tab
        df_output.to_csv(output_file_path, sep=output_sep, index=False)
        
        print(f"\n✅ Đã hoàn thành!")
        print(f"Đã trích xuất thành công {len(columns_to_keep)} cột: {list(columns_to_keep)}")
        print(f"Dữ liệu đã được lưu vào file TXT: {output_file_path}")
        return True
    
    except FileNotFoundError:
        print(f"\n❌ Lỗi: Không tìm thấy file tại đường dẫn: {input_file_path}")
        return False
    except Exception as e:
        print(f"\n❌ Đã xảy ra lỗi trong quá trình xử lý: {e}")
        return False

# --- Ví dụ cách sử dụng để xuất sang file TXT ---

# Cấu hình
file_nguon = 'LiH_ADAPT_7o.txt'          # Tên file nguồn
file_dau_ra = 'Cut_LiH_ADAPT_7o.txt' # Tên file đầu ra (Đuôi .txt)
so_cot_lay = 3                   # Lấy 3 cột đầu tiên

# Gọi hàm để xử lý và xuất ra file TXT
# input_sep='\t' (Giả sử file nguồn dùng Tab)
# output_sep='\t' (Xuất ra file TXT dùng Tab)
process_and_export_n_columns_to_txt(
    input_file_path=file_nguon, 
    output_file_path=file_dau_ra, 
    n=so_cot_lay, 
    input_sep='\t', 
    output_sep='\t' 
)