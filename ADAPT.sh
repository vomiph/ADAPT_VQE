#!/bin/bash

#SBATCH --job-name=H4hf_grad-5_r05_30  ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H4/ADAPT_H4_HF_r05_30_norm1e-4_gtol-5_output.out          ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H4/ADAPT_H4_HF_r05_30_norm1e-4_gtol-5_error.err             ### Standard error file
#SBATCH --partition=normal             ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node
#SBATCH --cpus-per-task=4            ### Number of CPU cores per task
#SBATCH --mem-per-cpu=5000

start=$(date +%s)
# input-file/code trong đường dẫn /home
INPUT_FILE="/home/vmphuoc/VQE/ADAPT_main.py"
# Ghi output trực tiếp ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H4/$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/ADAPT_H4_HF_r05_30_norm1e-4_gtol-5_result.txt"

# ====================================================================#
# LƯU Ý: 2 DÒNG COMMAND NÀY LÀ BẮT BUỘC PHẢI CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module như bình thường

module load python3.10
source ~/venvs3.10/bin/activate

export PYTHONPATH="$PYTHONPATH":/share/installs/pyCMF
export OMP_NUM_THREADS=3

#Compile/run code
python $INPUT_FILE > $OUTPUT_FILE

echo "Job hoàn tất."
echo "Output đã được ghi trực tiếp vào: $OUTPUT_FILE"

#Ket thuc dem gio
end=$(date +%s)

runtime=$((end - start))

hours=$((runtime / 3600))
minutes=$(((runtime % 3600) / 60))
seconds=$((runtime % 60))

printf "Thời gian: %02d:%02d:%02d (giờ:phút:giây)\n" $hours $minutes $seconds
