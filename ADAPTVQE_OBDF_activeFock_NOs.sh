#!/bin/bash

#SBATCH --job-name=H4_actF_NOs_ccpvdz_r15_30 ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H4_OBDF_actF_NOs/H4_actFock_NOs_ccpvdz_r15_30_step01_output.out          ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H4_OBDF_actF_NOs/H4_actFock_NOs_ccpvdz_r15_30_step01_error.err             ### Standard error file
#SBATCH --partition=normal             ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node 
#SBATCH --cpus-per-task=2            ### Number of CPU cores per task
#SBATCH --mem-per-cpu=4000

start=$(date +%s)
# input-file/code trong du?ng d?n /home
INPUT_FILE="/home/vmphuoc/VQE/ADAPTVQE_OBDF_activeFock_NOs.py"
# Ghi output tr?c ti?p ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H4_OBDF_actF_NOs/$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/H4_actFock_NOs_ccpvdz_r15_30_result.txt"

# ====================================================================#
# LUU Ý: 2 DÒNG COMMAND NÀY LÀ B?T BU?C PH?I CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module nhu bình thu?ng

module load python3.10
source ~/venvs3.10/bin/activate

export PYTHONPATH="$PYTHONPATH":/share/installs/pyCMF
export OMP_NUM_THREADS=3

#Compile/run code
python $INPUT_FILE > $OUTPUT_FILE

echo "Job hoàn t?t."
echo "Output dã du?c ghi tr?c ti?p vào: $OUTPUT_FILE"

#Ket thuc dem gio
end=$(date +%s)

runtime=$((end - start))

hours=$((runtime / 3600))
minutes=$(((runtime % 3600) / 60))
seconds=$((runtime % 60))

printf "Th?i gian: %02d:%02d:%02d (gi?:phút:giây)\n" $hours $minutes $seconds
