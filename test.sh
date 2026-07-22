#!/bin/bash

#SBATCH --job-name=FCI_H6_6o_new     ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H6/test_FCI_H6_6o_NEW_output.out          ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H6/test_FCI_H6_6o_NEW_error.err             ### Standard error file
#SBATCH --partition=Bigmem             ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node
#SBATCH --cpus-per-task=12           ### Number of CPU cores per task
#SBATCH --mem-per-cpu=5000


# input-file/code trong du?ng d?n /home
INPUT_FILE="/home/vmphuoc/VQE/test.py"
# Ghi output tr?c ti?p ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H6/$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/test_FCI_H6_6o_NEW_result.txt"

# ====================================================================#
# LUU Ý: 2 DÒNG COMMAND NÀY LÀ B?T BU?C PH?I CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module nhu bình thu?ng

module load python3.9
source ~/venvs3.9/bin/activate

export PYTHONPATH="$PYTHONPATH":/share/installs/pyCMF
export OMP_NUM_THREADS=6

#Compile/run code
python $INPUT_FILE > $OUTPUT_FILE

echo "Job hoàn t?t."
echo "Output dã du?c ghi tr?c ti?p vào: $OUTPUT_FILE"
