#!/bin/bash 
#SBATCH -o slurm_sim_temporal_run1_%a.out
#SBATCH -e slurm_sim_temporal_run1_%a.err
#SBATCH -p youlab-gpu
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --mail-type=ALL
source activate pytorch_PA_patternprediction
cd /hpc/dctrl/ks723/Video_generation
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
python sim_multistep_train.py