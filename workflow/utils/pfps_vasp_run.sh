#!/bin/bash
# One VASP 6.6.1 gamma-only single point in CALC_DIR, inside an existing Slurm GPU allocation.
# One MPI rank per GPU in CUDA_VISIBLE_DEVICES, as the shared scripts/run-gpu.sh, but mpirun
# does not bind (--bind-to none): the CPU set comes from the caller's affinity, so several runs
# can share one allocation without stacking on the same cores.
# NCCL_SHM_DISABLE=0: SAI GPU nodes preset NCCL_SHM_DISABLE=1, under which ranks on GPUs from
# different NVLink groups of a 16V100 node hang at their first NCCL collective.
# PFPS_ACC_SYNC=0 drops NVCOMPILER_ACC_SYNCHRONOUS=1 (kept by default, as the pCNF runner).
set -eo pipefail
calc=${1:?usage: pfps_vasp_run.sh CALC_DIR}
cd -- "$calc" || exit 66
[[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} ]] || { echo 'Allocate Slurm GPUs first.' >&2; exit 2; }
for f in INCAR POSCAR KPOINTS POTCAR; do [[ -s $f ]] || { echo "missing $f" >&2; exit 66; }; done
[[ ! -e vasp.exitcode ]] || { echo 'this directory already ran' >&2; exit 67; }
if [[ -z ${MODULEPATH:-} ]]; then unset MODULEPATH_ROOT; source /etc/profile.d/lmod.sh; fi
source /opt/modules/lmod/9.2.4/init/bash
[[ -n ${MODULEPATH:-} ]] || { echo 'MODULEPATH is empty' >&2; exit 65; }
unset VIRTUAL_ENV PYTHONPATH
source /org/sjtu-caoxiaoming/share/opt/vasp/6.6.1/env.sh gpu
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_STACKSIZE=512M
export NCCL_SHM_DISABLE=0
if [[ ${PFPS_ACC_SYNC:-1} == 1 ]]; then export NVCOMPILER_ACC_SYNCHRONOUS=1; else unset NVCOMPILER_ACC_SYNCHRONOUS; fi
unset OMP_DYNAMIC OMP_PLACES OMP_PROC_BIND
ulimit -s unlimited
ranks=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES ranks=$ranks omp=$OMP_NUM_THREADS acc_sync=${NVCOMPILER_ACC_SYNCHRONOUS:-0} cpus=$(taskset -pc $$ | awk '{print $NF}') vasp=$(command -v vasp_gam)"
start=$(date +%s.%N)
status=0
mpirun -np "$ranks" --oversubscribe --bind-to none vasp_gam </dev/null >vasp.stdout 2>&1 || status=$?
end=$(date +%s.%N)
echo "$status" > vasp.exitcode
echo "exit=$status start=$start end=$end"
exit "$status"
