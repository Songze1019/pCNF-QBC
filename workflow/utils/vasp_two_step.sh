#!/usr/bin/env bash
# One step of a two-step VASP label, run by the label worker inside its four-GPU allocation.
# The allocation shell has exec'd that worker; its exit releases the GPUs.
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_PARTITION:-}" != "16V100" ]]; then
    echo 'Two-step VASP labels require the four-GPU 16V100 label allocation.' >&2
    exit 64
fi
ngpu=$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES:-}")
if [[ "${ngpu}" != "4" ]]; then
    echo "Expected four visible GPUs, got '${CUDA_VISIBLE_DEVICES:-}'" >&2
    exit 64
fi
step_dir="${1:?step directory required}"
wrapper="${2:?site VASP wrapper required}"
cd "${step_dir}"
for output in OUTCAR vasprun.xml OSZICAR vasp.stdout vasp.exitcode; do
    if [[ -e "${output}" ]]; then
        echo "Refusing to overwrite ${step_dir}/${output}" >&2
        exit 73
    fi
done
# Same environment as the revPBE0-D3 labeling campaign's run_inside.sh before its wrapper call. The
# campaign started from a login shell, where /etc/profile.d/lmod.sh had already set MODULEPATH; a
# supervisor started from non-interactive ssh has none, and the wrapper's module loads then fail.
set +u
if [[ -z "${MODULEPATH:-}" ]]; then
    unset MODULEPATH_ROOT
    source /etc/profile.d/lmod.sh
fi
source /opt/modules/lmod/9.2.4/init/bash
set -u
if [[ -z "${MODULEPATH:-}" ]]; then
    echo 'MODULEPATH is still empty after the login Lmod setup' >&2
    exit 65
fi
unset VIRTUAL_ENV PYTHONPATH
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=512M NVCOMPILER_ACC_SYNCHRONOUS=1
unset OMP_DYNAMIC OMP_PLACES OMP_PROC_BIND
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp TEMPDIR=/tmp
ulimit -s unlimited
sha256sum "${wrapper}" >wrapper.sha256
echo "job=${SLURM_JOB_ID} gpus=${CUDA_VISIBLE_DEVICES} wrapper=${wrapper}"
set +e
bash "${wrapper}" gam </dev/null >vasp.stdout 2>&1
status=$?
set -e
printf '%s\n' "${status}" >vasp.exitcode
exit "${status}"
