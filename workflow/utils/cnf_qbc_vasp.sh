#!/usr/bin/env bash
# Child of the long-lived Python workflow, not a separate resource allocation.
# The allocation shell has already exec'd that workflow; its exit releases GPUs.
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_PARTITION:-}" != "4V100" ||
      "${SLURM_GPUS_ON_NODE:-0}" != "1" || "${SLURM_NTASKS:-1}" != "1" ]]; then
    echo 'VASP requires the one-GPU, one-rank 4V100 main allocation.' >&2
    exit 64
fi
case_dir="${1:?calculation directory required}"
vasp_module="${2:?explicit VASP module required}"
vasp_binary="${3:?VASP binary required}"
cd "${case_dir}"
for output in OUTCAR vasprun.xml vasp.stdout vasp.stderr vasp.exitcode; do
    if [[ -e "${output}" ]]; then
        echo "Refusing to overwrite ${case_dir}/${output}" >&2
        exit 73
    fi
done
# Match the supplied Pt13 reference runner and retain the site's EXIT cleanup.
set +u
if [[ -r /etc/profile.d/lmod.sh ]]; then
    source /etc/profile.d/lmod.sh
elif [[ -r /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
elif ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
export SLURM_NTASKS="${SLURM_NTASKS:-1}"
source /opt/sai_config/mps_mapping.d/4V100.bash
module load "${vasp_module}"
set -u
export OMP_STACKSIZE=512M
export OMP_THREAD_LIMIT=8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
vasp_bin="$(command -v "${vasp_binary}")"
mpi_bin="$(command -v mpirun)"
sha256sum "${vasp_bin}" >executable.sha256
echo "job=${SLURM_JOB_ID} module=${vasp_module} binary=${vasp_bin} threads=${OMP_NUM_THREADS} map=${MAP_OPT}"
set +e
/usr/bin/time -v -o vasp.time \
    "${mpi_bin}" -np 1 --map-by "${MAP_OPT}" "${vasp_bin}" \
    </dev/null >vasp.stdout 2>vasp.stderr
vasp_status=$?
set -e
printf '%s\n' "${vasp_status}" >vasp.exitcode
exit "${vasp_status}"
