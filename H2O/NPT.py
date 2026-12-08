#!/usr/bin/env python3
"""Run one water NPT trajectory with LAMMPS/MACE; NVT.py shares this implementation."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/home/huosongze/.fairchem/bin/python'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def step_count(ps, dt):
    n = ps / dt
    if not math.isfinite(n) or n <= 0 or not math.isclose(n, round(n), rel_tol=0, abs_tol=1e-7):
        raise ValueError('Durations must be positive integer multiples of the time step')
    return round(n)


def lammps_input(p):
    """The same water force field and output schedule in both ensembles."""
    temp, dt = p['temperature_K'], p['timestep_ps']
    stride, thermo = p['dump_steps'], p['thermo_steps']
    n = p['n_waters']
    potential = p['potential']
    if any(x in potential for x in ['"', '\n', '$']):
        raise ValueError('Model path contains unsupported LAMMPS characters')
    text = f'''# {p['ensemble']}: {n} flexible waters, temperature {temp:g} K
units metal
atom_style atomic
boundary p p p
atom_modify map yes
newton on
read_data system.data
mass 1 15.9994
mass 2 1.00794
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
pair_style mliap unified "{potential}" 0
pair_coeff * * O H
timestep {dt:g}
group oxygen type 1
group hydrogen type 2
compute ohcoord oxygen coord/atom cutoff 1.25 2
compute hocoord hydrogen coord/atom cutoff 1.25 1
variable obad atom "c_ohcoord != 2"
variable hbad atom "c_hocoord != 1"
compute obadcount oxygen reduce sum v_obad
compute hbadcount hydrogen reduce sum v_hbad
variable obadfrac equal c_obadcount/{n}
variable hbadfrac equal c_hbadcount/{2*n}
variable densitynow equal density
variable halfbox equal 0.5*ternary(lx<ly,ternary(lx<lz,lx,lz),ternary(ly<lz,ly,lz))
variable temperaturenow equal temp
thermo {thermo}
thermo_style custom step time temp press density vol pe ke etotal lx ly lz
thermo_modify flush yes lost error format float %20.12g
min_style cg
minimize 1.0e-4 1.0e-2 500 5000
reset_timestep 0
velocity all create {temp:g} {p['seed']} mom yes rot yes dist gaussian
fix monitor all ave/time {thermo} 1 {thermo} v_obadfrac v_hbadfrac v_densitynow v_halfbox v_temperaturenow file monitor.dat
restart {step_count(10,dt)} restart.latest.1 restart.latest.2
'''
    if p['ensemble'] == 'NPT':
        text += f'fix thermostat all nvt temp {temp:g} {temp:g} 0.1 tchain 3\n'
        first = p['nvt_preparation_steps']
    else:
        text += f'fix integrate all nve\nfix thermostat all temp/csvr {temp:g} {temp:g} 0.1 {p["seed"]+1000}\n'
        first = p['equilibration_steps']
    text += f'run {stride}\ndump trajectory all custom {stride} trajectory.lammpstrj id type x y z\ndump_modify trajectory sort id\n'
    if first > stride:
        text += f'run {first-stride}\n'
    if p['ensemble'] == 'NPT':
        pressure = p['pressure_bar']
        text += (f'unfix thermostat\nfix barostat all npt temp {temp:g} {temp:g} 0.1 '
                 f'iso {pressure:g} {pressure:g} 1 tchain 3 pchain 3 mtk yes\n'
                 f'run {p["equilibration_steps"]}\n')
    return text + (f'write_restart equilibrated.restart\nwrite_data equilibrated.data\n'
                   f'run {p["production_steps"]}\nwrite_restart production_final.restart\nwrite_data production_final.data\n')


def read_structure(path, frame=0, density=None):
    import numpy as np
    from ase.io import read
    if path.suffix == '.data':
        atoms = read(path, format='lammps-data', atom_style='atomic', Z_of_type={1:8,2:1})
    else:
        atoms = read(path, index=frame)
    oxygen, hydrogen = np.where(atoms.numbers == 8)[0], np.where(atoms.numbers == 1)[0]
    if not len(oxygen) or len(hydrogen) != 2*len(oxygen) or len(atoms) != 3*len(oxygen):
        raise ValueError('Input must be a water structure containing only H and O')
    cell = atoms.cell.array
    if not np.isfinite(atoms.positions).all() or not np.isfinite(cell).all():
        raise ValueError('Nonfinite coordinates or cell')
    if not np.allclose(cell, np.diag(np.diag(cell))) or np.any(np.diag(cell) <= 0):
        raise ValueError('Provide a periodic orthorhombic cell (e.g. extxyz or LAMMPS .data)')
    if not atoms.pbc.all():
        raise ValueError('Input must have periodic boundaries in all three directions')
    if density is not None:
        lengths = np.diag(cell)
        delta = atoms.positions[hydrogen,None,:] - atoms.positions[None,oxygen,:]
        delta -= lengths*np.rint(delta/lengths)
        distances = np.linalg.norm(delta,axis=2)
        owner = distances.argmin(axis=1)
        if np.any(distances[np.arange(len(hydrogen)),owner] > 1.3) or not np.all(np.bincount(owner,minlength=len(oxygen)) == 2):
            raise ValueError('Cannot assign two bonded H per O for molecular density scaling')
        volume = len(oxygen)*(15.9994+2*1.00794)*1.66053906660/density
        scale = (volume/atoms.get_volume())**(1/3)
        centers = (atoms.positions[oxygen] % lengths)*scale
        bonds = delta[np.arange(len(hydrogen)),owner]
        atoms.positions[oxygen] = centers
        atoms.positions[hydrogen] = centers[owner]+bonds
        atoms.set_cell(cell*scale)
    return atoms, len(oxygen)


def copy_input(source, project, role):
    """Keep one content-addressed input copy per project, shared by its trajectories."""
    directory = project/'inputs';directory.mkdir(exist_ok=True)
    target = directory/f'{role}-{sha256(source)[:16]}{source.suffix}'
    if target.exists():
        if sha256(target) != sha256(source):
            raise ValueError(f'Input snapshot mismatch: {target}')
    else:
        shutil.copyfile(source,target)
    return target


def prepare(args, ensemble):
    from ase.io import write
    structure, model = args.structure.resolve(), args.model.resolve()
    if not structure.is_file() or not model.is_file():
        raise FileNotFoundError('Both --structure and --model must exist')
    if model.suffix not in ['.model','.pt']:
        raise ValueError('Use a native MACE .model or exported ML-IAP .pt model')
    for name in [args.project,args.name or 'default']:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name):
            raise ValueError('Project/name may contain letters, numbers, dots, hyphens and underscores')
    if not 0 < args.seed < 899999000:
        raise ValueError('Seed must be between 1 and 899998999')
    for value in [args.temperature,args.timestep_fs,args.interval_fs,args.production_ps,args.equilibration_ps]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Temperature, time step, durations and output interval must be positive')
    if ensemble == 'NPT' and not math.isfinite(args.pressure):
        raise ValueError('Pressure must be finite')
    if ensemble == 'NVT' and args.density is not None and (not math.isfinite(args.density) or args.density <= 0):
        raise ValueError('Density must be positive')
    atoms, n = read_structure(structure,args.frame,args.density if ensemble=='NVT' else None)
    project = ROOT/'runs'/args.project
    label = args.name or re.sub(r'[^A-Za-z0-9_.-]','_',model.stem).replace('.model-mliap_lammps','')
    folder = project/ensemble.lower()/label/f'seed-{args.seed}'
    dt = args.timestep_fs/1000
    p = dict(ensemble=ensemble,n_waters=n,temperature_K=args.temperature,timestep_ps=dt,seed=args.seed,
             dump_steps=step_count(args.interval_fs/1000,dt),thermo_steps=step_count(.05,dt),
             equilibration_steps=step_count(args.equilibration_ps,dt),production_steps=step_count(args.production_ps,dt),
             nvt_preparation_steps=step_count(args.nvt_preparation_ps,dt) if ensemble=='NPT' else 0,
             pressure_bar=args.pressure if ensemble=='NPT' else None,
             density_g_cm3=args.density if ensemble=='NVT' else None,head=args.head,
             structure_source=str(structure),structure_source_sha256=sha256(structure),frame=args.frame,
             model_source=str(model),model_source_sha256=sha256(model),native_model=model.suffix=='.model')
    for key in ['equilibration_steps','production_steps','nvt_preparation_steps']:
        if p[key] % p['dump_steps'] or p[key] % p['thermo_steps']:
            raise ValueError('Stage durations must align with trajectory and thermo output intervals')
    first = p['nvt_preparation_steps'] if ensemble=='NPT' else p['equilibration_steps']
    if first < p['dump_steps']:
        raise ValueError('First equilibration must contain at least one output interval')
    p['production_start_step'] = p['nvt_preparation_steps']+p['equilibration_steps']
    p['end_step'] = p['production_start_step']+p['production_steps']
    # No per-experiment configuration files or model lists are needed.
    if folder.exists():
        old = json.loads((folder/'parameters.json').read_text())
        status = json.loads((folder/'status.json').read_text())
        if status['state'] != 'prepared' or any(old.get(k) != v for k,v in p.items()):
            raise FileExistsError(f'Run already exists or parameters changed; choose another --name: {folder}')
        return folder
    project.mkdir(parents=True,exist_ok=True)
    model_copy = copy_input(model,project,'model')
    structure_copy = copy_input(structure,project,'structure')
    p.update(model=str(model_copy),structure=str(structure_copy),
             potential='potential.model-mliap_lammps.pt' if p['native_model'] else str(model_copy))
    text = lammps_input(p)
    folder.mkdir(parents=True)
    write(folder/'system.data',atoms,format='lammps-data',atom_style='atomic',specorder=['O','H'],masses=True)
    (folder/'in.lmp').write_text(text)
    p.update(system_sha256=sha256(folder/'system.data'),input_sha256=sha256(folder/'in.lmp'))
    save_json(folder/'parameters.json',p)
    save_json(folder/'status.json',dict(state='prepared'))
    script = f'''#!/usr/bin/env bash
set -eo pipefail
printf '%s\\n' "${{SLURM_JOB_ID:?}}" > {shlex.quote(str(folder/'job_id.txt'))}
module purge
module load lammps/25jul2025-mace-0.3.15
unset VIRTUAL_ENV PYTHONPATH
export PATH=/opt/apps/conda_env/mace-main/bin:$PATH
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MACE_TIME=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /opt/apps/conda_env/mace-main/bin/python -B {shlex.quote(str(ROOT/'NPT.py'))} --run-prepared {shlex.quote(str(folder))}
'''
    (folder/'launch.sh').write_text(script)
    return folder


def check_monitor(folder, p):
    rows=[]
    path=folder/'monitor.dat'
    if not path.exists():return
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            rows.append([float(x) for x in line.split()[:6]])
    if not rows:return
    if any(not math.isfinite(v) for row in rows for v in row):
        raise RuntimeError('Nonfinite monitor values')
    last=rows[-1]
    if last[5]>1500 or not .5<last[3]<1.5:
        raise RuntimeError('Temperature or density outside water monitor limits')
    if p['ensemble']=='NVT' and abs(last[3]-rows[0][3])>1e-4:
        raise RuntimeError('NVT density changed')
    if last[4]<=0:
        raise RuntimeError('Invalid simulation cell')
    bad=[]
    for row in reversed(rows):
        if max(row[1:3])<=.05:break
        bad.append(row)
    if bad and (bad[0][0]-bad[-1][0])*p['timestep_ps']>=5:
        raise RuntimeError('Coordination anomaly persisted for 5 ps')


def execute(folder):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in ('4V100', '16V100'):
        raise SystemExit('Run inside a 4V100 or 16V100 Slurm allocation with one visible GPU per trajectory')
    gpus=[v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v]
    if len(gpus)!=1:
        raise SystemExit('This script runs one trajectory on one allocated GPU')
    folder=Path(folder).resolve()
    (folder/'job_id.txt').write_text(os.environ['SLURM_JOB_ID']+'\n')
    p=json.loads((folder/'parameters.json').read_text())
    if json.loads((folder/'status.json').read_text())['state']!='prepared':
        raise FileExistsError('Run is not in prepared state')
    for path,digest in [(folder/'system.data',p['system_sha256']),(folder/'in.lmp',p['input_sha256']),
                        (Path(p['model']),p['model_source_sha256'])]:
        if sha256(path)!=digest:raise ValueError(f'Input changed: {path}')
    status=dict(state='running',slurm_job_id=os.environ['SLURM_JOB_ID'],started_unix=time.time())
    save_json(folder/'status.json',status)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    for sig in [signal.SIGTERM, signal.SIGHUP]:
        signal.signal(sig, interrupted)
    process=None
    try:
        if p['native_model']:
            import torch
            loaded=torch.load(p['model'],map_location='cpu',weights_only=False)
            heads=list(getattr(loaded,'heads',[None]));del loaded
            head=p['head']
            if head is None:
                if len(heads)!=1:raise ValueError(f'Multi-head model: select --head from {heads}')
                head=heads[0]
            native=folder/'potential.model';shutil.copyfile(p['model'],native)
            command=[sys.executable,'-m','mace.cli.create_lammps_model',str(native),'--format=mliap','--dtype=float32']
            if head is not None:command+=['--head',str(head)]
            with (folder/'export.log').open('w') as out:
                subprocess.run(command,check=True,stdout=out,stderr=subprocess.STDOUT)
            if not (folder/p['potential']).is_file():raise FileNotFoundError('ML-IAP export did not produce a model')
        command=['lmp','-k','on','g','1','-sf','kk','-pk','kokkos','newton','on','neigh','half','-log','lammps.log','-in','in.lmp']
        with (folder/'lammps.stdout').open('w') as out:
            process=subprocess.Popen(command,cwd=folder,stdout=out,stderr=subprocess.STDOUT)
            while process.poll() is None:
                check_monitor(folder,p);time.sleep(5)
            if process.returncode:raise RuntimeError(f'LAMMPS exited with {process.returncode}')
        check_monitor(folder,p)
        final_step = None
        columns = []
        for line in (folder/'lammps.log').read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == 'Step':
                columns = fields
            elif columns and len(fields) == len(columns):
                try:
                    values = [float(x) for x in fields]
                except ValueError:
                    continue
                final_step = int(values[columns.index('Step')])
        if final_step != p['end_step']:
            raise RuntimeError('MD did not reach the requested final step')
        if not (folder/'production_final.restart').stat().st_size:
            raise RuntimeError('Missing final restart')
        # The generated sequence writes this only after completing every production step.
        if not (folder/'production_final.data').is_file():raise RuntimeError('Missing final structure')
        subprocess.run(['gzip',str(folder/'trajectory.lammpstrj')],check=True)
        status['state']='complete'
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['finished_unix']=time.time();save_json(folder/'status.json',status)


def queued(job):
    import getpass
    result=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%i'],check=True,capture_output=True,text=True)
    return job in result.stdout.split()


def launch(folder):
    command=['srun','--account=sjtu-caoxiaoming','-p','4V100','--gres=gpu:1','--qos=improper-gpu',
             '--pty','bash','-lc','exec bash "$1"','bash',str(folder/'launch.sh')]
    print(shlex.join(command),flush=True)
    if (folder/'allocation.json').exists() or (folder/'job_id.txt').exists():
        raise FileExistsError('Existing allocation record; inspect this run before retrying')
    # Lock prevents two invocations from submitting the same prepared trajectory.
    import fcntl
    with (folder/'launch.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        process=subprocess.Popen(command)
        interrupted=False
        try:
            code=process.wait()
        except BaseException:
            interrupted=True;process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
        finally:
            record=folder/'job_id.txt'
            job=record.read_text().strip() if record.exists() else None
            if job:
                if interrupted and queued(job):subprocess.run(['scancel',job],check=True)
                while queued(job):time.sleep(5)
                subprocess.run(['sacct','-j',job,'--format=JobID,State,ExitCode,Elapsed,AllocTRES'],check=True)
            released=bool(job and not queued(job))
            save_json(folder/'allocation.json',dict(job_id=job,returncode=process.returncode,resources_released=released))
        if code or not released:raise RuntimeError('Run failed or Slurm release could not be verified')
        print(f'Job {job} complete; GPU released.',flush=True)


def main(ensemble='NPT',argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==['--run-prepared']:
        if len(argv)!=2:raise SystemExit('Expected --run-prepared DIRECTORY')
        return execute(argv[1])
    parser=argparse.ArgumentParser(description=f'Run one water {ensemble} trajectory from a structure and MACE model.')
    parser.add_argument('--structure',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True,help='Native .model or exported ML-IAP .pt')
    parser.add_argument('--project',default='water',help='Project directory name under runs/')
    parser.add_argument('--name',help='Optional output label (default: model filename)')
    parser.add_argument('--temperature',type=float,default=298,help='K')
    parser.add_argument('--seed',type=int,default=202608241)
    parser.add_argument('--frame',type=int,default=0,help='Frame index for multi-frame structure files')
    parser.add_argument('--head',help='Required for a multi-head native model')
    parser.add_argument('--timestep-fs',type=float,default=.5)
    parser.add_argument('--interval-fs',type=float,default=25,help='Trajectory output interval')
    parser.add_argument('--production-ps',type=float,default=30)
    parser.add_argument('--equilibration-ps',type=float,default=5 if ensemble=='NPT' else 10)
    if ensemble=='NPT':
        parser.add_argument('--pressure',type=float,default=1,help='bar')
        parser.add_argument('--nvt-preparation-ps',type=float,default=5)
    else:
        parser.add_argument('--density',type=float,help='g/cm3; omitted means keep the input cell')
    parser.add_argument('--prepare-only',action='store_true',help='Write inputs without allocating a GPU')
    args=parser.parse_args(argv)
    folder=prepare(args,ensemble)
    print(folder,flush=True)
    if not args.prepare_only:launch(folder)
    return folder


if __name__=='__main__':main()
