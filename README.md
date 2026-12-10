# pCNF-QBC

Progressive CNF-QBC (pCNF-QBC) selects atomic configurations for labeling and fine-tuning machine learning interatomic potentials. A continuous normalizing flow (CNF) estimates which configurations are rare under the distribution learned from the selected structures. A committee of four MACE potentials ranks these candidates by force disagreement, and VASP supplies the reference label for the next selected structure. As the labeled set grows, the committee scores a progressively larger fraction of the remaining pool. Each committee member is fine-tuned from a pretrained MACE model on its own bootstrap sample of the labeled structures. After each new label, the members and the CNF continue training from their previous parameters. Once the target number of structures is labeled, the workflow fine-tunes the final potential on all of them.

## Repository layout

| Code | Purpose |
| --- | --- |
| [workflow/pcnf_qbc.py](workflow/pcnf_qbc.py) | Run progressive CNF screening and query by committee (QBC). |
| [workflow/cnf.py](workflow/cnf.py) | Select the remaining configuration with the highest CNF negative log likelihood at each round. |
| [workflow/fps.sh](workflow/fps.sh) and [workflow/fps_qbc.sh](workflow/fps_qbc.sh) | Run farthest point sampling (FPS) in MACE feature space, alone or followed by committee ranking. |
| [src/](src/) | Train a PaiNN-based CNF, estimate likelihoods, sample structures, and check ranking consistency. |
| [Pt13/minima_hopping/code/](Pt13/minima_hopping/code/) | Search for Pt₁₃ cluster minima. The driver takes a MACE potential (`--model`) and annotated reference structures (`--references`), and uses DScribe and NetworkX for structural comparisons. |
| [H2O/NPT.py](H2O/NPT.py) and [H2O/NVT.py](H2O/NVT.py) | Run liquid-water molecular dynamics with LAMMPS and MACE. Supply `--structure` and `--model`. Use `--prepare-only` to write the simulation inputs. |

Supply structure files and MACE weights locally. The `datas/` and `mace-models/` directories under either system are excluded from Git.

## Run pCNF-QBC

Run the commands below from the repository root. The CNF and committee workflows use PyTorch, PyTorch Geometric, Lightning, `mace-torch`, ASE, `matscipy`, NumPy, SciPy, PyYAML, Loguru, and tqdm. GPU acquisition uses Slurm and VASP. The [Slurm launcher](workflow/utils/cnf_qbc_slurm.py) and [VASP launcher](workflow/utils/cnf_qbc_vasp.sh) contain site-specific account, partition, and environment settings. Adapt these to your cluster before submitting jobs.

```bash
cp workflow/configs/pcnf_qbc.example.yaml pcnf_qbc.yaml
```

Edit `pcnf_qbc.yaml` to set the inputs and destinations for your run.

| Setting | What to supply |
| --- | --- |
| `pool_xyz` | An ASE-readable extended XYZ file with a nonzero simulation cell for every geometry. Set `cnf.pbc` to match the pool and `cnf.num_elements` to cover its largest atomic number. |
| `vasp` | Paths to `INCAR`, `KPOINTS`, and `POTCAR`, plus the VASP executable and module for your system. |
| `mace.foundation_model`, `mace.e0s` | A local MACE foundation model, and isolated-atom energies at the reference level of theory for every element in the pool. The other `mace` settings apply to both the committee and the final potential. |
| `final` | The number of epochs and the validation set for fine-tuning the final potential. |
| `workdir`, `output_xyz` | A run directory and the destination for the selected, labeled structures. |
| `target_size`, `schedule` | The total number of labeled structures, including the initial selection, and the schedule for widening the candidate pool. |

The example keeps the 5% of remaining structures with the highest CNF negative log likelihood while the labeled set has at most 64 structures. The fraction then increases with labeled set size and reaches 100% at 256. The example's `target_size` of 128 stops partway through this schedule.

```bash
python workflow/pcnf_qbc.py --config pcnf_qbc.yaml --dry-run
python workflow/pcnf_qbc.py --config pcnf_qbc.yaml --submit
```

The dry run checks the local inputs and previews the candidate counts on the CPU. Submission requests one GPU for the main workflow and a separate four-GPU allocation for committee scoring and training. The workflow writes the selected configurations with reference energies and forces to `output_xyz`, their pool indices and selection order to a sibling `.indices.csv` file, and the fine-tuned potential to a sibling `.model` file. The [example configurations](workflow/configs/) also cover CNF-only and FPS-QBC selection.

## Train and score a standalone CNF

To fit the density model directly to a set of structures, save a `train.yaml` with the following fields. Use `pbc: true` for a fully periodic dataset.

```yaml
data_path: /path/to/structures.xyz
out_root: /path/to/cnf-runs
pbc: false
batch_size: 4
```

```bash
python src/train.py --config train.yaml
python src/estimate.py nll --ckpt /path/to/run/checkpoints/last.ckpt \
  --xyz /path/to/candidates.xyz --out scored.xyz
```

Training creates a timestamped directory under `out_root`. Use its `checkpoints/last.ckpt` for scoring. To continue from the parameters of an earlier fit, set `init_checkpoint` to its `checkpoints/last.ckpt`. The output XYZ contains `nll`, `nll_per_atom`, and `bpd` (bits per dimension) for each structure.
