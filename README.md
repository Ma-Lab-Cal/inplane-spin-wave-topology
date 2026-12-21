# Limits on adiabatic guiding of spin waves in in-plane magnetized films: code and data

Code and data for N. Morrison and E. Y. Ma, *Limits on Adiabatic Guiding of Spin Waves in In-Plane Magnetized Films*.

The repository holds:
- the frequency-domain (FDFD) solver of the linearized LLG equation about an in-plane equilibrium;
- the cross-section (strip) mode solver of a straight waveguide and its thickness-resolved variant, used for the guided
  bands and the band order;
- the topology optimizer with the in-loop geometric rule;
- the bends of Fig. 3 (plain quarter arcs and the bends inverse designed from them, for the backward-volume (BV) and the
  forward-exchange (FE) input), the plain arcs against radius, and the rotating-field waveguide;
- the three-way junction and the bends and junctions used in the time-domain validation;
- the time-domain validation outputs and the data behind the figures, tables and numbers of the Letter and its
  Supplemental Material.

All in-plane devices are etched from a 100-nm yttrium iron garnet (YIG) film magnetized in plane along x. They are
simulated on a 10-nm grid with 350-nm leads. The optimizer, the parameterization and the geometric rule are shared with
the companion repository `fv-spin-wave-inverse-design` (forward-volume devices).

## Layout

```
nmag/                    solver and design-rule package (built on NeuralMag)
  core.py                  absorbing pads, continuous-wave drive and lock-in readout
  freq.py                  FDFD solver of the LLG equation linearized about an out-of-plane equilibrium (operator, block
                           preconditioner, FGMRES, adjoint); freq_ip.py builds on it
  freq_ip.py               FDFD solver for in-plane magnetized films: relaxed in-plane equilibrium (Newton), linearized
                           operator in the tangent basis, adjoint through the equilibrium
  levelset.py              cone (RBF) level-set parameterization
  geomcon.py               minimum-feature penalty (Zhou et al. 2015 indicators)
  minwidth.py              geometric rule (80-nm disk and 40-nm square tests) and its correction
  fabcurv.py               disk structuring elements and curvature tools used by the rule
scripts/fdopt/
  fdopt.py                 optimizer core: design parameterization, continuous, binarization and DRC phases
  fv_lead_scan.py          guided waves of a straight forward-volume waveguide (Fig. 1)
scripts/ipopt/           in-plane devices
  ipcore.py                shared set-up: material, grid, in-plane bias, absorbers, line sources, solver wrapper
  ipbend.py                90-degree bend (device bend151): pure launch of one input wave, readout in the output lead
  arc_opt.py               bends inverse designed from plain quarter arcs of radius R (devices warc<R>c, Fig. 3)
  arc_seed_sweep.py        the plain arcs of arc_opt.py against radius, evaluated only (devices aseedbv, aseedfe)
  ws6_arcs.py              plain constant-width quarter arcs (the instrument of arc_opt.py)
  ipfan.py                 three-way junction (device fan151): one BV input, two MSSW outputs and one BV output
  ipswitch.py              base class of the junction (output-lead calibration)
  iptri.py                 low-field instrument (equilibrium start along the leads), imported by spectrum_ip.py
  fan_baseline.py          reference geometries on the junction instrument (straight waveguide, bend, plain cross)
  spectrum_ip.py           FDFD spectrum of a finished design
  td_ip.py, td_fan.py,     NeuralMag time-domain (nonlinear LLG) checks against FDFD of the bends, the junctions and the
  td_arc.py, td_switch.py  Fig. 3 bends (td_switch.py holds helpers of td_fan.py)
  td3d.py                  thickness-resolved time-domain check of a bend (NZ layers, equilibrium relaxed in 3D)
  fig1_guides.py,          guided waves of straight in-plane waveguides against width, angle and field (line source +
  lowfield_scan.py,        matrix pencil; Fig. 1), with their numpy helpers
  lead_scan.py, fig1_common.py
  pssw_twomode.py          film dispersion with the lowest thickness modes
  fig1_extract.py          collects the guide scans into runs/paper/fig1/fig1_data.json
  modal_ip.py              optional launcher for the Modal cloud (the runs used one A100-80GB per job)
scripts/bendmap/
  rotfield.py              straight waveguide in a bias field rotating by 90 degrees over a length L
scripts/regime/
  strip.py                 cross-section mode solver of an in-plane magnetized strip (CPU)
  film_multi.py            film with several coupled thickness modes
analysis/prl/notes/      cross-section analysis (CPU; each script writes into its data/ folder)
  rotation/                fatbands.py (Fig. 2), connectivity_check.py (band order at fixed k, Table S1),
                           connectivity_bands.py (bands against psi at fixed k), branch_tracking.py (guided waves at
                           fixed frequency, Fig. S1)
  thickness/               film_operating.py (film with coupled thickness modes), guide_check.py with strip_ml.py
                           (waveguide cut into 4 or 8 layers)
  wide/                    wide_rerun.py: fixed-frequency tracking of the edge pair in 1000- and 2000-nm waveguides
                           (with validity_freq.py, validity_map.py, cmt.py, control.py)
  td3d/                    postproc_device.py: summary of the thickness-resolved check
runs/                    data (paths as produced by the scripts)
```

## Designs

Fig. 3 of the Letter (150 mT, channels 6.08 / 6.10 / 6.12 GHz, design region = bounding box of the quarter arc):

| Fig. 3 | Directory | Input | Arc radius | Design region | Reported iterate |
|---|---|---|---|---|---|
| BV, r = 1 um | `runs/paper/fig3m/f3mbv/warc1005c` | backward volume (k < 0) | 1005 nm | 1.21 x 1.21 um | DRC phase, step 10 |
| BV, r = 2 um | `runs/paper/fig3m/f3mbv/warc2005c` | backward volume | 2005 nm | 2.21 x 2.21 um | DRC phase, step 39 |
| BV, r = 3 um | `runs/paper/fig3m/f3mbv/warc3005c` | backward volume | 3005 nm | 3.21 x 3.21 um | DRC phase, step 0 |
| FE, r = 1 um | `runs/paper/fig3m/f3mfe/warc1005c` | forward exchange (k > 0) | 1005 nm | 1.21 x 1.21 um | DRC phase, step 0 |
| FE, r = 2 um | `runs/paper/fig3m/f3mfe/warc2005c` | forward exchange | 2005 nm | 2.21 x 2.21 um | DRC phase, step 0 |
| FE, r = 3 um | `runs/paper/fig3m/f3mfe/warc3005c` | forward exchange | 3005 nm | 3.21 x 3.21 um | DRC phase, step 24 |

Each run starts from its plain arc. The plain arc of Fig. 3(a)-(c) is the step-0 design of the same run, evaluated with
the fields kept (`seed_eval.json`, `seed_fields.npz`); the inverse-designed bend of Fig. 3(d)-(f) is `final.json`,
`final_rho.npy`, `final_fields.npz`. A DRC-phase step 0 is the best design of the continuous phase.

Supplemental Material (designed from a 0.755-um seed arc, or from the plain cross it forms with its mirror image and a
straight waveguide; channels 6.08 / 6.10 / 6.12 GHz, 1.51 x 1.51 um design region):

| Device | Directory | Bias | Used in | Reported iterate |
|---|---|---|---|---|
| Three-way junction | `runs/ipopt/fo1/fan151` | 150 mT | Sec. S4, Fig. S4, Table S2 | DRC phase, step 0 |
| Bend | `runs/ipopt/ipr8/bend151` | 150 mT | Fig. S4(b), Table S2, Sec. S5 (thickness-resolved) | DRC phase, step 34 |
| Bend | `runs/ipopt/rb110/bend151` | 110 mT | Table S2 | DRC phase, step 0 |
| Bend | `runs/ipopt/rb65/bend151` | 65 mT | Table S2 | DRC phase, step 6 |
| Three-way junction | `runs/ipopt/rf110/fan151` | 110 mT | Table S2 | DRC phase, step 16 |
| Three-way junction | `runs/ipopt/rf65/fan151` | 65 mT | Table S2 | DRC phase, step 0 |

Each design directory contains:

| File | Content |
|---|---|
| `config.env` | settings of the run (environment variables of the scripts), one `KEY=VALUE` per line |
| `geom.json` | mesh, design region, leads, ports, material parameters, bias and the lead calibration |
| `seed_eval.json`, `seed_fields.npz` | readout and FDFD fields of the step-0 design (the plain arc); Fig. 3 runs |
| `seed.json`, `seed_binary.npy` | seed description and the seed mask (`nx` x `ny`, True = YIG); other runs |
| `history.json` | one record per iteration: phase, step, objective `J` and physical objective `J_phys`, penalties, violating cells `viol`, readout `res` per channel, timings |
| `run.log` | optimizer log |
| `p*_s_best*.npy` | cone amplitudes of the best design of each phase (`_legal`: the best design that satisfies the rule); other runs |
| `snap_<phase>_<step>.npy` | simulated binary mask every 10 iterations, `np.packbits`; unpack with `np.unpackbits(a)[:nx*ny].reshape(nx, ny)`; other runs |
| `final_s.npy` | cone amplitudes of the reported design; other runs |
| `final_rho.npy` | reported mask on the full mesh (`nx` x `ny`, 10-nm cells; 1 = YIG, 1e-7 = etched) |
| `final.json` | reported design: source iteration, rule violations before and after correction (`viol_before`, `viol`), `J_phys`, readout `res` per channel (transmissions `T`, reflection `R`, loss, modal powers `modes`), incident power `P_inc` |
| `final_fields.npz` | FDFD magnetization phasors of the reported design per channel, complex, shape `(2, nx+1, ny+1)` on the nodes: component along e1 = (-sin th, cos th, 0) (in plane, normal to the equilibrium) and along z; `theta*` is the equilibrium angle th per node |

Channel keys are frequencies in GHz (`6.100`). Transmission keys: `MS` (fundamental mode of the N lead), `N` (all power
into the N lead); in the junction `N`, `E`, `S` are modal and `Nc`, `Ec`, `Sc` calorimetric. `modes` holds the power in
each output-lead mode: `MS` is the fundamental; `S<j>` and `A<j>` are the other even and odd modes, `j` their index in
`calib[<channel>]["out_modes"]` of `geom.json` (wavenumber, edge fraction, share of the fundamental profile). The edge
pair is the two modes with edge fraction above one half.

## Data by paper item

`notes/...` below is `analysis/prl/notes/...`.

| Paper item | Data | Producer |
|---|---|---|
| Fig. 1: film contours, contour regimes and waveguide bands, out of plane and in plane | `runs/paper/fig1/fig1_data.json` (from `raw/` and `pssw_check.json`) | `fig1_guides.py`, `fv_lead_scan.py`, `pssw_twomode.py`, `fig1_extract.py` |
| Fig. 2: bands of a straight 350-nm waveguide at angle psi to 150 mT, static state | `notes/rotation/data/fatbands2_150mT.json` | `fatbands.py` |
| Fig. 3: plain and inverse-designed bends at r = 1, 2, 3 um | `runs/paper/fig3m/f3m{bv,fe}/warc{1005,2005,3005}c/` | `arc_opt.py` |
| Appendix B, Table S1: band order at fixed k | `notes/rotation/data/connectivity.json` | `connectivity_check.py` |
| Sec. S2, fixed wavenumber (band separation at k = 0.5/um) | `notes/rotation/data/connectivity_bands.json` | `connectivity_bands.py` |
| Fig. S1, Sec. S2, fixed frequency | `notes/rotation/data/branch_tracking.json` (and `connectivity_bands.json`) | `branch_tracking.py` |
| Sec. S2, thickness modes | `notes/thickness/data/film_operating.json`, `guide_check.json` | `film_operating.py`, `guide_check.py` |
| Sec. S2, wide waveguides | `notes/wide/data/validity_wide2.json` | `wide_rerun.py` |
| Fig. S2: plain arcs against radius | `runs/paper/fig3m/f3msweep/aseed{bv,fe}/` (`sweep.json`; `geom.json`, `seed_eval.json` per radius) | `arc_seed_sweep.py` |
| Fig. S3: rotating-field waveguide | `runs/paper/bendmap/`: `rot_gpu.json`, `rot_gpu16.json`, `rot_cpu_6p10.json` (150 mT, BV input), `rot110_fund.json` (110 mT, FE input), `rotmap150.json`, `rotmap110.json` and `rotmap*_L4_linear_6.100.npz` (fields at L = 4 um), `basis_6.100_150mT.pt` (output-lead basis, cached by `rotfield.py`) | `rotfield.py` |
| Fig. S4, Sec. S4: three-way junction | `runs/ipopt/fo1/` (`fan151/` run, `base/` reference geometries, `spectrum/`, `td/`) | `ipfan.py`, `fan_baseline.py`, `spectrum_ip.py`, `td_fan.py` |
| Table S2: frequency domain against time domain | `runs/paper/fig3m/td/` (Fig. 3 bends; `summary.json`), `runs/ipopt/ipr8/td/`, `runs/ipopt/fo1/td/`, `runs/ipopt/{rb110,rb65,rf110,rf65}/td_6.100/` | `td_arc.py`, `td_ip.py`, `td_fan.py`, `runs/paper/fig3m/td/summarize.py` |
| Sec. S5, thickness-resolved bend | `runs/paper/td3d/bend150/` (`td3d_REF150.json` reference lead, `td3d_opt150.json` bend), mask `runs/paper/td3d/masks/opt150.npy` (= `ipr8` `final_rho.npy`); summary `notes/td3d/data/device_checks.json` | `td3d.py`, `postproc_device.py` |

A rotating-field output (`rot*.json`) holds one record per ramp length (`L<L_um>_<profile>`) with the readout per channel,
and `_calib`, the input and output lead calibration.

## Validation

Each time-domain directory (`runs/ipopt/*/td*/`, `runs/paper/fig3m/td/<wave>_<R>/`) holds
`td_<device>_<channel>_h0.01_tol1e-07.json` (settings, FDFD readout `fdfd`, time-domain reference lead `td_ref`, 10-cycle
lock-in history `hist`, readouts of the last 20 and 100 cycles `windows`), the phasor arrays `x_fd_*.npy` (FDFD) and
`x_td_last20_*.npy` (time domain, last 20 cycles), the equilibrium angle `theta_*.npy`, and the log.
`fo1/td/td_calorimetric_recomputed.json` holds the reflection and calorimetric transmissions of the junction check
recomputed with the damping map of the device. The devices of the Supplemental Material ran 200 cycles; the Fig. 3 bends
600 cycles at r = 1 and 2 um and 1200 at r = 3 um (`summary.json` gives the history in 10-cycle blocks).

`td3d_<label>.json` holds the settings (`NZ`, `dz_nm`, `cycles`, `tol`, `h0s`), the 3D relaxation, the single-layer FDFD
readout of the same mask (`fdfd_2d`, `P_inc_2d`) and the 10-cycle history `hist`. `postproc_device.py` normalizes the
bend by the reference lead.

## Environment

Python 3.12 with a CUDA build of PyTorch, and `pip install -r requirements.txt`. Source `env.sh` before running. It sets
NeuralMag to the torch backend in double precision.

```bash
source env.sh
python -c "import torch, neuralmag; print(torch.cuda.is_available())"
```

The runs used one A100-80GB per job with `PREC_BUDGET_GB=20` (the arc sweep 6, the rotating-field waveguide 8). On a
smaller card lower `PREC_BUDGET_GB`: it sizes the preconditioner only, not the converged solution. `scripts/regime` and
`analysis/prl/notes` run on the CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4`).

## Reproducing the runs

Run from the repository root. The device name selects the module: `warc<R>c` (`arc_opt.py`), `aseedbv`, `aseedfe`
(`arc_seed_sweep.py`), `bend151` (`ipbend.py`), `fan151` (`ipfan.py`). The `config.env` of every optimization run sets
`CLAMP_LEGACY=1`, the one-sided straight-through gradient of the optimizer, except that of `ipr8`, which predates the
setting: reproduce it with `CLAMP_LEGACY=1` added. The setting acts on the gradient only, so fixed-mask evaluations do
not need it. All runs use `BEST_HANDOFF=1` (each phase starts from the best design of the previous one).

```bash
source env.sh
# Fig. 3: arc-seeded bends (f3mbv: BV input, f3mfe: FE input; radii 1005, 2005, 3005 nm)
D=runs/paper/fig3m/f3mbv/warc1005c
env $(cat $D/config.env) python scripts/ipopt/arc_opt.py warc1005c out/f3mbv/warc1005c
# Fig. S2: plain arcs against radius (no optimization)
D=runs/paper/fig3m/f3msweep/aseedfe
env $(cat $D/config.env) python scripts/ipopt/arc_seed_sweep.py aseedfe out/aseedfe
# three-way junctions and bends of the Supplemental Material
D=runs/ipopt/fo1/fan151
env $(cat $D/config.env) python scripts/ipopt/ipfan.py fan151 out/fo1
D=runs/ipopt/ipr8/bend151
env $(cat $D/config.env) CLAMP_LEGACY=1 python scripts/ipopt/ipbend.py bend151 out/ipr8
D=runs/ipopt/rb110/bend151
env $(cat $D/config.env) python scripts/ipopt/ipbend.py bend151 out/rb110
```

Re-evaluations and checks:

```bash
# junction: reference geometries and spectrum
D=runs/ipopt/fo1/fan151
env $(cat $D/config.env) python scripts/ipopt/fan_baseline.py fan151 out/fo1_base runs/ipopt/ipr8/bend151/final_rho.npy
env $(cat $D/config.env) FREQS=5.90:6.34:0.02+6.06:6.14:0.01 \
  python scripts/ipopt/spectrum_ip.py fan151 $D/final_rho.npy out/fo1_spectrum.json
# time-domain checks of the Supplemental Material devices, 200 cycles (td_ip.py for bends, td_fan.py for junctions)
TD="CYCLES=200 REF_CYCLES=200 H0S=0.01 RAMP_CYC=40 TD_WINS=20,100 REF_WIN=20 TOL=1e-7"
D=runs/ipopt/rb110/bend151
env $(cat $D/config.env) $TD python scripts/ipopt/td_ip.py bend151 6.100 $D/final_rho.npy out/td_rb110
D=runs/ipopt/rf110/fan151
env $(cat $D/config.env) $TD python scripts/ipopt/td_fan.py fan151 6.100 $D/final_rho.npy out/td_rf110
# time-domain checks of the Fig. 3 bends (CYCLES=1200 at R = 3005 nm), then the summary
TD3="CYCLES=600 REF_CYCLES=400 H0S=0.01 RAMP_CYC=40 TD_WINS=20,100 REF_WIN=20"
D=runs/paper/fig3m/f3mbv/warc1005c
env $(cat $D/config.env) $TD3 python scripts/ipopt/td_arc.py warc1005c 6.100 $D/final_rho.npy out/td_bv_1005
python runs/paper/fig3m/td/summarize.py
# thickness-resolved check of the 150-mT bend (10 layers, 200 cycles; run in an empty directory per item)
E150="VTAPER_INSET_NM=8 F0_GHZ=6.1 DF_MHZ=20 BIAS_T=0.15 GHOST_ALPHA=0.5 GHOST_P=8 DRC_R_NM=40 GC_R_NM=120 SEED_MODE=arc PREC_BUDGET_GB=20 RESTART=300 PREC_SHARE_REL=0.01 NCH=1"
mkdir -p out/td3d && (cd out/td3d && env $E150 python ../../scripts/ipopt/td3d.py bend151 6.100 REF150=REF opt150=../../runs/paper/td3d/masks/opt150.npy)
python analysis/prl/notes/td3d/postproc_device.py     # reads runs/paper/td3d/bend150
# rotating-field waveguide (GPU; rotfield.py adds to an existing output file)
ROT="PREC_BUDGET_GB=8 GHOST_ALPHA=0.5 GHOST_P=8 MAXITER=8000"
env $ROT BIAS_T=0.15 LRAMP_UM=0,2,4,8 FREQS_GHZ=6.08,6.10,6.12 python scripts/bendmap/rotfield.py runs/paper/bendmap/rot_gpu.json
env $ROT BIAS_T=0.15 LRAMP_UM=16 FREQS_GHZ=6.10 python scripts/bendmap/rotfield.py runs/paper/bendmap/rot_gpu16.json
env $ROT BIAS_T=0.15 LRAMP_UM=1.19,4 FREQS_GHZ=6.10 python scripts/bendmap/rotfield.py runs/paper/bendmap/rot_cpu_6p10.json
env $ROT BIAS_T=0.11 LAUNCH=fund LRAMP_UM=0,1.19,2,4,8,16 FREQS_GHZ=6.10 python scripts/bendmap/rotfield.py runs/paper/bendmap/rot110_fund.json
env $ROT BIAS_T=0.15 KEEP_FIELDS=1 LRAMP_UM=4 FREQS_GHZ=6.10 python scripts/bendmap/rotfield.py runs/paper/bendmap/rotmap150.json
env $ROT BIAS_T=0.11 LAUNCH=fund KEEP_FIELDS=1 LRAMP_UM=4 FREQS_GHZ=6.10 python scripts/bendmap/rotfield.py runs/paper/bendmap/rotmap110.json
```

Cross-section analysis (CPU; outputs land in each folder's `data/`):

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
(cd analysis/prl/notes/rotation && python fatbands.py && python connectivity_check.py data/connectivity.json \
  && python connectivity_bands.py && python branch_tracking.py)
python analysis/prl/notes/thickness/film_operating.py
python analysis/prl/notes/thickness/guide_check.py
(cd analysis/prl/notes/wide && VM_DPSI=0.25 OMP_NUM_THREADS=1 python wide_rerun.py 6)
```

The parameterization, the geometric rule, the solvers and the optimization phases are described in the Letter, its
Supplemental Material and the companion paper.
