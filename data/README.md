# Derived variable table of the ENIG sensor data

`tabel_fitur.csv`: one row per measurement (233 rows), 38 columns. Column names partly follow the Indonesian working labels used in the analysis code.

## Identifiers and design

| Column | Meaning |
|---|---|
| `unit` | Measurement identifier |
| `kode` | Sensor number (S001 to S100); the same number denotes the same design on every board |
| `desain` | Design identifier (100 designs) |
| `grup` | `latih` (training) or `uji` (test) designs |
| `kampanye` | Campaign: `lama` = campaign 1 (CE and RE leads exchanged), `baru` = campaign 2 (wiring verified) |
| `papan` | Board: A (campaign 1 first copies), B (second copies, measured in both campaigns), C (campaign 2 first copies) |
| `jenis` | `c1` first copy, `c2` second copy, `kontrol` daily control sensor, `ulang` repeat measurement |
| `AWE`, `ACE`, `ARE` | Recorded geometric areas (mm^2) of working, counter and reference electrode, as designed |
| `g` | WE-annulus gap (mm) |

In campaign 1 the arc recorded as CE was wired as RE and vice versa (Section 3.1 of the article). `ACE` and `ARE` are the recorded (design) values; the audit is meant to detect exactly this kind of inconsistency.

## Variables (log scale unless stated)

| Column | Meaning |
|---|---|
| `ln_Rs`, `ln_Q`, `n`, `ln_Rct` | Parameters of the Rs + (Rct || CPE) circuit fitted to the impedance spectrum (`n` not logged) |
| `ln_eis_err` | Fit error of that circuit (not used for selection) |
| `ln_Z1` ... `ln_Z100000` | Impedance modulus at 1, 10, 100, 10^3, 10^4 and 10^5 Hz |
| `ln_v50_*`, `ln_v100_*` | Cyclic voltammetry at 0.05 and 0.1 V/s: capacitive current at 0 V (`ic0`) and 0.2 V (`ic2`), maximum current (`imax`), minus the minimum current (`neg_..._imin`), cathodic peak current (`ipc`) |
| `ln_Cdl` | Double-layer capacitance (slope of the 0.2 V capacitive current against scan rate) |

The 21 variables used for selection are listed in `../exact_fronts/variables_sensor.csv`.

## Targets

| Column | Meaning |
|---|---|
| `ln_dpv_max` | DPV peak current (maximum between 0.1 and 0.75 V) |
| `ln_ca_end` | Final chronoamperometric current (median over the last 5 s of the +0.5 V step) |
| `asinh_ca_pre`, `ln_ca_1`, `ln_ca_10` | Other chronoamperometric summaries (not used in the article) |
