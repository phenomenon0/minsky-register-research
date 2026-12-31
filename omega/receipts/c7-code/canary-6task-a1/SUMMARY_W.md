# C7-CODE Campaign W Verdict: `CANARY_DIAGNOSTIC`

- Mock dry-run: `False` | Canary calibration: `True`
- Arm 0 (`arm0_flat_d1792`): `1/6` solves (public `1`, gain `0.1667`)
- Arm 1 (`arm1_bon_d1792`): `1/6` solves (public `1`, gain `0.1667`)
- Arm 2 (`arm2_omega_d1792`): `0/6` solves (public `0`, gain `0.0000`)
- Arm 2 vs Arm 0: wins/losses `0/1`, McNemar 1-sided `p=1.0000`, `dS=-0.1667` CI90 `[-0.5, 0.0]`, `dG=-0.1667`
- Arm 2 vs Arm 1: wins/losses `0/1`, McNemar 1-sided `p=1.0000`, `dS=-0.1667` CI90 `[-0.5, 0.0]`, `dG=-0.1667`

### Per-Domain Solve Breakdown (Arm 0 / Arm 1 / Arm 2)

- `c11_mem`: `0/1` vs `0/1` vs `0/1` (gain `0.000` / `0.000` / `0.000`)
- `c11_algo`: `1/1` vs `1/1` vs `0/1` (gain `1.000` / `1.000` / `0.000`)
- `py_algo`: `0/1` vs `0/1` vs `0/1` (gain `0.000` / `0.000` / `0.000`)
- `py_proto`: `0/1` vs `0/1` vs `0/1` (gain `0.000` / `0.000` / `0.000`)
- `num_bit`: `0/1` vs `0/1` vs `0/1` (gain `0.000` / `0.000` / `0.000`)
- `multi_file`: `0/1` vs `0/1` vs `0/1` (gain `0.000` / `0.000` / `0.000`)

## SUMMARY
Campaign W Verdict Gates v2 classification: `CANARY_DIAGNOSTIC`.
