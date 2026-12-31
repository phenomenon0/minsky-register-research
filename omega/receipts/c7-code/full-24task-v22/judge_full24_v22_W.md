# C7-CODE Campaign W Verdict: `UNRESOLVED`

- Mock dry-run: `False` | Canary calibration: `False`
- Arm 0 (`arm0_flat_v22`): `9/24` solves (public `12`, gain `0.6146`)
- Arm 1 (`arm1_bon_v22`): `9/24` solves (public `12`, gain `0.6403`)
- Arm 2 (`arm2_omega_v22`): `10/24` solves (public `14`, gain `0.6972`)
- Arm 2 vs Arm 0: wins/losses `1/0`, McNemar 1-sided `p=0.5000`, `dS=+0.0417` CI90 `[0.0, 0.125]`, `dG=+0.0826`
- Arm 2 vs Arm 1: wins/losses `1/0`, McNemar 1-sided `p=0.5000`, `dS=+0.0417` CI90 `[0.0, 0.125]`, `dG=+0.0569`

### Per-Domain Solve Breakdown (Arm 0 / Arm 1 / Arm 2)

- `c11_mem`: `3/4` vs `3/4` vs `3/4` (gain `0.975` / `0.975` / `0.975`)
- `c11_algo`: `3/4` vs `2/4` vs `3/4` (gain `0.938` / `0.688` / `0.938`)
- `py_algo`: `0/4` vs `1/4` vs `1/4` (gain `0.325` / `0.600` / `0.575`)
- `py_proto`: `0/4` vs `0/4` vs `0/4` (gain `0.512` / `0.600` / `0.537`)
- `num_bit`: `1/4` vs `1/4` vs `1/4` (gain `0.438` / `0.312` / `0.575`)
- `multi_file`: `2/4` vs `2/4` vs `2/4` (gain `0.500` / `0.667` / `0.583`)

## SUMMARY
Campaign W Verdict Gates v2 classification: `UNRESOLVED`.
