# Série validačních výpočtů (milníky 1 a 2)

Konfigurace vytváří `python scripts/validation/make_series.py` ze základních validačních konfigurací.
Každý běh má pevné `numeric.random_seed` (základ = 1). Výstupy se ukládají do
`outputs/series/<skupina>/<název>.*`. Všechny běhy používají kód s opravou průletu drátem a s volbou
`random_seed`, takže tvoří jednotnou sadu. Starší běhy ze `outputs/server/validation/` s ní nejsou přímo
srovnatelné.

Spuštění jednoho běhu:

```bash
python -u main.py --config inputs/series/A_lab_convergence/fig6_base.json --no-visualize
```

Celá skupina (bash):

```bash
for f in inputs/series/A_lab_convergence/*.json; do python -u main.py --config "$f" --no-visualize; done
```

## Skupiny a priority

Odhad doby je relativní k `fig6_base` (lokálně ~5,4 h, na serveru méně).

### A. Konvergence laboratorních signálů (milník 2, krok 2.9) – priorita 1
| Konfigurace | Změna proti základu | Odhad doby |
|---|---|---|
| `fig6_base`, `fig2_0V_10deg_base` | základ: 81³, 200 000 částic, 10 ns, seed 1 | 1× |
| `*_grid61` | mřížka 61³ (dx = 2 cm) | ~0,6× |
| `*_grid101` | mřížka 101³ (dx = 1,2 cm), krok 8 ns kvůli CFL | ~2,5× |
| `*_np2x` | 400 000 částic | ~1,6× |
| `*_dt_half` | krok 5 ns (32 000 kroků) | ~2× |

### C. Statistika (milníky 1 a 2, kroky 1.7 a 2.10) – priorita 1
| Konfigurace | Popis |
|---|---|
| `fig6_seed2`, `fig6_seed3` | Obr. 6 se seedem 2 a 3 (seed 1 je `A/fig6_base`) |
| `debye_ions_seed2`, `debye_ions_seed3` | Debyeova koule se seedem 2 a 3 (seed 1 je `B/debye_ions_base`) |

### D. Citlivost na rozdělení energií iontů (milník 2, krok 2.8) – priorita 2
Pro každou variantu tři běhy: −5 V a dopad 10° (dipól), −5 V a dopad 45° (monopól), 0 V a Obr. 6 (kontrola, že
se nezhorší shoda při 0 V).

| Varianta | Změna proti základu (Al, 9,8 km/s, T<sub>i</sub> = 1 eV, kinetická energie 13 eV) |
|---|---|
| `Ti5` | T<sub>i</sub> = 5 eV (širší rozptyl rychlostí) |
| `Ti10` | T<sub>i</sub> = 10 eV |
| `vi6` | v<sub>i</sub> = 6 km/s (energie 5 eV, na hranici bariéry −5 V) |
| `Fe56` | ionty Fe (56 amu, energie 28 eV při 9,8 km/s) |

### B. Konvergence Debyeovy koule (milník 1, kroky 1.5 a 1.6) – priorita 3
| Konfigurace | Změna proti základu (71³, 2,7 M částic, 100 ns) | Poznámka |
|---|---|---|
| `debye_ions_base` | seed 1 | |
| `debye_ions_grid51` | 51³, 0,98 M částic | stejný počet částic na buňku |
| `debye_ions_grid101` | 101³, 7,9 M částic | největší paměťová náročnost |
| `debye_ions_np_half` | 1,35 M částic | |
| `debye_ions_dt_half` | krok 50 ns (30 000 kroků) | ~2× |

## Vyhodnocení
- Debyeova koule: `scripts/validation/debye_profile.py --config <konfigurace> --results <h5>`.
- Laboratoř: monopóly a dipóly z HDF5 (`voltage_ant`, `voltage_sc`). Graf vytvoří `main.py` bez
  `--no-visualize`.
