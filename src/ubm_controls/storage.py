"""Estimated float16 cache size per pool (200 Hz, 2 bytes per sample and channel).

    python -m ubm_controls.storage eeg meg
"""

import sys

from ubm_controls import fetch

# (hours, channels) of studies whose class has no measured ``_info``; hours as in
# docs/loaders.md and docs/data.md
ESTIMATES = {
    "Kahana2024Penn": (9000, 128), "Khan2022Nmt": (625, 19), "Daly2020Neural": (150, 32),
    "Zhang2024Chisco": (75, 125), "Kaya2018Large": (60, 22), "Grundler2009Task": (25, 64),
    "Cavanagh2019Erps": (30, 64), "Won2022Eeg": (30, 32), "Mishra2021Dataset": (20, 64),
    "LarsonPrior2013AddingRest": (28, 248), "Gwilliams2022Neural": (22, 208),
    "Habersetzer2025Megscans": (18, 306), "Ozdogan2025LibriBrain": (56, 306),
    "Mantegna2026Libribrain100": (48, 306),
}
MEG_DEFAULT = (16, 306)  # each OpenNeuro MEG class: ≈440 h over 28 datasets
EEG_DEFAULT = (10, 64)
HOURS_OVERRIDE = {
    "Obeid2016Tueg": 20000,  # config comment: after removing TUAB/TUAR/TUEV subjects
}


def main() -> None:
    import neuralset as ns

    catalog = ns.Study.catalog()
    rows = []
    for pool, name, _ in fetch.studies(sys.argv[1:]):
        info = getattr(catalog[name], "_info", None)
        if info is not None and info.data_shape and name not in ESTIMATES:
            hours = info.num_timelines * info.data_shape[1] / info.frequency / 3600
            channels = info.data_shape[0]
        else:
            hours, channels = ESTIMATES.get(
                name, MEG_DEFAULT if pool.startswith("meg") else EEG_DEFAULT)
        if name == "Ghassemi2018You":
            hours /= 2  # UBM uses the unlabelled half
        hours = HOURS_OVERRIDE.get(name, hours)
        rows.append((pool, name, hours, channels, hours * 3600 * 200 * channels * 2 / 1e12))
    for pool in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == pool]
        print(f"{pool:14s} {len(sel):3d} studies {sum(r[2] for r in sel):8,.0f} h  "
              f"cache {sum(r[4] for r in sel):5.2f} TB")
    print(f"{'total':14s} {len(rows):3d} studies {sum(r[2] for r in rows):8,.0f} h  "
          f"cache {sum(r[4] for r in rows):5.2f} TB")
    for r in sorted(rows, key=lambda r: -r[4])[:6]:
        print(f"   {r[1]:32s} {r[2]:7,.0f} h {r[3]:4d} ch {r[4]:.2f} TB")


if __name__ == "__main__":
    main()
