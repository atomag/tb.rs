# tb.rs

Rust tight-binding methods for molecules and periodic structures. Start with g-xTB. GFN2-xTB is also available.

**This checkout cannot build or run on its own.**

Run tight-binding calculations in your browser with [Tako](https://tako.atom.li/). For Python, install [Atomli](https://pypi.org/project/atomli/) with its tight-binding engine.

```sh
python -m pip install "atomli[tb]"
```

Calculate the g-xTB energy of a water molecule on the CPU. Coordinates are in ångströms.

```python
from atomli import Atoms
from atomli.calculators import XTB

water = Atoms("OH2", positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)])
water.calc = XTB(method="gxtb", device="cpu")
print(f"{water.get_potential_energy():.6f} eV")
```

Copyright © 2026 Boyu Wu. [License and third-party terms](LICENSE).
