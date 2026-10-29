import hashlib,importlib.metadata,json,time
from pathlib import Path
import atomli,atomli_tb
from atomli import Atoms
from atomli.calculators import XTB
EV=27.211386245988
BOHR=0.529177210903
atoms=Atoms("CsCl",positions=[[0.,0.,0.],[3.5,0.,0.]])
atoms.calc=XTB(method="gxtb",device="cpu",root_protection=True)
start=time.monotonic()
energy=float(atoms.get_potential_energy())
forces=atoms.get_forces()
result={"energy_ha":energy/EV,"gradient_ha_bohr":(-forces*BOHR/EV).tolist(),"wall_seconds":time.monotonic()-start,"versions":{n:importlib.metadata.version(n) for n in ["atomli","atomli-tb"]},"native_binary_sha256":hashlib.sha256(Path(atomli_tb.__file__).read_bytes()).hexdigest(),"result_keys":list(atoms.calc.results)}
Path("result.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
