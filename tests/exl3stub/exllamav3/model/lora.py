import json
from pathlib import Path


class LoRA:
    """exllamav3.model.lora.LoRA on the stub (big-merge). from_directory needs adapter_model.safetensors or .bin
    (lora.py 63-71) and attaches the adapter to every StubLinear of the model, one at a time, keyed by the LoRA object
    (lora.py 114-179); unload() detaches it from the modules it reached (lora.py 215-221). An adapter folder may hold
    stub_lora.json {"z_shift": [one float per header code], "fail_after": n, "only": m}: while attached, the stub adds the shift
    to every scripted header logit (summed over attached adapters, as apply_lora does); fail_after raises after n
    modules got their tensors (a load that runs out of memory halfway: those stay attached, as in the real one); only
    attaches to the first m modules (an adapter whose keys match fewer modules than the other's)."""

    def __init__(self, path=None, shift=None):
        self.target_modules = {}
        self.path = path
        self.shift = shift

    @classmethod
    def from_directory(cls, model, path, lora_scaling=1.0):
        from exllamav3 import _engine
        folder = Path(path)
        if not ((folder / "adapter_model.safetensors").is_file() or (folder / "adapter_model.bin").is_file()):
            raise FileNotFoundError(f"No LoRA adapter found in {path}")
        spec = json.loads((folder / "stub_lora.json").read_text()) if (folder / "stub_lora.json").is_file() else {}
        lora = cls(str(path), spec.get("z_shift"))
        _engine.WORLD.events.append(("lora_load", folder.name))
        linears = getattr(model, "linears", None) or []
        if spec.get("only") is not None:                 # an adapter whose keys match fewer modules (lora.py 125-135)
            linears = linears[:int(spec["only"])]
        for n, module in enumerate(linears):
            if spec.get("fail_after") is not None and n >= int(spec["fail_after"]):
                raise RuntimeError("CUDA out of memory (stub: adapter load stopped halfway)")
            module.lora_a_tensors[lora] = "a"
            module.lora_b_tensors[lora] = "b"
            lora.target_modules[module.key] = module
        return lora

    def unload(self):
        from exllamav3 import _engine
        for target in self.target_modules.values():
            target.lora_a_tensors.pop(self, None)
            target.lora_b_tensors.pop(self, None)
        self.target_modules = {}
        _engine.WORLD.events.append(("lora_unload", Path(self.path).name if self.path else None))
