from src.modules.hsi_classifier_module import HSIClassifierModule
from src.modules.generative.gan.fastgan.fastgan import FastGANModule
from src.modules.generative.gan.cycle_gan import CycleGANModule

# Refactoring: expose only the modules supported by the Hyperskin CLI.
__all__ = [
    "HSIClassifierModule",
    "FastGANModule",
    "CycleGANModule",
]
