from src.data_modules.hsi_dermoscopy import HSIDermoscopyDataModule
from src.data_modules.milk10k import MILK10kDataModule
from src.data_modules.joint_rgb_hsi_dermoscopy import JointRGBHSIDataModule

# Refactoring: MNIST and its example data module are outside the HSI pipeline.
__all__ = [
    "HSIDermoscopyDataModule",
    "MILK10kDataModule",
    "JointRGBHSIDataModule",
]
