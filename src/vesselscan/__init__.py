"""Universal VesselScan AI — hardware-agnostic PPG diagnostic bridge."""

from .bridge import Batch, DiscoveredDevice, UniversalBridge
from .gatt import PROFILES, GattProfile, Vendor, identify_device
from .pipeline import ScanRequest, ScanResult, analyse
from .prevent import Ethnicity, PatientProfile, Sex
from .ring_buffer import RingBuffer

__version__ = "3.0.0"

__all__ = [
    "PROFILES",
    "Batch",
    "DiscoveredDevice",
    "Ethnicity",
    "GattProfile",
    "PatientProfile",
    "RingBuffer",
    "ScanRequest",
    "ScanResult",
    "Sex",
    "UniversalBridge",
    "Vendor",
    "analyse",
    "identify_device",
]
