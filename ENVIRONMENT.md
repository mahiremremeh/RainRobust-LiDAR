# Local inventory • 2026-12-04
Windows 11 build 26300, AMD Ryzen 7 7840HS, 31.31 GiB visible RAM (16.4 GiB available at inspection), 784 GiB free on C:. NVIDIA RTX 4060 Laptop GPU, 8188 MiB, WDDM 546.18, driver-reported CUDA ceiling 12.3. No nvcc on PATH. Git 2.55.0.windows.5. WSL reports no installation. Ubuntu and WSL GPU compute unavailable. System Python 3.13.15 has pip only. A bundled CPython 3.12.16 supplies the base for project venvs. CIM queries were denied, so the inventory uses the registry, Win32 memory API, disk usage and nvidia-smi.
 
CARLA 0.9.16 supports Python 3.12. Select the UE4 Windows package and matching wheel. PyTorch 2.4.1 has an official cu121 wheel. OpenPCDet requires compiled operators and a suitable CUDA toolkit. No verified native build or Linux environment here. Keep server and training jobs sequential. No driver or OS changes authorized or made.
- Installed the official 7.27 GiB Windows server archive under .runtime, CARLA 0.9.16 and Open3D 0.19.0 in .venv, and PyTorch 2.4.1+cu121 in .train. CUDA computation verified. No WSL installation or driver upgrade performed.

## Verified laptop and power envelope

SMBIOS via the Windows BIOS registry reports Acer, product Nitro AN16-41, family Acer Nitro 16. NVIDIA reports GeForce RTX 4060 Laptop GPU, 8 GB nominal VRAM, 8188 MiB driver-visible. On this host nvidia-smi -q -d POWER reported a 140.00 W current power limit, 140.00 W maximum and 80.00 W default. These describe power limits; instantaneous draw varies with the workload and power mode. The CSV current-limit field returned N/A while the verbose reading supplied 140 W. No power settings were changed.

Verification commands on Windows:

~~~powershell
Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\BIOS' | Select-Object SystemManufacturer,SystemProductName,SystemFamily
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi -q -d POWER
~~~
- Main replay encoding uses imageio-ffmpeg 0.6.0 in the training environment. The GPU driver and power configuration were read only.

- After the main jobs exited, two 120-step trials per optimizer sampled the same recorded frames and the largest raw scan. PyTorch reported 8187.5 MiB total and 7112 MiB free before warmup. Default AdamW peaked at 54.94 MiB allocated / 68 MiB reserved. Device-wide free memory is a separate driver measurement.
