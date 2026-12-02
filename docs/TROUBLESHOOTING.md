# Troubleshooting `NVRM: Xid 8` (GPU Watchdog Timeouts) on Kepler (`sm_30`)

When running heavy, long-running CUDA workloads (`stable-diffusion.cpp`, `llama.cpp`, custom FlashAttention, or FP32 caches) on legacy **NVIDIA Kepler (`sm_30`, driver 470.xx)** GPUs under Linux, the kernel driver may forcefully abort the compute task with an `Xid 8` error in `dmesg`:

```text
NVRM: Xid (PCI:0000:01:00): 8, pid=..., Channel 00000010
```

## Root Cause

1. **Interactive Xorg Mode (Hybrid Graphics / PRIME Offload):** Even when your display is driven by an integrated GPU (e.g., Intel iGPU), modern `Xorg` servers automatically initialize the discrete NVIDIA GPU as a secondary display device. The 470.xx driver switches the card into *Interactive* mode, enforcing a strict ~2–5 second per-kernel watchdog timeout and **ignoring** the `RmWatchDogTimeout` kernel parameter.
2. **Default Kernel Module Watchdog:** Even when detached from Xorg, the `nvidia.ko` kernel module enforces a fallback watchdog timer that is easily exceeded by compute-bound `sm_30` kernels lacking hardware Tensor Cores.

---

## Resolution (Linux / Ubuntu)

To run long compute jobs reliably on `sm_30`, perform both steps below.

### 1. Detach the NVIDIA GPU from Xorg (Headless Compute Mode)

> **Warning:** Only apply this Xorg configuration on **hybrid graphics / Optimus laptops** where the internal screen (and external ports) are wired to the integrated Intel/AMD GPU. On desktop systems where your monitor is plugged directly into the Kepler card, this will disable display output.

Create `/etc/X11/xorg.conf.d/10-intel-only.conf` to force Xorg onto the integrated Intel GPU and prevent it from claiming the NVIDIA card:

```text
Section "ServerLayout"
    Identifier "layout"
    Screen 0 "intel"
    Option "AutoAddGPU" "false"
EndSection

Section "Device"
    Identifier "intel"
    Driver "modesetting"
    Option "AccelMethod" "glamor"
    Option "DRI" "3"
EndSection

Section "Screen"
    Identifier "intel"
    Device "intel"
EndSection
```

### 2. Increase the Kernel Module Watchdog Timeout

Create `/etc/modprobe.d/nvidia-watchdog.conf` and raise the timeout limit to **60 seconds** (or `120`–`300` for ultra-high-resolution workloads):

```text
options nvidia NVreg_RegistryDwords="RmWatchDogTimeout=60"
```

Regenerate `initramfs` across **all installed kernels** (important on systems with multiple kernels or multiboot setups):

```bash
sudo update-initramfs -u -k all
```

### 3. Optional: Enable Persistence Mode

Enabling `nvidia-persistenced` keeps the driver state initialized between Docker container invocations, avoiding cold-init latency and instability on legacy `sm_30` cards. The GPU still drops down to its low-power `P8` idle clock state when no CUDA context is active:

```bash
sudo systemctl enable --now nvidia-persistenced
```
*(Alternatively, enable temporarily until reboot via `sudo nvidia-smi -pm 1`.)*

---

## Reboot & Verification

Reboot your machine and verify that both changes are active:

1. **Verify the kernel module parameter:**
   ```bash
   cat /proc/driver/nvidia/params | grep RegistryDwords
   ```
   Expected output:
   ```text
   RegistryDwords: "RmWatchDogTimeout=60"
   ```
   *(Note: If the output remains `""` on a multiboot setup, ensure your primary bootloader loads the local `grub.cfg` of this OS via `configfile` so the updated `initrd` is booted.)*

2. **Verify Xorg detachment:**
   ```bash
   nvidia-smi
   ```
   The **Processes** table must not list `Xorg` (or display managers like `sddm`/`lightdm`), and `Disp.A` should read `Off` or `N/A`.

3. **Verify PCIe link speed under load (`P0`):**
   When streaming layers from system RAM (`CUDA_Host` / graph partitioning), PCIe bandwidth directly impacts throughput. While a CUDA job is running (GPU in `P0` state), check the active link speed:
   ```bash
   sudo lspci -vv -s 01:00.0 | grep -E "LnkCap|LnkSta"
   ```
   Under `LnkSta`, confirm the GPU negotiates the maximum speed supported by your motherboard (e.g., `Speed 8GT/s, Width x16` for PCIe 3.0).
