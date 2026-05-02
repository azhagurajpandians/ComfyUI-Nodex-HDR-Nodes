# ComfyUI Nodex HDR Nodes

A professional-grade High Dynamic Range (HDR) toolkit and viewer for ComfyUI. This extension enables non-destructive 32-bit float inspection, synthetic highlight expansion, and exposure bracket merging directly within the node graph.

## Nodes Included

### 1. Nodex HDR Viewer 🎨
* **Category:** `image/viewers`
* A high-performance, GPU-accelerated (WebGL) browser-based viewer for inspecting uncompressed 32-bit floating point HDR images.
* **Features:** 
  * Real-time Exposure (EV) and Gamma sliders.
  * sRGB display transform toggle.
  * Channel isolation (R, G, B, A, Luma).
  * Automatically handles aspect ratio scaling without squashing.
* Bypasses ComfyUI's standard 8-bit clipping, allowing you to reveal the true dynamic range of your latents, renders, and EXR files.

### 2. Synthetic HDR Expansion 🚀
* **Category:** `image/HDR`
* Mathematically reconstructs a scene-linear HDR tensor from a standard display-referred (SDR) `[0,1]` AI generation.
* **How it works:** Reverses the sRGB display curve and applies a smooth, synthetic boost exclusively to highlight regions (luminance > 0.7) to push them genuinely past `1.0`.
* The industry-standard method for converting standard FLUX or SDXL generations into genuine HDR light maps without the "ghosting" artifacts caused by multi-prompting.

### 3. Exposure Bracket Merge 📸
* **Category:** `image/HDR`
* Brings the classic photography HDR merge workflow into ComfyUI.
* **How it works:** Takes a batch of SDR images generated at different "virtual exposures" and mathematically reconstructs them into a single 32-bit floating point HDR tensor using OpenCV's Debevec algorithm.
* Requires a comma-separated list of EV values matching your batch size (e.g., `-2.0, 0.0, 2.0`).

## Installation

Navigate to your ComfyUI `custom_nodes` folder and clone this repository:
```bash
cd custom_nodes
git clone https://github.com/yourusername/ComfyUI-Nodex-HDR-Nodes.git
```
Restart your ComfyUI server.

*(Note: The Exposure Bracket Merge node requires `opencv-python` and `numpy` which are typically already included in the ComfyUI embedded python environment).*

## Usage Workflow
1. Generate an image as usual (e.g., using FLUX).
2. Connect the `IMAGE` output to the **Synthetic HDR Expansion** node to reconstruct the lost highlight data.
3. Connect the output of the expansion node into the **Nodex HDR Viewer**.
4. Lower the EV slider in the viewer to watch the bright highlights correctly roll off instead of flattening into gray!
