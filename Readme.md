<h1 align="center">
  [AAAI'2027] Quantize Dynamics, Not States:<br>
  Tangent-Preserving Quantization for Video Diffusion Transformers
</h1>

<p align="center">
  <a href="https://efan-cui.github.io/TangentQuant/"><img src="https://img.shields.io/badge/🌐%20Project-TangentQuant-007ec6" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.32942"><img src="https://img.shields.io/badge/arXiv-2612.32942-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2612.32942"></a>
  <a href="https://efan-cui.github.io/TangentQuant/media/TangentQuant-Poster.pdf"><img src="https://img.shields.io/badge/Poster-PDF-17539c" alt="Poster PDF"></a>
  <img src="https://img.shields.io/badge/AAAI%202027-%F0%9F%8E%A4%20Oral-b34312" alt="AAAI 2027 Oral">
</p>

**TangentQuant** is a post-training weight quantization framework for video diffusion Transformers (DiTs). Instead of calibrating low-bit models on isolated states alone, TangentQuant preserves discrete temporal tangents (adjacent-frame differences in full-model denoising responses) to maintain temporal consistency and motion fidelity while compressing model weights.

---

## News
- **[2026-12-1]** 🎉 Our paper **TangentQuant** has been accepted by **AAAI 2027**!
- **[2026-12-1]** 🌐 The [project page](https://efan-cui.github.io/TangentQuant/) is now live.
- **[2026-12-1]** 🚧 **Code is coming soon.** Stay tuned!

---

## Highlights
- **Tangent-Preserving Quantization**: Preserves adjacent-frame denoising dynamics to suppress flicker, motion drift, and scene inconsistency under low-bit quantization.
- **Two-Stage PTQ Framework**: Combines *Tangent Lattice Construction* (joint state-and-tangent scale calibration) with *Denoising-Guided Projection* (full-DiT AdaRound-style weight rounding).
- **Plug-and-Play Compatibility**: Compatible with activation quantization methods such as SmoothQuant and QuaRot for W4A6 and W4A4 video generation.
- **Strong Quality & Efficiency**: Improves VBench Overall Consistency and FVD-to-FP16 across Open-Sora 1.0 and 2.0, achieving **3.68×** memory reduction and **1.83×** end-to-end speedup at W4A4 on NVIDIA H800.

---

## Teaser

Click any figure to open its PDF.

[![TangentQuant video results, VBench scores, memory reduction, and latency speedup](assets/previews/Overview_of_TangentQuant.png)](assets/Overview_of_TangentQuant.pdf)

## Method Overview

[![State–dynamics mismatch, tangent lattice construction, and denoising-guided projection](assets/previews/Overview_TangentQuant.png)](assets/Overview_TangentQuant.pdf)

## Qualitative Comparison

[![Video frames from FP16 and quantized models at W4A4 and W4A6](assets/previews/quant_compare.png)](assets/quant_compare.pdf)

## Denoising Response Analysis

[![Framewise state reconstruction and temporal-difference errors](assets/previews/framewise_response_errors.png)](assets/framewise_response_errors.pdf)

[![Tangent error and tangent magnitude ratio across denoising steps](assets/previews/timestep_tangent_fidelity.png)](assets/timestep_tangent_fidelity.pdf)

---

## Release Plan
- [x] Project page release
- [x] [arXiv paper](https://arxiv.org/abs/2612.32942)
- [x] [Conference poster](https://efan-cui.github.io/TangentQuant/media/TangentQuant-Poster.pdf)
- [ ] Oral presentation video and slides
- [ ] Full quantization & evaluation code release (**Coming soon**)

---

## Citation
If you find TangentQuant useful for your research, please consider citing:

```bibtex
@inproceedings{tangentquant,
  title = {Quantize Dynamics, Not States: Tangent-Preserving Quantization
           for Video Diffusion Transformers},
  author = {Zhang, Bo-Wen and Cui, Yifan and Zhu, Xiaobin and
            Huang, Shuo and Zhang, Jihong and Yin, Xu-Cheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
