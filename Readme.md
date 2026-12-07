# TangentQuant: Quantize Dynamics, Not States — Tangent-Preserving Quantization for Video Diffusion Transformers (AAAI 2027)

<p align="left">
  <a href="https://efan-cui.github.io/projects/tangentquant/"><img src="https://img.shields.io/badge/🌐%20Project-TangentQuant-007ec6" alt="Project Page"></a>
  <!-- TODO: Replace # with your arXiv link once available -->
  <a href="#"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white" alt="Paper arXiv (Coming Soon)"></a>
  <img src="https://img.shields.io/badge/Conference-AAAI%202027-4b44ce" alt="AAAI 2027">
</p>

> **Official implementation of *"Quantize Dynamics, Not States: Tangent-Preserving Quantization for Video Diffusion Transformers"***  
> Bo-Wen Zhang, Yifan Cui, Xiaobin Zhu, Shuo Huang, Jihong Zhang, Xu-Cheng Yin

**TangentQuant** is a post-training weight quantization framework for video diffusion Transformers (DiTs). Instead of calibrating low-bit models on isolated states alone, TangentQuant preserves discrete temporal tangents (adjacent-frame differences in full-model denoising responses) to maintain temporal consistency and motion fidelity while compressing model weights.

---

## News
- **[AAAI 2027]** 🎉 Our paper **TangentQuant** has been accepted by **AAAI 2027**!
- **[Project Page]** The [project page](https://efan-cui.github.io/projects/tangentquant/) is now live.
- **[Code]** 🚧 **Code is coming soon.** Stay tuned!

---

## Highlights
- **Tangent-Preserving Quantization**: Preserves adjacent-frame denoising dynamics to suppress flicker, motion drift, and scene inconsistency under low-bit quantization.
- **Two-Stage PTQ Framework**: Combines *Tangent Lattice Construction* (joint state-and-tangent scale calibration) with *Denoising-Guided Projection* (full-DiT AdaRound-style weight rounding).
- **Plug-and-Play Compatibility**: Compatible with activation quantization methods such as SmoothQuant and QuaRot for W4A6 and W4A4 video generation.
- **Strong Quality & Efficiency**: Improves VBench Overall Consistency and FVD-to-FP16 across Open-Sora 1.0 and 2.0, achieving **3.68×** memory reduction and **1.83×** end-to-end speedup at W4A4 on NVIDIA H800.

---

## Teaser
![Teaser Figure](assets/tanQuant-teaser.png)

## Method Overview
![TangentQuant Overview](assets/tangentquant_overrview.png)

## Qualitative Comparison
![Qualitative Comparison](assets/quant_compare.png)

---

## Release Plan
- [x] Project page release
- [ ] arXiv paper release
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
