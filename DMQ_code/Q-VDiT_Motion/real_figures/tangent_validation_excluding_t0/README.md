# TangentQuant state-dynamics validation

All model-error metrics use the exact same FP16 model input at each selected denoising step.
State NMSE compares guided epsilon outputs; tangent NMSE compares adjacent-frame differences of those outputs.
Tangent magnitude ratio is E||D Y_hat||_F / E||D Y||_F; tangent cosine similarity checks direction alignment.

## Experiment A — state-matched diagnosis

State match threshold (symmetric relative gap): 0.05.
Matched prompts: 6. Claim-supported flag: True.
An empty match table means the test is inconclusive; the script never selects an unmatched example.

## Experiment B — error/temporal-quality correlation

Experiment B skipped: --video_dirs must include ['Baseline', 'FP', 'TangentQuant']
Spearman is the primary statistic; Pearson and prompt-clustered bootstrap intervals are also reported.
VBench defines Temporal Flickering for static prompts. On dynamic prompts, treat this FP-relative score as a diagnostic proxy rather than an official VBench benchmark result.

## Experiment C — denoising-timestep curves

Rows analyzed: 160. Curves show prompt means and 95% normal-approximation confidence bands.

These diagnostics validate or falsify the proposed mechanism. They do not force a positive conclusion.
