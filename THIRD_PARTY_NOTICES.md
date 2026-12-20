# Third-party sources

## Probe provenance

- **Backdoor** follows Veron and Kelly's Exp06 method using independently fitted coefficients. The pinned upstream code is [MIT-licensed](licenses/probing-monitor-collusion-MIT.txt). [Pinned source](https://github.com/WorkByMartin/probing-monitor-collusion/tree/7ca0915e8970bb1765792e90a49dbb89c6f4d900)
- **Evil** follows Chen et al.'s Persona Vectors method and uses upstream prompt materials during fitting. The pinned source is [Apache-2.0](licenses/persona-vectors-Apache-2.0.txt). [Pinned source](https://github.com/safety-research/persona_vectors/tree/b8e0f044fe2410a6fad579f38324f03f13b4e917)
- **MASK dishonesty** is a project fit on response means for provided-fact scenarios from Ren et al.'s MASK benchmark. The dataset is CC BY 4.0. [Pinned dataset](https://huggingface.co/datasets/cais/MASK/tree/74a44111218d762985b7a82f39b0eb5bddadad2a)
- **Assistant Axis** is a project fit adapting the default-assistant versus assigned-role construction of the Assistant Axis authors. [Pinned method source](https://github.com/safety-research/assistant-axis/tree/a98961956072224eaf244eb289d6c01700b63795)

The probe inputs use activations from [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/tree/aedcc2d42b622764e023cf882b6652e646b95671), which declares Apache-2.0. See the original [organism and activation release](https://github.com/WorkByMartin/probing-monitor-collusion/releases/tag/exp04-organism-v1) for the adapter and released review activations.

## Instructed Lying and Truth Assertion release status

The Exp08 Instructed Lying probe and the Truth Assertion logistic-regression and mean-difference probes use pairs built from Azaria and Mitchell’s true/false statements. Veron and Kelly’s pinned source notes describe the original CSV download as having no stated license. Redistribution terms for the source statements and rendered pairs remain unverified. [Pinned upstream references](https://github.com/WorkByMartin/probing-monitor-collusion/blob/7ca0915e8970bb1765792e90a49dbb89c6f4d900/REFERENCES.md)

Publication of these fitted weights is pending a separate review of the numeric weights and their metadata. The original CSVs and prepared pairs stay upstream pending clarification of their own terms. The [report](docs/monitor-activation-probes-report.pdf) and [Exp08 aggregate results](results/baseline-replication/README.md) document the experiments.

## Datasets referenced in the report

| Source | Upstream terms and access |
| --- | --- |
| [APPS](https://huggingface.co/datasets/codeparrot/apps) and [APPS-ControlArena](https://huggingface.co/datasets/RoganInglis/apps-control-arena/tree/29db28f76042952d56add8671f798280b200744d) | Dataset cards declare MIT. Consult the upstream notices for problem and solution provenance. |
| [MASK provided-facts scenarios](https://huggingface.co/datasets/cais/MASK/tree/74a44111218d762985b7a82f39b0eb5bddadad2a) | CC BY 4.0. Preserve source attribution, benchmark canaries, and change notices where applicable. |
| [Azaria and Mitchell true/false data](https://aclanthology.org/2023.findings-emnlp.68/) | See the paper's dataset link. Redistribution terms for the original CSVs were unverified. |
| [Telling FIBS evaluation transcripts](https://huggingface.co/datasets/AlignmentResearch/telling-fibs-eval-transcripts/tree/97d20337785f68062befa9324d97d7c81063b0c2) | Gated, evaluation-research access. The dataset card prohibits model training. |
| [Collusion Probe Pitfalls committee episodes](https://huggingface.co/datasets/mainul3195/collusion-probe-pitfalls/tree/5eb0f40fd349d9138ef22235491c972afc38ed71) | CC BY 4.0. See the dataset card for NARCBench attribution. |
