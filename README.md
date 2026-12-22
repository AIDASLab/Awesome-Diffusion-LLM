# Awesome-Large-Language-Diffusion-Models

[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/sindresorhus/awesome)
![Maintained](https://img.shields.io/badge/Maintained-2026-blue?style=flat-square)

A comprehensive and structured list of research papers about **Large-Language-Diffusion-Models (dLLMs)**.

> Last major update: December 2026 — added 162 papers and updated 106 existing paper venues through Dec 22.

[Browse the interactive paper catalog](https://aidaslab.github.io/Awesome-Diffusion-LLM/)

---

## ⚙️ Framework (Taxonomy)

1. [**Surveys & Useful Resources**](#1-surveys--useful-resources)
2. [**Core Methodologies**](#2-core-methodologies)
    - [Discrete & Masked Diffusion](#21-discrete--masked-diffusion)
    - [Continuous & Latent Space Diffusion](#22-continuous--latent-space-diffusion)
    - [AR-to-Diffusion Adaptation](#23-ar-to-diffusion-adaptation)
    - [Hybrid AR-Diffusion (Block / Forcing)](#24-hybrid-ar-diffusion-block--forcing)
3. [**Reasoning & Policy Optimization**](#3-reasoning--policy-optimization)
    - [Reasoning & Planning](#31-reasoning--planning)
    - [Alignment & RL](#32-alignment--reinforcement-learning)
4. [**Token Ordering & Generation Strategies**](#4-token-ordering--generation-strategies)
5. [**System Efficiency & Acceleration**](#5-system-efficiency--acceleration)
    - [Caching & Memory Strategy](#51-caching--memory-strategy)
    - [Decoding & Sampling](#52-decoding--sampling)
    - [Distillation, Quantization & Sparsity](#53-distillation-quantization--sparsity)
    - [Inference Frameworks & Systems](#54-inference-frameworks--systems)
    - [Speculative Decoding & Draft Verification](#55-speculative-decoding--draft-verification)
6. [**Multi-modal & Physical AI**](#6-multi-modal--physical-ai)
    - [Multi-modal dLLMs](#61-multi-modal-dllms)
    - [Vision-Language-Action (VLA)](#62-vision-language-action-vla)
    - [Autonomous Driving / World Models](#63-autonomous-driving--world-models)
7. [**Agentic & Tool-Use dLLMs**](#7-agentic--tool-use-dllms)
8. [**Theory, Guidance & Applications**](#8-theory-guidance--applications)
    - [Theory & Analysis](#81-theory--analysis)
    - [Guidance & Downstream Applications](#82-guidance--downstream-applications)
9. [**Seminal Diffusion Papers**](#9-seminal-diffusion-papers)

---

## 1. Surveys & Useful Resources

### 📚 Blogs & Reports
- [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/)
- [Mercury (Inception Labs)](https://www.inceptionlabs.ai/blog/introducing-mercury)
- [Dream-7B](https://hkunlp.github.io/blog/2025/dream/)
- [DreamOn](https://hkunlp.github.io/blog/2025/dreamon/)
- [LLaDA2.X (InclusionAI / Ant Group)](https://github.com/inclusionAI/LLaDA2.X)
- [W1-4B-dLLM (Whaletech AI)](https://huggingface.co/WhaletechAI/W1-4B-dLLM-Base) ([Demo](https://vibe.whaletech.ai/))
- [What are Diffusion Models? (Lilian Weng)](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [Generative Modeling by Estimating Gradients (Yang Song)](https://yang-song.net/blog/2021/score/)
- [DiffusionGemma Explained (ML@Berkeley)](https://mlberkeley.substack.com/p/the-annotated-diffusiongemma)

### 📝 Survey & Perspective Papers
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Representing Text for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.08555) | 2026.12 | Arxiv | Surveys continuous text representations for diffusion training, generation, and decoding |
| [Diffusion Language Models: Foundations and Frontiers of Non-Autoregressive Language Generation](https://aclanthology.org/2026.aacl-tutorials.6/) | 2026.11 | AACL Tutorial | Introduces text diffusion formulations, training, and inference for NLP researchers |
| [Continuous-Space Diffusion and Flow Language Models: A Survey](https://www.preprints.org/manuscript/202611.1395) | 2026.11 | Preprints.org | Surveys latent representations, generative transitions, and readouts for text |
| [How To Build A Modern Diffusion Language Model](https://arxiv.org/abs/2610.33391) | 2026.10 | Arxiv | Explains practical decisions in building modern diffusion language models |
| [Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese](https://arxiv.org/abs/2610.40533) | 2026.10 | Arxiv | Documents training small autoregressive and masked diffusion models for Portuguese |
| [Diffusion Language Models for Mobile Edge Agentic AI: Foundations, Applications, and Challenges](https://arxiv.org/abs/2609.04778) | 2026.09 | Arxiv | Surveys diffusion language models for resource-constrained mobile agents |
| [Self-Orchestrating Language Models: Leveraging Semantic Dependence for Efficient Inference](https://arxiv.org/abs/2609.14850) | 2026.09 | Arxiv | Studies semantic dependence for efficient parallel language model inference |
| [Is Multimodal Speculative Decoding Ready for Diffusion-Based Parallel Drafting? A Survey and Empirical Diagnosis](https://arxiv.org/abs/2608.20743) | 2026.08 | Arxiv | Benchmarks parallel multimodal drafting across tree and verification strategies |
| [Accelerating Masked Diffusion Large Language Models: A Survey of Efficient Inference Techniques](https://arxiv.org/abs/2607.12829) | 2026.07 | IJCAI | Decomposes inference latency to compare masked diffusion acceleration techniques |
| [Discrete Diffusion Models: A Unified Framework from Tokenization to Generation](https://arxiv.org/abs/2607.13431) | 2026.07 | Arxiv | Unifies discrete diffusion through state-space design and tokenization |
| [A Tutorial on Diffusion Theory: From Differential Equations to Diffusion Models](https://arxiv.org/abs/2605.22586) | 2026.05 | Arxiv | Derives diffusion training objectives from stochastic differential equations |
| [Efficient Diffusion Language Models: A Comprehensive Survey](https://www.authorea.com/users/1021451/articles/1381451-efficient-diffusion-language-models-a-comprehensive-survey) | 2026.01 | EMNLP Findings | Surveys efficient architectures, training, and inference for diffusion language models |
| [Top 10 Open Challenges Steering the Future of Diffusion Language Model and Its Variants](https://arxiv.org/abs/2601.14041) | 2026.01 | Arxiv | Outlines infrastructure, reasoning, optimization, and multimodal research challenges |
| [Diffusion-based Large Language Models Survey](https://www.techrxiv.org/users/952417/articles/1321784-diffusion-based-large-language-models-survey) | 2025.08 | TechRxiv | Reviews diffusion language architectures, training objectives, and decoding methods |
| [A Survey on Parallel Text Generation: From Parallel Decoding to Diffusion Language Models](https://arxiv.org/pdf/2508.08712v2) | 2025.08 | Arxiv | Surveys parallel text generation from decoding accelerators to diffusion models |
| [A Survey on Diffusion Language Models](https://arxiv.org/abs/2508.10875) | 2025.08 | Arxiv | Reviews diffusion language model design, scaling, and open challenges |
| [Discrete Diffusion in Large Language and Multimodal Models: A Survey](https://arxiv.org/pdf/2506.13759) | 2025.06 | Arxiv | Surveys discrete diffusion architectures for language and multimodal generation |
| [A Survey of Diffusion Models in NLP](https://arxiv.org/abs/2305.14671) | 2023.05 | Arxiv | Reviews diffusion formulations and applications across natural language processing |
| [Diffusion Models for Non-autoregressive Text Generation: A Survey](https://arxiv.org/abs/2303.06574) | 2023.03 | IJCAI | Surveys early non-autoregressive text generation methods based on diffusion |

---

## 2. Core Methodologies

### 2.1 Discrete & Masked Diffusion
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | 2026.12 | ICLR | Models joint missing-token distributions with lightweight conditional random fields |
| [Don't Restart the Loop: Carrying State in Looped Diffusion Language Models](https://arxiv.org/abs/2612.24815) | 2026.12 | Arxiv | Carries hidden states across denoising steps and recurrent loop iterations |
| [Teaching Masked Diffusion Language Models to Say Nothing](https://arxiv.org/abs/2612.16095) | 2026.12 | Arxiv | Trains a null token to abstain within fixed masked templates |
| [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | 2026.12 | Arxiv | Combines absorbing-mask diffusion with bidirectional RWKV recurrence for long-context generation |
| [On the Importance of Hidden-State Refinement in Masked Diffusion Language Models](https://arxiv.org/abs/2611.32416) | 2026.11 | Arxiv | Cross-step hidden-state refinement |
| [Empowering Masked Diffusion Models to Self-Correct with Leave-One-Out Transformers](https://arxiv.org/abs/2611.19127) | 2026.11 | NeurIPS | Improves leave-one-out denoisers and reduces masked diffusion loss variance |
| [Clover-35B-A3B-Preview Technical Report](https://arxiv.org/abs/2611.24636) | 2026.11 | Arxiv | Introduces a sparse 35B diffusion language model with a thinking mode |
| [dLoop: Looped Diffusion Language Models via Recurrent Latent Refinement](https://arxiv.org/abs/2611.26275) | 2026.11 | Arxiv | Looped latent refinement |
| [Know When to Hold 'em: Correct-Token Retention in Uniform-State Diffusion Language Models](https://arxiv.org/abs/2610.01275) | 2026.10 | ICLR | Trains uniform denoisers to retain correct tokens during iterative revision |
| [ALoDLM: Adaptively Looped Diffusion Language Models](https://arxiv.org/abs/2610.04198) | 2026.10 | ICLR | Adaptive recurrent architecture |
| [Trust but Verify: Designing Region-Inhomogeneous Forward Dynamics for Discrete Diffusion](https://arxiv.org/abs/2610.22380) | 2026.10 | NeurIPS Workshop | Uses different corruption rates for observed and missing tokens |
| [Multi-Stream Residual Computation in Diffusion Language Models](https://arxiv.org/abs/2610.18407) | 2026.10 | Arxiv | Routes token roles across separate residual streams during denoising |
| [Breaking Diffusion: Parallel Reasoning with Draft Refinement](https://arxiv.org/abs/2610.26542) | 2026.10 | Arxiv | Uniform corruption, draft refinement |
| [Learning to Couple: Context-Adaptive Joint Denoising for Diffusion Language Models](https://arxiv.org/abs/2610.25723) | 2026.10 | ICLR | Context-adaptive joint denoising |
| [Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks](https://arxiv.org/abs/2610.28543) | 2026.10 | ICLR | Represents partial uncertainty as evolving candidate sets at each token position |
| [Hierarchical Masked Diffusion Language Models](https://arxiv.org/abs/2610.29255) | 2026.10 | Arxiv | Hierarchical masked diffusion |
| [Looped Uniform Diffusion Language Models](https://arxiv.org/abs/2610.30066) | 2026.10 | Arxiv | Looped uniform diffusion |
| [Birth, Death and Diff: Insertion-Based Sequence Generation with Corrections](https://arxiv.org/abs/2610.34310) | 2026.10 | Arxiv | Insertion and deletion |
| [TDLM: Adaptive Temporal Integration for Diffusion Language Models](https://arxiv.org/abs/2610.36940) | 2026.10 | Arxiv | Lets unresolved tokens attend to their past denoiser states |
| [Sparse Text Diffusion under Dual Budgets: Context Connectivity and Expert Activation](https://arxiv.org/abs/2610.41487) | 2026.10 | Arxiv | Sparse attention and experts |
| [A Ticket from Marginals to Joints: Coupled-Noise Distillation for One-Step Block Generation in Diffusion Language Models](https://arxiv.org/abs/2609.06324) | 2026.09 | Arxiv | Distills correlated noise into coherent one-step token blocks |
| [Representation-based Masked Diffusion Model](https://arxiv.org/abs/2609.12382) | 2026.09 | EMNLP Findings | Conditions masked text denoising on learned sequence representations |
| [DA-DLM: Explicitly Modeling Token Dependencies in Diffusion Language Models](https://arxiv.org/abs/2609.15070) | 2026.09 | EMNLP | Models token dependencies with a position-oriented directed acyclic graph |
| [Register Tokens for Bounded-State Reasoning in Diffusion Language Models](https://arxiv.org/abs/2609.16372) | 2026.09 | Arxiv | Carries reasoning information across blocks through a bounded set of registers |
| [Circuit Hypernetworks for Quantum-Augmented Diffusion Language Models](https://arxiv.org/abs/2609.24657) | 2026.09 | Arxiv | Synthesizes token-specific quantum circuits within a masked diffusion model |
| [Less Uniform Discrete Diffusion is More Powerful and Scalable](https://arxiv.org/abs/2609.35817) | 2026.09 | EMNLP | Changes the uniform corruption process to improve discrete diffusion scaling |
| [Learning to Re-Draft: A Variational Stackelberg Game for Discrete Diffusion](https://arxiv.org/abs/2609.35166) | 2026.09 | Arxiv | Learns a semantic corruption process through a variational Stackelberg game |
| [E-MoE: Enhanced Mixture-of-Experts for Non-Factorized Diffusion Language Models](https://arxiv.org/abs/2609.37533) | 2026.09 | ICLR | Models parallel token dependencies through a non-factorized mixture of experts |
| [Time-Anchored Diffusion Language Models: Latent-Space Caching for Fast Generation](https://arxiv.org/abs/2609.37924) | 2026.09 | ICLR | Learns time-conditioned latent anchors for reuse during generation |
| [On Trajectory-Aware Training for Masked Diffusion Language Models](https://arxiv.org/abs/2609.37974) | 2026.09 | ICLR | Trains on model-generated denoising trajectories with differentiable updates |
| [Alpha Diffusion Language Models: Factorization Alone Is Not the Problem](https://arxiv.org/abs/2609.38066) | 2026.09 | ICLR | Replaces tokenwise cross-entropy with a sequence-level alpha loss |
| [Acceleration of Diffusion Language Model through Discrete Average Generator](https://arxiv.org/abs/2609.38364) | 2026.09 | Arxiv | Learns average continuous-time Markov generators to reduce sampling steps |
| [InfoDLM: an Information-Adaptive Framework for Discrete Diffusion Language Model Pretraining](https://proceedings.mlr.press/v306/jing26g.html) | 2026.09 | ICML | Learns an information-gain masking policy during discrete diffusion pretraining |
| [Semantic Diffusion Language Models via Low-Rank Corruption](https://openreview.net/forum?id=KJlx4wRnPJ) | 2026.09 | ICLR | Corrupts tokens using low-rank semantic substitution kernels during diffusion |
| [Error-Aware Flexible-Length Diffusion Language Model](https://openreview.net/forum?id=kBBg5ns9EU) | 2026.09 | ICLR | Learns insertion and deletion for flexible-length diffusion error correction |
| [Non-Markovian Uniform-State Diffusion Language Models](https://openreview.net/forum?id=USbMFtr7jD) | 2026.09 | ICLR | Designs non-Markovian couplings for uniform-state diffusion with shared optimal predictors |
| [Dependency-Structured Generation with Masked Diffusion Language Models](https://openreview.net/forum?id=ZZnPPrOTIA) | 2026.09 | ICLR | Models dependency-structured token generation with reveal prerequisite graphs |
| [Dependency-Aware Masking for Parallel Decoding in Masked Diffusion Language Models](https://openreview.net/forum?id=UVFPueQBHL) | 2026.09 | ICLR | Trains diffusion models with dependency-informed masking schedules |
| [Scaling Order Learning for Diffusion LLMs](https://openreview.net/forum?id=eJzqNAI5SN) | 2026.09 | ICLR | Learns example-dependent reveal-order distributions through variational diffusion training |
| [Rethinking Tokenization for Discrete Diffusion Language Models](https://openreview.net/forum?id=FJcQxyHcM7) | 2026.09 | ICLR | Analyzes tokenizer-induced factorization error and proposes weighted mutual-information merges |
| [LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models](https://arxiv.org/abs/2608.03457) | 2026.08 | ICLR | Scales sparse diffusion pretraining to 30B parameters with 3B active |
| [MDLMPE: Distribution Aware Positional Encoding for Masked Diffusion Language Models](https://arxiv.org/abs/2608.03769) | 2026.08 | Arxiv | Designs positional encodings around masked diffusion's input distribution |
| [Retrofitting Linear Attention into Diffusion Language Models](https://arxiv.org/abs/2608.06628) | 2026.08 | Arxiv | Keeps exact within-block attention and applies linear attention to history |
| [Reducing Pretraining-Generation Mismatch in Diffusion Language Models](https://arxiv.org/abs/2608.09424) | 2026.08 | Arxiv | Preserves a clean prefix while denoising the suffix during training |
| [Tensor-Train Joint Modeling for Few-Step Discrete Diffusion](https://arxiv.org/abs/2607.03788) | 2026.07 | Arxiv | Uses tensor trains to model joint token distributions in few steps |
| [PreDiff-LM: Pretrained Discrete Masked Diffusion Language Modeling with Hybrid Attention](https://arxiv.org/abs/2607.25157) | 2026.07 | Arxiv | Adapts pretrained weights to masked diffusion with hybrid attention |
| [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) | 2026.07 | Arxiv | Refines 256-token blocks in parallel with a discrete diffusion language model |
| [Mean-to-Score Discrete Diffusion: Posterior-Mean Denoisers for Score Entropy](https://arxiv.org/abs/2607.21372) | 2026.07 | Arxiv | Converts clean-token posterior means to scores through exact kernel-dependent maps |
| [From Interface to Inference: Eliciting Any-Order Inference from Any-Order Models](https://arxiv.org/abs/2607.26504) | 2026.07 | NeurIPS Workshop | Uses insertion and latent-space diffusion to enable any-order inference |
| [Forward-Free Diffusion Language Models with BPTT-Free Looped Refinement](https://arxiv.org/abs/2606.08357) | 2026.06 | Arxiv | Trains recurrent denoising without a hand-designed forward process |
| [Semantic DLM+: Improving Diffusion Language Models through Bias-variance Trade-off in Transition Kernel Design](https://arxiv.org/abs/2606.15327) | 2026.06 | NeurIPS | Analyzes generalization trade-offs in designing semantic diffusion transition kernels |
| [VoidPadding: Let [VOID] Handle Padding in Masked Diffusion Language Models so that [EOS] Can Focus on Semantic Termination](https://arxiv.org/abs/2606.17999) | 2026.06 | Arxiv | Separates padding from semantic termination with a dedicated VOID token |
| [Sumi: Open Uniform Diffusion Language Model from Scratch](https://arxiv.org/abs/2606.19005) | 2026.06 | Arxiv | Pretrains an open 7B uniform diffusion language model from scratch |
| [Improved Large Language Diffusion Models](https://arxiv.org/abs/2606.25331) | 2026.06 | Arxiv | Scales fully bidirectional masked diffusion pretraining and instruction tuning |
| [Bifocal Diffusion Language Models: Asymmetric Bidirectional Context for Parallel Generation](https://arxiv.org/abs/2606.27732) | 2026.06 | Arxiv | Uses asymmetric bidirectional context to support cached parallel generation |
| [Drifting Objectives for Refining Discrete Diffusion Language Models](https://arxiv.org/abs/2605.19470) | 2026.05 | Arxiv | Adapts a drifting objective to differentiable categorical token predictions |
| [Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](https://arxiv.org/abs/2605.22967) | 2026.05 | ICLR | Learns per-token recurrent latent relays across masked denoising steps |
| [Introspective Diffusion Language Models (I-DLM)](https://arxiv.org/abs/2604.11035) | 2026.04 | COLM | Verifies previous tokens while advancing parallel diffusion generation |
| [W1-4B-dLLM (WhaletechAI)](https://huggingface.co/WhaletechAI/W1-4B-dLLM-Base) | 2026.04 | HF Model | Releases a 4B masked diffusion checkpoint for text generation; [demo](https://vibe.whaletech.ai/) |
| [Expert-Choice Routing Enables Adaptive Computation in Diffusion Language Models](https://arxiv.org/abs/2604.01622) | 2026.04 | COLM | Adjusts expert-choice routing capacity by denoising timestep |
| [Rethinking Token Prediction: Tree-Structured Diffusion Language Model](https://arxiv.org/abs/2604.03537) | 2026.04 | Arxiv | Traverses a token tree to avoid full-vocabulary prediction |
| [Generalized Discrete Diffusion from Snapshots](https://arxiv.org/abs/2603.21342) | 2026.03 | Arxiv | Supports arbitrary discrete noising processes from observed corruption snapshots |
| [Diffutron: A Masked Diffusion Language Model for Turkish Language](https://arxiv.org/abs/2603.20466) | 2026.03 | Arxiv | Trains a compact masked diffusion model for Turkish |
| [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/abs/2602.08676) | 2026.02 | Arxiv | Trains block diffusion to fill masks and revise visible tokens |
| [Scaling Beyond Masked Diffusion Language Models](https://arxiv.org/abs/2602.15014) | 2026.02 | ICML | Measures scaling laws for uniform and interpolating discrete diffusion |
| [dLLM: Simple Diffusion Language Modeling](https://arxiv.org/abs/2602.22661) | 2026.02 | Arxiv | Unifies diffusion language model training, inference, and evaluation in one framework |
| [Beyond Hard Masks: Progressive Token Evolution for Diffusion Language Models](https://arxiv.org/abs/2601.07351) | 2026.01 | ACL | Replaces hard masks with evolving token distributions during denoising |
| [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745v1) | 2025.12 | Arxiv | Scales masked block diffusion to 16B and 100B MoE models |
| [DiffuMamba: High-Throughput Diffusion LMs with Mamba Backbone](https://arxiv.org/abs/2511.15927) | 2025.11 | ICML | Combines bidirectional Mamba with a masked diffusion objective |
| [TiDAR: Think in Diffusion, Talk in Autoregression](https://arxiv.org/abs/2511.08923v1) | 2025.11 | Arxiv | Drafts with diffusion and samples autoregressively in one forward pass |
| [C2DLM: Causal Concept-Guided Diffusion Large Language Models](https://arxiv.org/abs/2511.22146v1) | 2025.11 | ACL Findings | Guides diffusion attention using concept-level causal graphs from a teacher |
| [UltraLLaDA: Scaling Context to 128K](https://arxiv.org/abs/2510.10481) | 2025.10 | ICLR | Extends LLaDA to 128K context with diffusion-aware positional tuning |
| [Next Semantic Scale Prediction via Hierarchical Diffusion Language Models](https://arxiv.org/abs/2510.08632) | 2025.10 | NeurIPS | Models several semantic scales with hierarchical discrete diffusion |
| [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206v1) | 2025.10 | ICLR | Blends mask embeddings with previous top-token predictions |
| [Variational Masked Diffusion Models](https://arxiv.org/abs/2510.23606v1) | 2025.10 | Arxiv | Adds latent variables to capture dependencies between parallel updates |
| [Diffusion LLM with Native Variable Generation Lengths: Let [EOS] Lead the Way](https://arxiv.org/abs/2510.24605v1) | 2025.10 | Arxiv | Learns variable-length generation through native end-of-sequence prediction |
| [Masked Diffusion Models as Energy Minimization](https://arxiv.org/abs/2509.13866v1) | 2025.09 | NeurIPS | Interprets masked diffusion as discrete optimal-transport energy minimization |
| [Sequential Diffusion Language Models](https://arxiv.org/abs/2509.24007v1) | 2025.09 | EMNLP | Learns adaptive block lengths through next-sequence prediction |
| [LLaDA-MoE: A Sparse MoE Diffusion Language Model](https://arxiv.org/abs/2509.24389v1) | 2025.09 | Arxiv | Pretrains a sparse mixture-of-experts diffusion model from scratch |
| [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487v1) | 2025.08 | Arxiv | Scales masked diffusion to 7B with context-adaptive token noise scheduling |
| [LongLLaDA: Unlocking Long Context Capabilities in Diffusion LLMs](https://arxiv.org/abs/2506.14429v2) | 2025.06 | AAAI | Extends LLaDA context with training-free RoPE extrapolation |
| [Esoteric Language Models (Eso-LMs)](https://arxiv.org/pdf/2506.01928) | 2025.06 | ICML | Combines autoregressive and masked diffusion generation in a single model |
| [Edit Flows: Flow Matching with Edit Operations](https://arxiv.org/pdf/2506.09018) | 2025.06 | Arxiv | Generalizes masked diffusion with discrete insertions, deletions, and substitutions |
| [Anchored Diffusion Language Model (ADLM)](https://arxiv.org/abs/2505.18456) | 2025.05 | NeurIPS | Predicts informative anchor tokens before denoising the remaining positions |
| [Non-Markovian Discrete Diffusion with Causal Language Models](https://arxiv.org/abs/2502.09767v1) | 2025.02 | NeurIPS | Uses causal trajectory history to refine earlier discrete denoising states |
| [Large Language Diffusion Models (LLaDA)](https://arxiv.org/abs/2502.09992) | 2025.02 | NeurIPS | Pretrains and instruction-tunes an 8B masked diffusion language model |
| [Conditional MASK Discrete Diffusion Language Model](https://arxiv.org/abs/2411.06438) | 2024.11 | EMNLP | Combines conditional masked modeling with entropy-adaptive Gibbs sampling |
| [Scaling up Masked Diffusion Models on Text (SMDM)](https://arxiv.org/abs/2410.18514) | 2024.10 | ICLR | Scales masked text diffusion and introduces unsupervised classifier-free guidance |
| [Energy-Based Diffusion Language Models for Text Generation (EDLM)](https://arxiv.org/abs/2410.21357) | 2024.10 | ICLR | Adds sequence-level energy corrections to diffusion token predictions |
| [Simplified and Generalized Masked Diffusion for Discrete Data (MD4)](https://arxiv.org/pdf/2406.04329) | 2024.06 | NeurIPS | Reduces the masked diffusion objective to weighted cross-entropy |
| [Simple and Effective Masked Diffusion Language Models (MDLM)](https://arxiv.org/abs/2406.07524) | 2024.06 | NeurIPS | Simplifies absorbing-state diffusion with a substitution parameterization |
| [Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data (RADD)](https://arxiv.org/abs/2406.03736) | 2024.06 | ICLR | Unifies absorbing diffusion with time-independent clean-token conditionals |
| [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD)](https://proceedings.mlr.press/v235/lou24a.html) | 2023.10 | ICML | Learns discrete score ratios with score entropy |
| [Diffusion Language Models Can Perform Many Tasks with Scaling and Instruction-Finetuning](https://arxiv.org/abs/2308.12219) | 2023.08 | Arxiv | Scales masked pretraining and instruction tuning across language tasks |
| [David helps Goliath: Inference-Time Collaboration Between Small and Large Diffusion LMs](https://arxiv.org/abs/2305.14771) | 2023.05 | NAACL | Combines a general diffusion model with specialist models at inference |
| [TESS: Text-to-Text Self-Conditioned Simplex Diffusion](https://arxiv.org/abs/2305.08379) | 2023.05 | EACL | Self-conditions diffusion over the logit simplex for text generation |
| [A Reparameterized Discrete Diffusion Model for Text Generation](https://arxiv.org/abs/2302.05737) | 2023.02 | COLM | Reparameterizes discrete diffusion sampling to improve text generation |
| [DiffusionBERT: Improving Generative Masked Language Models](https://aclanthology.org/2023.acl-long.248.pdf) | 2022.11 | ACL | Adapts pretrained BERT to discrete diffusion for text generation |
| [DiffusER: Discrete Diffusion via Edit-based Reconstruction](https://arxiv.org/abs/2210.16886) | 2022.10 | ICLR | Denoises sequences through insertions, deletions, and substitutions |

### 2.2 Continuous & Latent Space Diffusion
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [PITA: Unified Multimodal Flow Modeling in Raw Pixel Space](https://arxiv.org/abs/2612.30448) | 2026.12 | Arxiv | Trains continuous text flows with detached discrete token readout supervision |
| [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs](https://arxiv.org/abs/2612.16310) | 2026.12 | Arxiv | Refines continuous unresolved token states before confidence-based discrete commitment |
| [Unified Continuous Diffusion for Multimodal Modeling](https://arxiv.org/abs/2612.06732) | 2026.12 | Arxiv | Trains continuous language denoisers jointly with image generation from scratch |
| [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) | 2026.12 | Arxiv | Trains an 8B embedding-flow language model with variational flow matching |
| [Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](https://arxiv.org/abs/2610.00894) | 2026.10 | ICLR | Coordinates semi-autoregressive diffusion with block or sliding-window schedules |
| [Scaling and Distilling Text Embeddings for Better Diffusibility](https://arxiv.org/abs/2610.01016) | 2026.10 | ICLR | Text embedding geometry |
| [Hierarchical Continuous Diffusion Language Models](https://arxiv.org/abs/2610.02193) | 2026.10 | ICLR | Hierarchical continuous states |
| [Large Language Continuous Diffusion Models](https://arxiv.org/abs/2610.02665) | 2026.10 | ICLR | Denoises low-dimensional token embeddings using steerable ODE/SDE trajectories |
| [Denoising Hierarchical Representations: Joint Continuous Diffusion for Language Modeling](https://arxiv.org/abs/2610.08738) | 2026.10 | Arxiv | Hierarchical continuous representations |
| [Noise Your Prompt: Noising Conditioning Tokens in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.09145) | 2026.10 | TMLR | Adds noise to conditioning prompts during continuous diffusion training |
| [Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization](https://arxiv.org/abs/2610.09311) | 2026.10 | ICLR | Compressed block latents |
| [On the Design Space of Continuous Diffusion Language Models](https://arxiv.org/abs/2610.13834) | 2026.10 | ICLR | Continuous diffusion, discrete reveals |
| [Designing Transformers for Continuous Diffusion Language Models](https://arxiv.org/abs/2610.22330) | 2026.10 | Arxiv | Continuous denoiser architecture |
| [LLaCO: Continuous Diffusion for Large Language Models with Competition-Aware Semantic Scheduling](https://arxiv.org/abs/2610.32604) | 2026.10 | Arxiv | Schedules spherical text diffusion according to how token identity decays |
| [Spherical Brownian Diffusion for Language Modeling](https://arxiv.org/abs/2610.35101) | 2026.10 | ICLR | Spherical Brownian diffusion |
| [Repurposing Pre-trained LLMs as High Fidelity Continuous Text Autoencoders](https://arxiv.org/abs/2609.27248) | 2026.09 | Arxiv | Reuses pretrained decoder-only language models as continuous text autoencoders |
| [ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks](https://arxiv.org/abs/2609.29102) | 2026.09 | Arxiv | Aligns denoiser features and jointly diffuses teacher representations |
| [One Latent, Many Tokens: Jointly Learning Compressed Embeddings for Efficient Language Diffusion](https://arxiv.org/abs/2609.33698) | 2026.09 | Arxiv | Jointly learns compressed text embeddings and their diffusion model |
| [Simplex Diffusion Models](https://arxiv.org/abs/2609.35553) | 2026.09 | ICLR | Diffuses probability vectors on the simplex to represent uncertainty over categories |
| [A Spectral Perspective on Continuous Diffusion Language Models](https://openreview.net/forum?id=9D0MMjtW7l) | 2026.09 | ICLR | Separates low- and high-frequency components during continuous text diffusion |
| [Simplex Relaxation for Discrete Diffusion](https://arxiv.org/abs/2608.10615) | 2026.08 | ICLR | Augments uniform categorical diffusion with auxiliary simplex-valued states |
| [AURORA-LM: Autoencoding Unified Representation for Continuous-Latent Diffusion Language Modeling](https://arxiv.org/abs/2608.02602) | 2026.08 | ICLR | Separates construction of decodable text latents from their diffusion dynamics |
| [Towards Closing the Autoregressive Gap via Entropy-Gated Continuous Bitstream Diffusion](https://arxiv.org/abs/2605.07013) | 2026.05 | NeurIPS | Jointly denoises fixed-width binary codes to generate discrete text tokens |
| [TextLDM: Language Modeling with Continuous Latent Diffusion](https://arxiv.org/abs/2605.07748) | 2026.05 | Arxiv | Trains a latent diffusion transformer over autoencoded text representations |
| [How to Train Your Latent Diffusion Language Model Jointly With the Latent Space](https://arxiv.org/abs/2605.07933) | 2026.05 | NeurIPS | Jointly trains the text encoder, diffusion prior, and text decoder |
| [BitLM: Unlocking Multi-Token Language Generation with Bitwise Continuous Diffusion](https://arxiv.org/abs/2605.11577) | 2026.05 | Arxiv | Denoises multiple binary token representations with a lightweight continuous head |
| [Language Generation as Optimal Control: Closed-Loop Diffusion in Latent Control Space](https://arxiv.org/abs/2605.14531) | 2026.05 | Arxiv | Formulates latent text denoising as closed-loop stochastic optimal control |
| [Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](https://arxiv.org/abs/2605.18530) | 2026.05 | NeurIPS | Compares continuous and discrete diffusion scaling with matched architectures |
| [LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](https://arxiv.org/abs/2604.11748) | 2026.04 | NeurIPS | Derives an ODE-based flow-matching objective for text embedding diffusion |
| [Scaling Properties of Continuous Diffusion Spoken Language Models](https://arxiv.org/abs/2604.24416) | 2026.04 | Arxiv | Measures how spoken diffusion language models scale using phoneme distributions |
| [CoDAR: Continuous Diffusion Language Models are More Powerful Than You Think](https://arxiv.org/abs/2603.02547) | 2026.03 | EMNLP | Pairs continuous text denoising with context-sensitive autoregressive decoding |
| [Stop-Think-AutoRegress: Language Modeling with Latent Diffusion Planning](https://arxiv.org/abs/2602.20528) | 2026.02 | COLM | Plans in a continuous latent space before autoregressive text realization |
| [Coevolutionary Continuous Discrete Diffusion: Latent Reasoner](https://arxiv.org/abs/2510.03206) | 2025.10 | ICML | Couples latent reasoning with discrete diffusion over text tokens |
| [PLANNER: Generating Diversified Paragraph via Latent Language Diffusion Model](https://arxiv.org/abs/2306.02531) | 2023.06 | NeurIPS | Generates global semantic latents before autoregressive paragraph realization |
| [Likelihood-Based Diffusion Language Models (Plaid)](https://papers.nips.cc/paper_files/paper/2023/hash/35b5c175e139bff5f22a5361270fce87-Abstract-Conference.html) | 2023.05 | NeurIPS | Improves likelihood training through learned embeddings and noise schedules |
| [DINOISER: Diffused Conditional Sequence Learning by Manipulating Noises](https://arxiv.org/abs/2302.10025) | 2023.02 | TACL | Adjusts training noise ranges and amplifies source conditioning |
| [Latent Diffusion for Language Generation](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2a2bd5d5051ff6af52e1ef60aefd255-Abstract-Conference.html) | 2022.12 | NeurIPS | Denoises compact text-autoencoder latents before decoding to words |
| [Diffusion Glancing Transformer for Parallel Sequence to Sequence Learning](https://arxiv.org/abs/2212.10240) | 2022.12 | NAACL | Uses modality diffusion and residual glancing for parallel sequence generation |
| [Empowering Diffusion Models on the Embedding Space for Text Generation](https://arxiv.org/abs/2212.09412) | 2022.12 | NAACL | Improves embedding-space denoising with anchor loss and noise scheduling |
| [Text Generation with Diffusion Language Models: A Pre-training Approach with Continuous Paragraph Denoise](https://arxiv.org/abs/2212.11685) | 2022.12 | ICML | Pretrains a diffusion decoder to reconstruct corrupted paragraph embeddings |
| [SSD-LM: Semi-autoregressive Simplex-based Diffusion for Modular Control](https://aclanthology.org/2023.acl-long.647.pdf) | 2022.10 | ACL | Applies Gaussian diffusion over vocabulary logits and supports modular classifier guidance |
| [DiffuSeq: Sequence to Sequence Text Generation](https://arxiv.org/abs/2210.08933) | 2022.10 | ICLR | Generates target sequences with source-conditioned embedding diffusion |
| [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217) | 2022.05 | NeurIPS | Steers continuous token embeddings with differentiable attribute objectives |

### 2.3 AR-to-Diffusion Adaptation
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | 2026.12 | Arxiv | Trains switchable low-rank adapters on frozen autoregressive checkpoints |
| [Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking](https://arxiv.org/abs/2612.27166) | 2026.12 | Arxiv | Converts pretrained vision-language models with modality-aware token masking |
| [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs](https://arxiv.org/abs/2612.16310) | 2026.12 | Arxiv | Converts a 7B autoregressive model using endpoint and interior denoising |
| [Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor](https://arxiv.org/abs/2612.07364) | 2026.12 | Arxiv | Preserves a singleton attention anchor during autoregressive-to-block-diffusion conversion |
| [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) | 2026.12 | ICLR | Distills autoregressive sequence scores into bidirectional masked token reconstruction |
| [DiCALM: Converting Autoregressive Convolution-Attention Language Models into Discrete Diffusion Language Models](https://arxiv.org/abs/2611.33919) | 2026.11 | EACL | Converts LFM2 convolution–attention models to masked diffusion generation |
| [Context-Tower Conversion Preserves Generation While Freezing Retains Knowledge: Low-Budget AR-to-Diffusion Conversion of MoE LLMs](https://arxiv.org/abs/2610.02657) | 2026.10 | Arxiv | Low-budget AR conversion |
| [LED: Improving Masked Diffusion Language Models by Lookahead Editing](https://arxiv.org/abs/2610.23122) | 2026.10 | ICLR | Qwen conversion, lookahead editing |
| [HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget](https://arxiv.org/abs/2610.34582) | 2026.10 | Arxiv | Small MoE conversion |
| [BYOD: Build Your Own DLM - Efficient Autoregressive-to-Diffusion Language Model Conversion](https://arxiv.org/abs/2610.41574) | 2026.10 | Arxiv | Converts pretrained autoregressive models to diffusion with low-rank adapters |
| [dQwen3.5: Hybrid-Attention Diffusion Language Models](https://arxiv.org/abs/2609.20751) | 2026.09 | Arxiv | Adapts hybrid-attention Qwen3.5 checkpoints to diffusion generation |
| [DreamingGoose: Staged Distillation from Autoregressive Transformers to Bidirectional Recurrent Diffusion Language Models](https://arxiv.org/abs/2609.34253) | 2026.09 | Arxiv | Converts autoregressive transformers into bidirectional recurrent denoisers through staged distillation |
| [d-OPD: Future-Aware On-Policy Distillation for Block Diffusion Language Models](https://arxiv.org/abs/2609.35362) | 2026.09 | ICLR | Distills block denoisers using future-aware feedback on their own generations |
| [Scaling Order Learning for Diffusion LLMs](https://openreview.net/forum?id=eJzqNAI5SN) | 2026.09 | ICLR | Converts autoregressive checkpoints through learned-order continued diffusion pretraining |
| [UNIFUSION: Adapting Autoregressive Language Models into Discrete Diffusion under a Unified Reverse-Rate Objective](https://arxiv.org/abs/2607.24507) | 2026.07 | Arxiv | Continually pretrains GPT-2 checkpoints under a unified discrete reverse-rate objective |
| [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) | 2026.07 | Arxiv | Converts Gemma 4 with denoising fine-tuning, reinforcement learning, and sampler distillation |
| [Data-Efficient Autoregressive-to-Diffusion Language Models via On-Policy Distillation](https://arxiv.org/abs/2606.06712) | 2026.06 | Arxiv | Distills autoregressive teachers on samples from the diffusion student |
| [Nemotron-Labs-TwoTower: Diffusion Language Modeling with Pretrained Autoregressive Context](https://arxiv.org/abs/2606.26493) | 2026.06 | Arxiv | Pairs a frozen autoregressive context tower with a block denoiser |
| [Where Should Diffusion Enter a Language Model? Geometry-Guided Hidden-State Replacement](https://arxiv.org/abs/2605.14368) | 2026.05 | Arxiv | Uses hidden-state geometry to choose where diffusion enters a pretrained model |
| [Efficient-DLM: From Autoregressive to Diffusion Language Models, and Beyond in Speed](https://arxiv.org/abs/2512.14067v1) | 2025.12 | ICML | Revises attention and objectives for efficient autoregressive-to-diffusion conversion |
| [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745v1) | 2025.12 | Arxiv | Converts pretrained MoE models via a three-stage block-size schedule |
| [From Next-Token to Next-Block: Principled Adaptation Path](https://arxiv.org/abs/2512.06776) | 2025.12 | NeurIPS | Converts next-token predictors to next-block generators while retaining long-context capabilities |
| [SDAR: A Synergistic Diffusion-AutoRegression Paradigm](https://arxiv.org/abs/2510.06303) | 2025.10 | ACL Findings | Combines autoregressive training with parallel block denoising |
| [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487v1) | 2025.08 | Arxiv | Initializes from Qwen2.5-7B and adapts it with masked diffusion training |
| [TESS 2: A Large-Scale Generalist Diffusion Language Model](https://arxiv.org/abs/2502.13917) | 2025.02 | ACL | Adapts Mistral to instruction following with simplex diffusion |
| [Large Language Models to Diffusion Finetuning](https://arxiv.org/abs/2501.15781) | 2025.01 | ICML | Fine-tunes pretrained language models to scale inference with denoising steps |
| [Scaling Diffusion Language Models via Adaptation from Autoregressive Models (DiffuLLM)](https://openreview.net/forum?id=j1tSLYKwg8) | 2024.10 | ICLR | Adapts GPT-2 and Llama 2 to diffusion language modeling |

### 2.4 Hybrid AR-Diffusion (Block / Forcing)
> A new section: hybrids that interleave block-level AR with intra-block diffusion, or "forcing" approaches that retain causal masks for KV-cache reuse.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [FlexDLLM: Diffuse When Possible, Autoregress When Necessary](https://www.alphaxiv.org/abs/2612.flexdllm-diffusion-autoregressive-inference) | 2026.12 | ICLR | Trains switchable adapters for parallel denoising and state-conditioned autoregressive repair |
| [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | 2026.12 | Arxiv | Pairs bidirectional masked block encoding with causal token decoding |
| [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | 2026.12 | Arxiv | Unifies autoregressive, standalone diffusion, and self-speculative generation in one backbone |
| [Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation](https://arxiv.org/abs/2610.31305) | 2026.10 | ICLR | Semantic latents, masked decoder |
| [Fast Block Diffusion Training via Multi-Mask Context Sharing](https://aclanthology.org/2026.emnlp-main.2034/) | 2026.10 | EMNLP | Shares clean context across multiple masked views during block diffusion training |
| [Unlocking Lossless Speedups in LLMs via Discrete Diffusion](https://arxiv.org/abs/2609.04010) | 2026.09 | Arxiv | Uses diffusion to sample multiple tokens from an autoregressive distribution |
| [Fixed State, Long Reach: What a Constant-Size Cache Buys Block Diffusion at Scale](https://arxiv.org/abs/2609.11998) | 2026.09 | ICLR | Compares recurrent, attention, and hybrid block denoisers with bounded state |
| [Zarya: A Hybrid Autoregressive--Masked Diffusion Language Model with Flexible Training and Dual-Mode Inference](https://arxiv.org/abs/2609.19868) | 2026.09 | Arxiv | Jointly trains masked diffusion and autoregressive objectives for dual-mode decoding |
| [Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding](https://arxiv.org/abs/2607.01775) | 2026.07 | ICML | Factorizes likelihood over flexible token sets with set-causal caching |
| [Training Hybrid Block Diffusion Language Models with Partial Bidirectionality](https://arxiv.org/abs/2607.02805) | 2026.07 | Arxiv | Restricts reverse Mamba scans to active blocks for exact caching |
| [Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://arxiv.org/abs/2607.05722) | 2026.07 | EMNLP | Trains one decoder jointly for autoregression and masked diffusion |
| [FLARE: Diffusion for Hybrid Language Model](https://arxiv.org/abs/2606.01774) | 2026.06 | NeurIPS | Converts hybrid-attention language models to diffusion for efficient inference |
| [BlockGen: Flexible Blockwise Sequence Modeling with Hybrid Samplers](https://arxiv.org/abs/2606.02241) | 2026.06 | Arxiv | Supports masked and uniform denoising with flexible blockwise samplers |
| [SemBlock: Semantic Boundary Dynamic Blocks for Diffusion LLMs](https://arxiv.org/abs/2606.04964) | 2026.06 | Arxiv | Learns discourse-aware boundaries for dynamically sized decoding blocks |
| [Multi-Block Diffusion Language Models](https://arxiv.org/abs/2606.29215) | 2026.06 | EMNLP | Extends block denoising across several blocks through multi-block teacher forcing |
| [Adaptive Block Diffusion: Resolving Training-Inference Mismatch in Diffusion Language Models](https://arxiv.org/abs/2606.29275) | 2026.06 | Arxiv | Trains over varying prefix and window sizes to match inference |
| [Beyond Block Boundaries: Multi-Block Editing for Diffusion Large Language Models](https://arxiv.org/abs/2607.22663) | 2026.06 | Arxiv | Revises already decoded blocks using context from neighboring blocks |
| [Dynamic Chunking for Diffusion Language Models](https://arxiv.org/abs/2605.15676) | 2026.05 | Arxiv | Learns content-dependent semantic chunks in place of fixed positional blocks |
| [Triplet-Block Diffusion RWKV](https://arxiv.org/abs/2605.25969) | 2026.05 | EMNLP Findings | Combines recurrent RWKV modeling with bidirectional block denoising |
| [Breaking Block Boundaries: Anchor-based History-stable Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2604.08964) | 2026.04 | ACL | Uses stable history anchors for dynamic decoding across block boundaries |
| [When to Commit? Towards Variable-Size Self-Contained Blocks for Discrete Diffusion Language Models](https://arxiv.org/abs/2604.23994) | 2026.04 | Arxiv | Commits variable-size blocks when they are sufficiently self-contained |
| [On the Trainability of Masked Diffusion Language Models via Blockwise Locality](https://arxiv.org/abs/2604.24832) | 2026.04 | NeurIPS Workshop | Introduces locality-aware blockwise objectives to stabilize ordered diffusion generation |
| [Swordsman: Entropy-Driven Adaptive Block Partition for Efficient Diffusion Language Models](https://arxiv.org/abs/2602.04399) | 2026.02 | ICML | Uses token entropy to set decoding block boundaries dynamically |
| [WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference](https://arxiv.org/abs/2512.22737v1) | 2025.12 | ICML | Uses standard causal attention for prefix-cache-friendly parallel denoising |
| [ReFusion: Diffusion LLM with Parallel Autoregressive Decoding](https://arxiv.org/abs/2512.13586v1) | 2025.12 | ICLR | Reorders token slots to interleave parallel denoising with causal decoding |
| [SDAR: Synergistic Diffusion-AutoRegression Paradigm](https://arxiv.org/abs/2510.06303) | 2025.10 | ACL Findings | Trains autoregressively while enabling parallel denoising within each block |
| [Encoder-Decoder Block Diffusion Language Models for Efficient Training and Inference (E2D2)](https://neurips.cc/virtual/2025/poster/119836) | 2025.10 | NeurIPS | Separates clean-prefix encoding from block denoising with an encoder–decoder |
| [Fast-dLLM v2: Efficient Block-Diffusion LLM](https://arxiv.org/pdf/2509.26328) | 2025.09 | ICLR | Trains block denoisers with complementary masks for bidirectional context |
| [D2F: Diffusion LLMs Can Do Faster-Than-AR Inference via Discrete Diffusion Forcing](https://arxiv.org/abs/2508.09192) | 2025.08 | ICLR | Trains blockwise generation with discrete diffusion forcing |
| [Blockwise SFT for Diffusion Language Models: Reconciling Bidirectional Attention and Autoregressive Decoding](https://arxiv.org/abs/2508.19529v1) | 2025.08 | Arxiv | Fine-tunes one masked block at a time against a clean prefix |
| [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models (BD3-LM)](https://arxiv.org/abs/2503.09573) | 2025.03 | ICLR | Interpolates between autoregression and diffusion by denoising token blocks |
| [SSD-LM: Semi-autoregressive Simplex-based Diffusion for Modular Control](https://aclanthology.org/2023.acl-long.647.pdf) | 2022.10 | ACL | Generates text autoregressively in blocks with bidirectional denoising within each block |

---

## 3. Reasoning & Policy Optimization

### 3.1 Reasoning & Planning
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | 2026.12 | ICLR | Aggregates order-diverse diffusion reasoning trajectories with majority voting |
| [SKETCH-AND-ACT: Rethinking Planning for Diffusion Language Agents](https://arxiv.org/abs/2612.21593) | 2026.12 | Arxiv | Learns deferred-variable plan sketches and selectively revises resolved arguments |
| [GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts](https://arxiv.org/abs/2612.16051) | 2026.12 | Arxiv | Uses judged error locations to remask and repair mathematical drafts |
| [Anchors Enhance Controllability and Reasoning of Diffusion Language Models](https://arxiv.org/abs/2610.15097) | 2026.10 | Arxiv | Learned reasoning anchors |
| [CaLR: Causal Latent Revision for Robust Diffusion Reasoning](https://arxiv.org/abs/2609.20981) | 2026.09 | Arxiv | Searches and revises reasoning trajectories in a constrained latent space |
| [LOCKR: A Hidden-State Trajectory-Guided Planner for Detecting and Repairing Stable-but-Wrong Lock-In in Diffusion Language Models](https://arxiv.org/abs/2609.27220) | 2026.09 | Arxiv | Detects and repairs reasoning lock-in using hidden-state trajectories |
| [Towards Efficient Reasoning: Learning Causal Shortcuts for Diffusion Language Models](https://arxiv.org/abs/2609.28272) | 2026.09 | EMNLP | Prioritizes causal shortcut tokens in a diffusion reasoning curriculum |
| [Reasoning with Continuous Latent Diffusion](https://arxiv.org/abs/2609.35694) | 2026.09 | Arxiv | Reasons through diffusion over continuous text embeddings |
| [Blackboard Intelligence Can Surpass Autoregressive on Globally Constrained Problems](https://arxiv.org/abs/2609.38806) | 2026.09 | ICLR | Tests editable inference on reasoning tasks with global constraints |
| [Escaping Confidence Trap: Evolutionary Decoding for Mathematical Reasoning in Diffusion LLMs](https://arxiv.org/abs/2608.00605) | 2026.08 | Arxiv | Evolves competing reasoning states during training-free diffusion decoding |
| [Semantic Reasoning Denoising: Correcting Language Model Reasoning with Semantic Operators](https://arxiv.org/abs/2608.22090) | 2026.08 | Arxiv | Revises natural-language reasoning traces with semantic Markov operators |
| [DCGC: Draft-Conditioned Global Correction for Complex Reasoning with Masked Diffusion Models](https://arxiv.org/abs/2608.25428) | 2026.08 | EMNLP | Conditions masked diffusion on an imperfect solution draft for global correction |
| [Prefix-Denoising Consistency: Test-Time Verification for Diffusion Language Models](https://arxiv.org/abs/2608.25311) | 2026.08 | Arxiv | Verifies diffusion completions through consistency with denoising conditioned on prefixes |
| [Multi-Turn Reflective Masking Elicits Reasoning in Mask Diffusion Models](https://arxiv.org/abs/2606.16700) | 2026.06 | Arxiv | Elicits reasoning through multi-turn reflective masking and lightweight post-training |
| [DreamReasoner-8B: Block-Size Curriculum Learning for Diffusion Reasoning Models](https://arxiv.org/abs/2606.19257) | 2026.06 | EMNLP | Trains a block diffusion reasoner with a block-size curriculum |
| [Diffusion-Proof: Recipe for Formal Theorem Proving Beyond Auto-Regressive Generation](https://arxiv.org/abs/2606.19315) | 2026.06 | EMNLP Findings | Trains and evaluates diffusion language models for formal proof generation |
| [Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models](https://arxiv.org/abs/2606.23567) | 2026.06 | ICML | Learns denoising orders that reduce mismatch with sequential reasoning |
| [Learnability-Informed Fine-Tuning of Diffusion Language Models](https://arxiv.org/abs/2605.22939) | 2026.05 | ICML | Uses a learnability schedule to select masks during supervised fine-tuning |
| [Reasoning or Rationalization? The Role of Justifications in Masked Diffusion Models for Fact Verification](https://arxiv.org/abs/2603.01190) | 2026.03 | Arxiv | Tests whether diffusion-generated justifications drive or rationalize fact-verification decisions |
| [Diffusion LLMs can think EoS-by-EoS](https://arxiv.org/abs/2603.05197) | 2026.03 | Arxiv | Uses extra end-of-sequence tokens to support diffusion reasoning |
| [LogicDiff: Logic-Guided Denoising Improves Reasoning in Masked Diffusion Language Models](https://arxiv.org/abs/2603.26771) | 2026.03 | Arxiv | Prioritizes unmasking positions according to their logical roles |
| [Test-Time Scaling with Diffusion Language Models via Reward-Guided Stitching](https://arxiv.org/abs/2602.22871) | 2026.02 | NeurIPS | Stitches candidate reasoning steps from parallel diffusion samples using rewards |
| [LaDiR: Latent Diffusion Enhances LLMs for Text Reasoning](https://arxiv.org/abs/2510.04573) | 2025.10 | ICLR | Refines latent reasoning representations with continuous diffusion |
| [Beyond Surface Reasoning: Unveiling Long CoT Capacity](https://arxiv.org/abs/2510.09544) | 2025.10 | Arxiv | Diagnoses long reasoning failures across three diffusion compute axes |
| [Coevolutionary Continuous Discrete Diffusion: Latent Reasoner](https://arxiv.org/abs/2510.03206) | 2025.10 | ICML | Couples continuous latent reasoning with discrete masked text diffusion |
| [On the Reasoning Abilities of Masked Diffusion Language Models](https://arxiv.org/abs/2510.13117v1) | 2025.10 | ICLR | Compares masked diffusion reasoning expressivity to padded looped transformers |
| [Planner and Executor: Collaboration between Discrete Diffusion And Autoregressive Models in Reasoning](https://arxiv.org/abs/2510.15244v2) | 2025.10 | Arxiv | Couples diffusion planners and autoregressive executors through text or latents |
| [Diffuse Thinking: Exploring Diffusion Language Models as Efficient Thought Proposers for Reasoning](https://arxiv.org/abs/2510.27469v1) | 2025.10 | ACL | Generates candidate thoughts with diffusion and evaluates them autoregressively |
| [Tree Reward-Aligned Search for TReASURe in Masked Diffusion Language Models](https://arxiv.org/abs/2509.23146v1) | 2025.09 | Arxiv | Searches partial denoising trajectories for reward-aligned completions |
| [d2: Improved Techniques for Training Reasoning dLLMs](https://www.arxiv.org/abs/2509.21474) | 2025.09 | ICML | Estimates masked diffusion likelihoods for reasoning-oriented reinforcement learning |
| [Thinking Inside the Mask: In-Place Prompting in dLLMs](https://arxiv.org/pdf/2508.10736) | 2025.08 | Arxiv | Places chain-of-thought prompts within the response and allows early exits |
| [Reinforced Context Order Recovery for Adaptive Reasoning](https://arxiv.org/pdf/2508.13070) | 2025.08 | Arxiv | Learns data-dependent token generation orders through reinforcement learning |
| [Reinforcing the Diffusion Chain of Lateral Thought](https://arxiv.org/abs/2505.10446) | 2025.05 | NeurIPS | Reinforces iterative refinement of diffusion chain-of-thought traces |
| [d1: Scaling Reasoning in dLLMs via RL](https://arxiv.org/abs/2504.12216) | 2025.04 | NeurIPS | Post-trains masked diffusion models for reasoning with supervision and reinforcement learning |
| [Beyond Autoregression: Discrete Diffusion for Complex Reasoning](https://arxiv.org/pdf/2410.14157) | 2024.10 | ICLR | Studies how discrete diffusion learns difficult reasoning subgoals |
| [Diffusion of Thought: Chain-of-Thought Reasoning in dLLMs](https://arxiv.org/abs/2402.07754) | 2024.02 | NeurIPS | Generates chain-of-thought reasoning traces through discrete diffusion |

### 3.2 Alignment & Reinforcement Learning
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling](https://arxiv.org/abs/2612.30164) | 2026.12 | ECCV | Optimizes diffusion trajectories with immediate prefix and look-ahead preference rewards |
| [Iterative Value-Guided Tilting for Fine-Tuning Discrete Diffusion Models](https://arxiv.org/abs/2612.17203) | 2026.12 | Arxiv | Alternates black-box reward value estimation and discrete diffusion fine-tuning |
| [cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding](https://arxiv.org/abs/2612.11346) | 2026.12 | Arxiv | Optimizes causal diffusion policies using exact likelihoods of contiguous decoding trajectories |
| [ReLPO: Resolution-Lifted Policy Optimization for RL Post-Training of Autoregressive--Diffusion Language Models](https://arxiv.org/abs/2612.06768) | 2026.12 | ICLR | Lifts terminal rewards through hybrid diffusion and autoregressive resolution hierarchies |
| [Flux Learns to Write](https://arxiv.org/abs/2612.06439) | 2026.12 | Arxiv | Couples text reasoning and image regeneration rewards through cross-modal optimization |
| [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) | 2026.12 | ICLR | Distills student-generated completions using bidirectional-aware autoregressive sequence scores |
| [Train the Sampler You Run: Few-Step Masked Diffusion Language Models via Mixture-Likelihood Fine-Tuning](https://arxiv.org/abs/2611.02666) | 2026.11 | Arxiv | Fine-tunes denoisers against an importance-weighted bound on their sampler likelihood |
| [PBPO: Prefix-Block Policy Optimization for Diffusion Language Models](https://arxiv.org/abs/2611.07783) | 2026.11 | Arxiv | Prefix-block policy optimization |
| [FEROM: Frontier Endogenous Reveal-Order Marginal Policy Optimization for Masked Diffusion LMs](https://arxiv.org/abs/2611.10369) | 2026.11 | NeurIPS | Reveal-order marginal policy optimization |
| [See Every Block Once: Variance-Reduced Post-Training for Masked Diffusion Language Models](https://arxiv.org/abs/2611.17754) | 2026.11 | AACL | Block-stratified policy gradients |
| [SemMask: Semantic-Prioritized Progressive Masking for Diffusion Language Models](https://arxiv.org/abs/2611.19560) | 2026.11 | Arxiv | Semantic masking curriculum |
| [Beyond Replacement: Levenshtein Editing for Diffusion Language Models](https://arxiv.org/abs/2611.23750) | 2026.11 | Arxiv | Levenshtein edit post-training |
| [Rethinking Knowledge Distillation for Diffusion Language Models](https://arxiv.org/abs/2611.33670) | 2026.11 | NeurIPS | Knowledge distillation objectives |
| [IDRF: Inverse-Distilled Reward Fine-tuning of Masked Discrete Diffusion Models](https://arxiv.org/abs/2610.03641) | 2026.10 | ICLR | Fine-tunes few-step masked generators through inverse-distilled reward supervision |
| [Pivot-SD: Efficient Self-Distillation for Masked Diffusion Language Models](https://arxiv.org/abs/2610.03665) | 2026.10 | EMNLP | Self-distills selected high-impact commitments in denoising trajectories |
| [Stabilizing language models under continual learning via condition-anchored distillation](https://arxiv.org/abs/2610.06940) | 2026.10 | Arxiv | Replays old prompts with frozen-model targets to reduce forgetting |
| [Towards Unbiased On-Policy Distillation for Block Diffusion Language Models](https://arxiv.org/abs/2610.05373) | 2026.10 | ICLR | Stable on-policy distillation |
| [Representation-Space MMD for Diffusion Language Models](https://arxiv.org/abs/2610.06648) | 2026.10 | ICLR | Matches generated and reference distributions in frozen denoiser feature space |
| [Enhancing Diffusion Language Models with Autoregressive Post-Training Weights](https://arxiv.org/abs/2610.08108) | 2026.10 | ICLR | Training-free weight transfer |
| [JustOPD: On-Policy Distillation from Autoregressive to Diffusion Language Models](https://arxiv.org/abs/2610.17397) | 2026.10 | Arxiv | AR-to-diffusion policy distillation |
| [RL Post-Training Diffusion Language Models Along Their Own Generation Paths](https://arxiv.org/abs/2610.17266) | 2026.10 | ICLR | Uses potential-anchored rewards to align consecutive denoising transitions |
| [A Few More Tokens Ahead: Reinforcing Parallelism in Diffusion LLMs](https://arxiv.org/abs/2610.18200) | 2026.10 | Arxiv | RL for parallel decoding |
| [Match the Canvas, Not Just the Answer: Predictability-Aware SFT for Diffusion Language Models](https://arxiv.org/abs/2610.18001) | 2026.10 | ICLR | Selects supervised training canvases and targets by token predictability |
| [Outcome-Routed Distillation and Reinforcement Learning for Diffusion Language Models](https://arxiv.org/abs/2610.19271) | 2026.10 | NeurIPS Workshop | Routes training examples by outcome between distillation and reinforcement learning |
| [ForkGRPO: Efficient Exploration and Fine-Grained Credit Assignment for Diffusion Language Models](https://arxiv.org/abs/2610.19408) | 2026.10 | Arxiv | Segment-level credit assignment |
| [On-Policy Residual Learning for Diffusion Language Models](https://arxiv.org/abs/2610.20687) | 2026.10 | Arxiv | On-policy residual learning |
| [DTCA: Denoising Token Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2610.35201) | 2026.10 | Arxiv | Token-level RL credit |
| [Backpropagating Verifier Rewards Through Continuous Flow Language Models](https://arxiv.org/abs/2610.19080) | 2026.10 | ICLR | Backpropagates verifier rewards through learned critics of intermediate token embeddings |
| [CanvasAnneal: Curriculum Reinforcement Learning for Diffusion Language Models](https://arxiv.org/abs/2609.13060) | 2026.09 | Arxiv | Introduces a curriculum for reinforcement learning over diffusion canvases |
| [Informed Masking: Structure-Aware Perturbation for Reinforcement Learning in Diffusion Large Language Models](https://arxiv.org/abs/2609.25927) | 2026.09 | EMNLP Findings | Masks downstream tokens to construct better-posed reinforcement learning subproblems |
| [ForkLeft: Entropy-First Rollouts for Prefix-Aligned Autoregressive-to-Diffusion Distillation](https://arxiv.org/abs/2609.32448) | 2026.09 | Arxiv | Separates entropy-ordered student rollouts from prefix-aligned teacher supervision |
| [CT-OPD: Counterfactual Trace On-Policy Distillation for Diffusion Vision-Language Models](https://arxiv.org/abs/2609.32781) | 2026.09 | ICLR | Distills diffusion vision–language models using counterfactual denoising traces |
| [Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](https://arxiv.org/abs/2609.38385) | 2026.09 | ICLR | Selects informative revealed context and reweights targets during fine-tuning |
| [Exploring More, Reasoning Better: Stepwise Risk-Sensitive GRPO for Diffusion Language Models](https://arxiv.org/abs/2610.00661) | 2026.09 | Arxiv | Adapts risk-sensitive policy updates over the denoising trajectory |
| [Learning from Failures: Verified Edit Distillation for Variable-Length Diffusion Language Models](https://openreview.net/forum?id=CZ0WxNn3Ex) | 2026.09 | ICLR | Distills execution-verified repairs into length-changing diffusion edit operations |
| [Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models](https://openreview.net/forum?id=KuYnsTfsDe) | 2026.09 | ICLR | Learns flexible reveal orders for masked-diffusion reinforcement learning |
| [SwiftDLM: From Trajectory Imitation to Self-Exploration in Diffusion Language Models](https://openreview.net/forum?id=4YH7vRE8JL) | 2026.09 | ICLR | Rewards accurate and efficient denoising trajectories through reinforcement learning |
| [HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models](https://openreview.net/forum?id=rvjI95E3hR) | 2026.09 | ICLR | Learns hierarchical block-size selection with group relative policy optimization |
| [Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment](https://openreview.net/forum?id=gjhxrKEbKg) | 2026.09 | ICLR | Aligns prior decoding trajectories during continual reinforcement learning to reduce forgetting |
| [Beyond On-Policy Exploration: Integrating External Policy Rollouts for Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2608.01717) | 2026.08 | Arxiv | Combines diffusion rollouts with length-controlled samples from external policies |
| [A Continuous-Time Reinforcement Learning Framework for Fine-Tuning Discrete Diffusion Models](https://arxiv.org/abs/2607.14522) | 2026.07 | Arxiv | Optimizes continuous-time discrete diffusion with nondifferentiable rewards |
| [Mask-Aware Policy Gradients for Diffusion Language Models](https://arxiv.org/abs/2607.15200) | 2026.07 | COLM | Accounts for masking decisions when estimating diffusion policy gradients |
| [d-OPSD: On-Policy Self-Distillation for Diffusion Language Models](https://arxiv.org/abs/2606.18195) | 2026.06 | NeurIPS | Self-distills diffusion models on student-generated trajectories; [Code](https://github.com/xingzhejun/d-opsd-code) |
| [Read the Trace, Steer the Path: Trajectory-Aware Reinforcement Learning for Diffusion Language Models](https://arxiv.org/abs/2606.04396) | 2026.06 | Arxiv | Reuses cached trace states to branch into alternative denoising paths |
| [Back on Track: Aligning Rewards and States for Reasoning in Diffusion Large Language Models](https://arxiv.org/abs/2606.08501) | 2026.06 | EMNLP Findings | Aligns process rewards and training states with denoising trajectories |
| [A2D2: Fine-Tuning Any-Length Discrete Diffusion for Adaptive Decoding](https://arxiv.org/abs/2606.13565) | 2026.06 | Arxiv | Jointly tunes insertion and denoising policies for variable-length generation |
| [SLIM-RL: Risk-Budgeted Random-Masking RL for Diffusion LLMs Without Trajectory Slicing](https://arxiv.org/abs/2607.00208) | 2026.06 | Arxiv | Trains on risk-budgeted rollouts with a trace-free random-masking objective |
| [dVLA-RL: Reinforcement Learning over Denoising Trajectories for Discrete Diffusion Vision-Language-Action Models](https://arxiv.org/abs/2606.23623) | 2026.06 | ICLR | Reinforcement-learns discrete action denoising trajectories for vision–language–action models |
| [DiPOD: Diffusion Policy Optimization without Drifting Apart](https://arxiv.org/abs/2606.13795) | 2026.06 | ICLR | Interleaves policy-gradient updates with on-policy ELBO self-distillation regularization |
| [Relative Score Policy Optimization for Diffusion Language Models](https://arxiv.org/abs/2605.10218) | 2026.05 | Arxiv | Reinforcement-learns using relative scores and verifiable rewards |
| [Adaptive Steering and Remasking for Safe Generation in Diffusion Language Models](https://arxiv.org/abs/2605.13043) | 2026.05 | ICLR | Adapts safety steering and remasking during inference |
| [Beyond Mode-Seeking RL: Trajectory-Balance Post-Training for Diffusion Language Models](https://arxiv.org/abs/2605.13935) | 2026.05 | Arxiv | Fits reward-tilted diffusion trajectories with a trajectory-balance objective |
| [DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2605.16342) | 2026.05 | NeurIPS | Assigns denoising-progress credit and stratifies masking to improve GRPO likelihoods |
| [DARE: Diffusion Large Language Models Alignment and Reinforcement Executor](https://arxiv.org/abs/2604.04215) | 2026.04 | COLM | Provides an open framework for diffusion reinforcement learning and evaluation |
| [TRIMS: Trajectory-Ranked Instruction Masked Supervision for Diffusion Language Models](https://arxiv.org/abs/2604.00666) | 2026.04 | COLM | Fine-tunes masked models with supervision from ranked denoising trajectories |
| [Reinforcement Learning for Diffusion LLMs with Entropy-Guided Step Selection and Stepwise Advantages](https://arxiv.org/abs/2603.12554) | 2026.03 | NeurIPS | Selects denoising steps by entropy and assigns stepwise advantages |
| [Efficient and Stable Reinforcement Learning for Diffusion Language Models](https://arxiv.org/abs/2602.08905) | 2026.02 | Arxiv | Prunes spatial and temporal rollout contributions to stabilize reinforcement learning |
| [Agents of Diffusion: Enhancing Diffusion Language Models with Multi-Agent Reinforcement Learning for Structured Data Generation](https://arxiv.org/abs/2601.07152) | 2026.01 | AAMAS | Uses language-mediated reinforcement learning for collaborative structured generation |
| [Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective](https://arxiv.org/abs/2512.03759v1) | 2025.12 | ICLR | Treats full-sequence generation as one action for policy optimization |
| [d-TreeRPO: Towards More Reliable Policy Optimization for Diffusion Language Models](https://arxiv.org/abs/2512.09675v1) | 2025.12 | ACL | Computes credit bottom-up over tree-structured denoising rollouts |
| [DiRL: An Efficient Post-Training Framework for Diffusion Language Models](https://arxiv.org/abs/2512.22234) | 2025.12 | Arxiv | Integrates efficient blockwise training and optimized inference for post-training |
| [DiFFPO: Training dLLMs to Reason Fast and Furious via RL](https://arxiv.org/pdf/2510.02212) | 2025.10 | Arxiv | Reinforcement-learns both reasoning quality and denoising speed |
| [AGRPO: Simple Policy Gradients for Reasoning with Diffusion Language Models](https://arxiv.org/abs/2510.04019) | 2025.10 | ICML | Amortizes policy-gradient learning across individual denoising steps |
| [Improving Reasoning via Group Diffusion Policy Optimization (GDPO)](https://arxiv.org/pdf/2510.08554) | 2025.10 | ICLR | Analyzes likelihood-bound variance to improve diffusion policy optimization |
| [Step-Aware Policy Optimization for Reasoning](https://arxiv.org/abs/2510.01544) | 2025.10 | ACL | Assigns process rewards to intermediate reasoning denoising states |
| [MRO: Enhancing Reasoning via Multi-Reward Optimization](https://arxiv.org/abs/2510.21473) | 2025.10 | NeurIPS | Combines step and outcome rewards to learn correlated token updates |
| [Enhancing Reasoning via Distribution Matching Policy Optimization](https://arxiv.org/abs/2510.08233) | 2025.10 | ICML | Optimizes reasoning policies by matching reward-weighted sequence distributions |
| [Boundary-Guided Policy Optimization for Memory-efficient RL](https://arxiv.org/abs/2510.11683) | 2025.10 | ACL | Optimizes a likelihood lower bound for memory-efficient reinforcement learning |
| [SPG: Sandwiched Policy Gradient for Masked Diffusion](https://arxiv.org/abs/2510.09541) | 2025.10 | ICLR | Uses upper and lower likelihood bounds to reduce policy-gradient bias |
| [Improving Discrete Diffusion Unmasking Policies Beyond Explicit Reference Policies](https://arxiv.org/abs/2510.05725) | 2025.10 | ICLR | Learns adaptive unmasking policies without an explicit reference policy |
| [Latent Refinement Decoding: Enhancing Diffusion-Based Language Models by Refining Belief States](https://arxiv.org/abs/2510.11052v2) | 2025.10 | NeurIPS | Refines latent belief states using predictive feedback during decoding |
| [Inpainting-Guided Policy Optimization for dLLMs](https://arxiv.org/abs/2509.10396) | 2025.09 | ICLR | Inserts partial reference reasoning traces during online reinforcement learning |
| [Taming Masked Diffusion via Consistency Trajectory RL](https://arxiv.org/abs/2509.23924) | 2025.09 | Arxiv | Reinforcement-learns consistent denoising trajectories with revised rollout schedules |
| [TR2-D2: Tree Search Guided Trajectory-Aware Fine-Tuning](https://arxiv.org/abs/2509.25171) | 2025.09 | Arxiv | Uses reward-guided tree search to fine-tune full diffusion trajectories |
| [Revolutionizing RL Framework for Diffusion Large Language Models](https://arxiv.org/pdf/2509.06949) | 2025.09 | ICLR | Post-trains diffusion models on preferred inference trajectories |
| [A2D: Any-Order, Any-Step Safety Alignment for Diffusion Language Models](https://arxiv.org/abs/2509.23286v1) | 2025.09 | ICLR | Trains token-level refusal across denoising steps and token orders |
| [DiffuGuard: How Intrinsic Safety is Lost and Found in Diffusion Large Language Models](https://arxiv.org/abs/2509.24296v1) | 2025.09 | ICLR | Recovers safer generations with training-free remasking and filtering |
| [RFG: Test-Time Scaling for Diffusion Large Language Model Reasoning with Reward-Free Guidance](https://arxiv.org/abs/2509.25604v1) | 2025.09 | ICLR | Derives a test-time reasoning guidance signal from model checkpoints |
| [Where to Start Alignment? Diffusion Large Language Model May Demand a Distinct Position](https://arxiv.org/abs/2508.12398v1) | 2025.08 | AAAI | Evaluates position-dependent safety and aligns diffusion generation accordingly |
| [MDPO: Overcoming the Training-Inference Divide](https://arxiv.org/abs/2508.13148) | 2025.08 | Arxiv | Matches the reinforcement learning objective to progressive inference refinement |
| [Reward-Weighted Sampling: Enhancing Non-Autoregressive Characteristics in Masked Diffusion LLMs](https://arxiv.org/abs/2509.00707) | 2025.08 | EMNLP | Uses external reward scores to guide iterative token sampling |
| [wd1: Weighted Policy Optimization for Reasoning](https://arxiv.org/pdf/2507.08838) | 2025.07 | ICLR | Optimizes a weighted likelihood without policy ratios |
| [Jailbreaking Large Language Diffusion Models: Revealing Hidden Safety Flaws in Diffusion-Based Text Generation](https://arxiv.org/abs/2507.19227v1) | 2025.07 | Arxiv | Evaluates jailbreak susceptibility in language diffusion models |
| [The Devil behind the mask: An emergent safety vulnerability](https://arxiv.org/pdf/2507.11097v1) | 2025.07 | ICLR | Studies safety vulnerabilities specific to masked diffusion generation |
| [LLaDA 1.5: Variance-Reduced Preference Optimization](https://arxiv.org/abs/2505.19223) | 2025.05 | ACL | Reduces likelihood-estimator variance for diffusion preference optimization |
| [Preference-Based Alignment of Discrete Diffusion Models](https://arxiv.org/abs/2503.08295) | 2025.03 | Arxiv | Adapts direct preference optimization to discrete diffusion Markov chains |

---

## 4. Token Ordering & Generation Strategies

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | 2026.12 | ICLR | Perturbs token reveal rankings to diversify test-time diffusion reasoning |
| [SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty](https://arxiv.org/abs/2612.20394) | 2026.12 | Arxiv | Paces generation horizons and separates uncertain duplicate token commitments |
| [DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models](https://arxiv.org/abs/2612.18366) | 2026.12 | Arxiv | Builds dependence-aware commit sets and revises tokens through spaced sampling |
| [Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models](https://arxiv.org/abs/2612.16437) | 2026.12 | AAAI | Suppresses distant token commitments before releasing them to prevent degeneration |
| [From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2612.14222) | 2026.12 | Arxiv | Adapts unmasking schedules using observable prediction and selection error proxies |
| [cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding](https://arxiv.org/abs/2612.11346) | 2026.12 | Arxiv | Commits contiguous token runs to preserve dependencies in causal decoding |
| [RIPPLE: Exploiting Token Stability Propagation for Efficient Diffusion LLM Decoding](https://arxiv.org/abs/2612.09434) | 2026.12 | Arxiv | Commits stable neighboring tokens beyond the active decoding block |
| [Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.08309) | 2026.12 | Arxiv | Selects parallel commits using dependency penalties from hidden-state similarity |
| [Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs](https://arxiv.org/abs/2612.06029) | 2026.12 | ICLR | Selects compatible tokens using multi-hop attention graph resistance |
| [PACT: Certifying What Is Written in Parallel Decoding of Diffusion Language Models](https://arxiv.org/abs/2611.04152) | 2026.11 | Arxiv | Certifies sampled token sets before committing updates in parallel |
| [VIGOR: Visual Gain Ordering for Hallucination Mitigation in Multimodal Discrete Diffusion Language Models](https://arxiv.org/abs/2611.05066) | 2026.11 | NeurIPS | Visual gain ordering |
| [Measured Coupling for Parallel Decoding in Diffusion Language Models](https://arxiv.org/abs/2611.08307) | 2026.11 | Arxiv | Measured token coupling |
| [Test-Time Scaling for Diffusion Language Models with Frequency-Aware Remasking](https://arxiv.org/abs/2611.10486) | 2026.11 | NeurIPS | Uses changes across denoising steps to guide exploration on difficult problems |
| [Learning When Diffusion Language Models Should Regenerate](https://arxiv.org/abs/2611.17320) | 2026.11 | Arxiv | Learned regeneration policy |
| [ReMaRL: Learning to Unmask and Remask in Frozen Diffusion Language Models](https://arxiv.org/abs/2611.22576) | 2026.11 | Arxiv | Reinforcement-learns when to unmask, retain, or remask tokens |
| [RES: Accelerating Diffusion Language Models with Rolling Entropy Sampling](https://arxiv.org/abs/2611.29066) | 2026.11 | Arxiv | Rolling entropy commitment |
| [Bayesian Entropy-based Reordering for Calibrated Diffusion Language Models](https://arxiv.org/abs/2610.05125) | 2026.10 | Arxiv | Bayesian token commitment |
| [Domino: Joint Unmasking via First-order Markov Chain for Few-Step Masked Diffusion](https://arxiv.org/abs/2611.18645) | 2026.10 | Arxiv | Joint Markov unmasking |
| [TIPS: A Tiny Inference-time Policy for Scaling in Diffusion Language Models](https://arxiv.org/abs/2610.22099) | 2026.10 | ICLR | Learned token commitment |
| [Balance-Aware Pivot Selection for Parallel Diffusion LLM Decoding](https://arxiv.org/abs/2610.26040) | 2026.10 | Arxiv | Reveals central pivots in contiguous masked spans to balance parallel decoding |
| [Random Remasking Scales Masked Diffusion Inference](https://arxiv.org/abs/2610.30744) | 2026.10 | Arxiv | Scales random remasking and trains denoisers on their own trajectory errors |
| [SetCommit: Coordinated Token Commitments for Few-Step Diffusion Language Model Decoding](https://arxiv.org/abs/2610.31120) | 2026.10 | Arxiv | Coordinated token commitment |
| [Learning When to Commit: Schedule Distillation for Fast Diffusion Language Models](https://arxiv.org/abs/2610.35804) | 2026.10 | ICLR | Commitment schedule distillation |
| [Cord: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2610.39372) | 2026.10 | Arxiv | Learns prompt-conditioned deviations from confidence-based token reveal order |
| [From Truncation to Commitment: Persistent Context in Uniform Discrete Diffusion](https://arxiv.org/abs/2609.01043) | 2026.09 | NeurIPS Workshop | Carries confident token commitments across steps of uniform diffusion |
| [Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](https://arxiv.org/abs/2609.16450) | 2026.09 | ICLR | Learns decoding block sizes and parallel token selection policies |
| [Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs](https://arxiv.org/abs/2609.34509) | 2026.09 | ICLR | Diagnoses low-confidence remasking bias and diversifies arbitrary-order rollouts |
| [CoDR: Training-Free Confidence-Drift Remasking for Diffusion Language Models](https://arxiv.org/abs/2610.08833) | 2026.09 | EMNLP Findings | Remasks positions whose confidence drops as surrounding context changes |
| [Reliable Parallel Decoding in Masked Diffusion Language Models](https://arxiv.org/abs/2609.36452) | 2026.09 | Arxiv | Commits parallel tokens using layerwise stability and final confidence |
| [Fork-dLLM: Avoiding the Flexibility Trap in Diffusion Language Models](https://arxiv.org/abs/2609.39859) | 2026.09 | ICLR | Routes tokens between parallel decoding and autoregressive fallback |
| [ESWD: Entropy-Stratified Sliding-Window Decoding for Efficient Diffusion Language Models](https://ieeexplore.ieee.org/abstract/document/11716130/) | 2026.09 | IEEE TASLP | Uses token entropy to select updates within a sliding window |
| [Semantic Diffusion Language Models via Low-Rank Corruption](https://openreview.net/forum?id=KJlx4wRnPJ) | 2026.09 | ICLR | Reallocates token-revision timing with a predictor-corrector sampler |
| [Dependency-Aware Masking for Parallel Decoding in Masked Diffusion Language Models](https://openreview.net/forum?id=UVFPueQBHL) | 2026.09 | ICLR | Unmasks confidence-ranked independent sets from an attention-derived interaction graph |
| [Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models](https://openreview.net/forum?id=bm5Bvszv36) | 2026.09 | ICLR | Calibrates token-specific confidence to improve adaptive parallel commitment |
| [Contextual Commitment for Parallel Masked Diffusion Decoding](https://openreview.net/forum?id=BJw3PRAyUN) | 2026.09 | ICLR | Coordinates token commitment and provisional updates under a dependence budget |
| [MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://openreview.net/forum?id=injepGU6q2) | 2026.09 | ICLR | Balances remasking transitions and suppresses coupled-token update staleness |
| [Learning a Reusable Token-Commitment Policy for Diffusion Language Models](https://openreview.net/forum?id=y15RZMsTLJ) | 2026.09 | ICLR | Learns reusable token-commitment policies from future-stable proposals |
| [Context-Aware Cluster Decoding: Semantic Anchor-Driven Coherence in dMLLMs](https://arxiv.org/abs/2608.22367) | 2026.08 | EMNLP | Uses contextual semantic anchors to group parallel multimodal token reveals; [Code](https://github.com/zhaoyk-sysu/CACD-dMLLM) |
| [Ripple-Pivot Search: Active Parallel Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2608.11742) | 2026.08 | ICLR | Searches for informative pivot positions and assignments before parallel decoding |
| [Dependency-Aware Revocable Decoding for Efficient Diffusion Large Language Model Inference](https://arxiv.org/abs/2608.26574) | 2026.08 | Arxiv | Tracks token dependencies to revoke unreliable parallel commitments |
| [Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models](https://arxiv.org/abs/2608.26580) | 2026.08 | ICLR | Prioritizes parallel decoding positions that attend to visual tokens |
| [Information-Guided Frontier Decoding: Contextual Utility-Driven Commitment in dMLLMs](https://arxiv.org/abs/2608.26641) | 2026.08 | EMNLP Findings | Gates multimodal commitments using contextual utility, uncertainty, and structural risk |
| [TACG: Trajectory-Aware Commit Gating for Diffusion Language Model Decoding](https://arxiv.org/abs/2607.03236) | 2026.07 | Arxiv | Gates token commitment on stability across the denoising trajectory |
| [Don't Commit Alone: Joint Token Commitment in Diffusion Language Models](https://arxiv.org/abs/2607.04469) | 2026.07 | Arxiv | Delays token commitment until potentially dependent positions can commit jointly |
| [Reinforcing the Generation Order of Multimodal Masked Diffusion Models](https://arxiv.org/abs/2607.08056) | 2026.07 | Arxiv | Reinforcement-learns reveal order for multimodal generation and understanding |
| [ST-Veto: Spatio-Temporal Token Veto for Diffusion MLLMs via Taylor Prediction and Visual Grounding](https://arxiv.org/abs/2607.17884) | 2026.07 | ICML | Vetoes unstable or visually unsupported tokens during multimodal decoding |
| [Rethinking the Generation Order of Block Diffusion Language Models](https://arxiv.org/abs/2607.24306) | 2026.07 | ICLR | Analyzes a left-to-right decoding bias in block diffusion models |
| [Commit Locally, Exit Globally: Coordinating Adaptive Sampling and Early Exit in Diffusion Language Models](https://arxiv.org/abs/2607.28166) | 2026.07 | Arxiv | Coordinates local adaptive token reveals with sequence-wide early stopping |
| [Supportive Token Revealing for Fast Diffusion Language Model Decoding](https://arxiv.org/abs/2606.04236) | 2026.06 | AACL | Reveals additional tokens that support confident parallel decoding |
| [NAVIRA: Decoupled Stochastic Remasking for Masked Diffusion Language Models](https://arxiv.org/abs/2606.06031) | 2026.06 | Arxiv | Separates token unmasking from stochastic selection of remasking positions |
| [Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232) | 2026.06 | NeurIPS | Finds confidence remasking gains mainly at longer block lengths |
| [Beyond Fully Random Masking: Attention-Guided Denoising and Optimization for Diffusion Language Models](https://arxiv.org/abs/2606.12273) | 2026.06 | ACL | Uses attention to guide token selection and diffusion reinforcement learning |
| [Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models](https://arxiv.org/abs/2606.16281) | 2026.06 | Arxiv | Ensembles models by tracking confidence along intermediate denoising trajectories |
| [Follow the Latent Roadmap: Navigating Revocable Decoding for Diffusion LLMs with Anchor Tokens](https://arxiv.org/abs/2606.16847) | 2026.06 | EMNLP | Revises provisional generations using cached anchor embeddings |
| [When to Plan, When to Polish: Noise Level as a Granularity Axis for Diffusion Language Models](https://arxiv.org/abs/2606.21802) | 2026.06 | Arxiv | Uses noise level to switch between coarse planning and fine revision |
| [Fast-dLLM++: Fréchet Profile Decoding for Faster Diffusion LLM Inference](https://arxiv.org/abs/2606.02955) | 2026.06 | NeurIPS | Selects parallel commits from the full sorted confidence profile |
| [Edit-Based Refinement for Parallel Masked Diffusion Language Models](https://arxiv.org/abs/2605.09603) | 2026.05 | ICML | Adds lightweight edit-based correction after parallel diffusion generation |
| [When Confidence Misleads: Suffix Anchoring and Anchor-Proximity Confidence Modulation for Diffusion Language Models](https://arxiv.org/abs/2605.28181) | 2026.05 | Arxiv | Uses suffix anchors to discourage premature termination and recalibrate confidence |
| [Locally Confident, Globally Stuck: The Quality-Exploration Dilemma in Diffusion Language Models](https://arxiv.org/abs/2604.00375) | 2026.04 | COLM | Shows low-confidence remasking can improve local quality while reducing diversity |
| [Remask, Don't Replace: Token-to-Mask Refinement in Masked Diffusion Language Models](https://arxiv.org/abs/2604.18738) | 2026.04 | Arxiv | Revises low-confidence predictions by returning them to the mask state |
| [D5P4: Partition Determinantal Point Process for Diversity in Parallel Discrete Diffusion Decoding](https://arxiv.org/abs/2603.19146) | 2026.03 | Arxiv | Uses a partitioned determinantal point process to diversify decoding beams |
| [DOS: Dependency-Oriented Sampler for Masked Diffusion Language Models](https://arxiv.org/abs/2603.15340) | 2026.03 | ACL Findings | Uses inter-token dependencies to select parallel denoising updates |
| [Diffusion Language Models Are Natively Length-Aware](https://arxiv.org/abs/2603.06123) | 2026.03 | NeurIPS Workshop | Analyzes how masked diffusion decides output length through end tokens |
| [Adaptation to Intrinsic Dependence in Diffusion Language Models](https://arxiv.org/abs/2602.20126) | 2026.02 | Arxiv | Adapts unmasking schedules to unknown dependencies in the target distribution |
| [Improving Sampling for Masked Diffusion Models via Information Gain](https://arxiv.org/abs/2602.18176) | 2026.02 | ICML | Selects token updates using expected information gain |
| [Improving Diffusion Language Model Decoding through Joint Search in Generation Order and Token Space](https://arxiv.org/abs/2601.20339) | 2026.01 | EMNLP | Jointly searches token assignments and generation order using denoising likelihoods |
| [Diffusion Language Model Inference with Monte Carlo Tree Search](https://arxiv.org/abs/2512.12168v1) | 2025.12 | Arxiv | Uses Monte Carlo tree search to initialize denoising trajectories |
| [Optimizing Decoding Paths in Masked Diffusion Models by Quantifying Uncertainty](https://arxiv.org/abs/2512.21336v1) | 2025.12 | NeurIPS | Scores intermediate uncertainty with denoising entropy to optimize sampling paths |
| [Unlocking the Potential of Diffusion Language Models through Template Infilling](https://arxiv.org/abs/2510.13870) | 2025.10 | ACL 2026 Oral | Generates a template, then fills its open positions with diffusion; [code](https://github.com/JunHoo-Lee/Template-Infilling) |
| [Don't Let It Fade: Preserving Edits via Token Timestep Allocation](https://arxiv.org/abs/2510.26200) | 2025.10 | NeurIPS | Freezes important edit tokens early through token-specific timestep schedules |
| [Finish First, Perfect Later: Test-Time Token-Level Cross-Validation for Diffusion Large Language Models](https://arxiv.org/abs/2510.05090v1) | 2025.10 | Arxiv | Cross-validates candidate tokens to refine an initially completed sequence |
| [Improving Discrete Diffusion Unmasking Policies Beyond Explicit Reference Policies](https://arxiv.org/abs/2510.05725) | 2025.10 | ICLR | Optimizes token reveal order without explicit reference schedules |
| [Parallel Sampling from Masked Diffusion Models via Conditional Independence Testing](https://arxiv.org/abs/2510.21961v1) | 2025.10 | ICLR | Tests conditional independence before revealing tokens in parallel |
| [Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models](https://arxiv.org/abs/2509.23653v1) | 2025.09 | ICLR | Enables diffusion models to remask and revise committed tokens |
| [Any-Order Flexible Length Masked Diffusion](https://arxiv.org/pdf/2509.01025) | 2025.08 | ICLR | Supports flexible output lengths and arbitrary unmasking orders |
| [Review, Remask, Refine (R3): Process-Guided Block Diffusion](https://arxiv.org/pdf/2507.08018v1) | 2025.07 | ICML MOSS | Reviews and remasks uncertain blocks without additional model training |
| [Block Diffusion: Interpolating Between Autoregressive and Diffusion LMs](https://arxiv.org/abs/2503.09573) | 2025.03 | ICLR | Models blockwise generation as a bridge between autoregression and diffusion |
| [Train for the Worst, Plan for the Best: Understanding Token Ordering](https://arxiv.org/pdf/2502.06768) | 2025.02 | ICML | Studies when adaptive decoding order bypasses difficult token subproblems |
| [AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation](https://arxiv.org/abs/2305.09515) | 2023.05 | NeurIPS | Uses position-dependent noise to impose a left-to-right generation bias |

---

## 5. System Efficiency & Acceleration

### 5.1 Caching & Memory Strategy
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation](https://arxiv.org/abs/2612.32271) | 2026.12 | Arxiv | Locks stable continuous token states to reuse Transformer computation |
| [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | 2026.12 | AAAI | Corrects rotary cache positions after diffusion token insertions and deletions |
| [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) | 2026.12 | Arxiv | Offloads unselected draft KV pages and overlaps selected-page retrieval with verification |
| [Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models](https://arxiv.org/abs/2612.07680) | 2026.12 | Arxiv | Reuses stable key-value states while supporting token rollback and revision |
| [Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models](https://arxiv.org/abs/2611.36634) | 2026.11 | NeurIPS Workshop | Reuses expert weights across denoising steps with stable routing |
| [Mask-Guided KV Cache Eviction in Block Diffusion Language Models](https://arxiv.org/abs/2610.06996) | 2026.10 | Arxiv | KV selection and eviction |
| [TraceQuery: learning what to recompute from full-denoising trajectory in diffusion language models](https://arxiv.org/abs/2610.33008) | 2026.10 | Arxiv | Predicts which positions to recompute from observed denoising trajectories |
| [Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy](https://arxiv.org/abs/2610.13708) | 2026.10 | Arxiv | Load-adaptive KV residency |
| [CoTA++: Understanding the Repeat Curse in dMLLMs from an Information Flow Perspective](https://arxiv.org/abs/2610.23290) | 2026.10 | Arxiv | Decode-aware cache refresh |
| [SampKV: Saliency-Aware Mixed-Precision KV Cache for Efficient Diffusion Language Model Inference](https://aclanthology.org/2026.emnlp-main.1968/) | 2026.10 | EMNLP | Keeps salient key–value states at higher precision in diffusion caches |
| [Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs](https://arxiv.org/abs/2609.26796) | 2026.09 | NeurIPS | Combines I/O-aware key–value caching and fused kernels for parallel decoding |
| [SPIRA: Sparse Pre-RoPE Informed Routing Attention for Diffusion Language Models](https://openreview.net/forum?id=ysMKN82UUO) | 2026.09 | ICLR | Shares sparse prefix retrieval across masked queries using pre-RoPE routing |
| [REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches](https://openreview.net/forum?id=69ScEMmTG7) | 2026.09 | ICLR | Reuses sparse prompt caches with separate prompt and generation refresh schedules |
| [Archer: Adaptive Reuse of Cached Hidden States for Efficient Rollback in Diffusion Language Models](https://arxiv.org/abs/2608.08086) | 2026.08 | Arxiv | Reuses hidden states during rollback in revocable diffusion decoding |
| [LaCache: Exact Caching and Precision-Adaptive Inference for Diffusion Large Language Models](https://arxiv.org/abs/2607.16339) | 2026.07 | Arxiv | Combines exact cache reuse with adaptive inference precision |
| [Prefilling-dLLM: Predictive Prefilling for Long-Context Inference in Diffusion Language Models](https://arxiv.org/abs/2606.10537) | 2026.06 | EMNLP | Caches prefix chunks and retrieves the most relevant during decoding |
| [HERALD: High-Throughput Block Diffusion LLM Serving via CPU-GPU Cooperative KV Cache Retrieval](https://arxiv.org/abs/2606.21633) | 2026.06 | Arxiv | Offloads block diffusion caches and retrieves sparse attention states cooperatively |
| [Affix Cache for Diffusion Large Language Models](https://arxiv.org/abs/2608.26140) | 2026.06 | ICLR | Reuses cached prefix, infix, and suffix spans across requests |
| [Polestar: Drift-Aware Cache Calibration and Token Commitment for Efficient Inference of Diffusion LLMs](https://arxiv.org/abs/2607.14107) | 2026.05 | NeurIPS | Calibrates cache reuse by representation drift and commits stable tokens early; [Code](https://github.com/gt-synergy-lab/Polestar) |
| [PulseCol: Periodically Refreshed Column-Sparse Attention for Accelerating Diffusion Language Models](https://arxiv.org/abs/2605.20813) | 2026.05 | Arxiv | Accelerates denoising with periodically refreshed column-sparse attention |
| [Enabling KV Caching of Shared Prefix for Diffusion Language Models (BiCache)](https://arxiv.org/abs/2606.07571) | 2026.05 | EMNLP | Reuses stable shallow-layer key–value states across requests with shared prefixes |
| [LoSA: Locality Aware Sparse Attention for Block-Wise Diffusion Language Models](https://arxiv.org/abs/2604.12056) | 2026.04 | ICML | Reuses stable prefix attention and sparsifies attention for changing tokens |
| [MetaState: Persistent Working Memory for Discrete Diffusion Language Models](https://arxiv.org/abs/2603.01331) | 2026.03 | COLM | Adds persistent recurrent working memory to a frozen diffusion model |
| [DyLLM: Efficient Diffusion LLM Inference via Saliency-based Token Selection and Partial Attention](https://arxiv.org/abs/2603.08026) | 2026.03 | ICML | Computes only salient token states using partial attention |
| [EntropyCache: Decoded Token Entropy Guided KV Caching for Diffusion Language Models](https://arxiv.org/abs/2603.18489) | 2026.03 | NeurIPS | Uses entropy of newly decoded tokens to trigger cache refreshes |
| [Stop the Flip-Flop: Context-Preserving Verification for Fast Revocable Diffusion Decoding (COVER)](https://arxiv.org/abs/2602.06161) | 2026.02 | ICML | Verifies provisional tokens with leave-one-out checks in one forward pass |
| [Focus-dLLM: Accelerating Long-Context Diffusion LLM Inference via Confidence-Guided Context Focusing](https://arxiv.org/abs/2602.02159) | 2026.02 | ACL | Sparsifies long-context attention while preserving salient tokens and attention sinks |
| [MAGE: All-[MASK] Block Already Knows Where to Look in Diffusion LLM](https://arxiv.org/abs/2602.14209) | 2026.02 | NeurIPS | Predicts sparse attention positions from the initial all-mask block |
| [Mosaic: Unlocking Long-Context Inference for Diffusion LLMs via Global Memory Planning and Dynamic Peak Taming](https://arxiv.org/abs/2601.06562) | 2026.01 | ICML | Plans inference memory globally and manages peaks during long-context denoising |
| [Residual Context Diffusion Language Models](https://arxiv.org/abs/2601.22954) | 2026.01 | ICML | Recycles contextual information from discarded tokens across denoising iterations |
| [WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference](https://arxiv.org/abs/2512.22737v1) | 2025.12 | ICML | Uses causal attention to reuse prefix caches during parallel decoding |
| [Attention Is All You Need for KV Cache in dLLMs](https://arxiv.org/abs/2510.14973) | 2025.10 | ICLR | Uses attention to decide when and where to refresh caches |
| [Attention Sinks in Diffusion Language Models](https://arxiv.org/abs/2510.15731) | 2025.10 | ACL Findings | Studies how attention sinks emerge in masked diffusion language models |
| [d^2Cache: Accelerating via Dual Adaptive Caching](https://arxiv.org/abs/2509.23094) | 2025.09 | ICLR | Selects key–value states to refresh with two adaptive caching stages |
| [Fast-dLLM v2: Efficient Block-Diffusion LLM](https://arxiv.org/pdf/2509.26328) | 2025.09 | ICLR | Caches past blocks and partially denoised sub-blocks at separate levels |
| [dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching](https://arxiv.org/abs/2506.06295v1) | 2025.05 | ICML | Caches prompts at long intervals and selectively refreshes response states |
| [dKV-Cache: The Cache for Diffusion Language Models](https://arxiv.org/pdf/2505.15781) | 2025.05 | NeurIPS | Delays and conditions cache reuse on token representation stability |
| [FlashDLM: Accelerating Diffusion Language Model Inference via Efficient KV Caching and Guided Diffusion](https://arxiv.org/abs/2505.21467) | 2025.05 | ICLR | Reuses stable key–value projections and guides denoising to accelerate inference |
| [Fast-dLLM: Training-free Acceleration via KV Cache + Parallel Decoding](https://arxiv.org/abs/2505.22618) | 2025.05 | ICLR | Combines approximate blockwise cache reuse with confidence-based parallel decoding |
### 5.2 Decoding & Sampling
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [FlexDLLM: Diffuse When Possible, Autoregress When Necessary](https://www.alphaxiv.org/abs/2612.flexdllm-diffusion-autoregressive-inference) | 2026.12 | ICLR | Switches from parallel diffusion to autoregressive refinement for highly coupled tokens |
| [AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding](https://arxiv.org/abs/2612.23806) | 2026.12 | AAAI | Stops ELF sampling early using drift in predicted clean embeddings |
| [Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models](https://arxiv.org/abs/2611.14387) | 2026.11 | Arxiv | Overlapping block denoising |
| [Mask-Pattern Position Augmentation: Training-Free Long-Context Extrapolation for Diffusion LLMs](https://arxiv.org/abs/2611.15029) | 2026.11 | Arxiv | Training-free context extrapolation |
| [Closing Performance Gap for Diffusion Language Models under Low Inference Budgets](https://arxiv.org/abs/2611.25763) | 2026.11 | Arxiv | Refines editable checkpoints through updated-context refill and trajectory recovery |
| [One Schedule Does Not Fit All: Adaptive Inference Schedules for Diffusion Language Models](https://arxiv.org/abs/2611.25895) | 2026.11 | Arxiv | Calibrates denoising budgets by task under an explicit error guarantee |
| [Adaptive Second-Order Solvers for Fast Stochastic Diffusion Sampling](https://arxiv.org/abs/2610.03034) | 2026.10 | Arxiv | Adaptive stochastic solver |
| [A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.15527) | 2026.10 | ICLR | Continuous timestep schedules |
| [PIG: Parallel Inconsistency Guidance for Accelerating Diffusion Language Models](https://arxiv.org/abs/2610.17375) | 2026.10 | ICLR | Parallel inconsistency guidance |
| [Batch-Paced: Fixed-Budget Batch Decoding in Discrete Diffusion Language Models](https://arxiv.org/abs/2610.17917) | 2026.10 | Arxiv | Batch compute allocation |
| [HaloBlock: Faster and Better Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2610.17948) | 2026.10 | Arxiv | Entropy-aware block decoding |
| [One Block Ahead: Promoting Sampler State in Diffusion Language Models](https://arxiv.org/abs/2610.19510) | 2026.10 | Arxiv | Concurrent block denoising |
| [Value-Informed Schedule Trimming for Accelerated Sequential Monte Carlo Guidance in Discrete Diffusion](https://arxiv.org/abs/2610.20669) | 2026.10 | Arxiv | Sparse guidance schedules |
| [Query-Efficient Rejection Sampling for Parallel Masked Diffusion](https://arxiv.org/abs/2610.22238) | 2026.10 | Arxiv | Estimates rejection probabilities for parallel unmasking with one sampled increment |
| [Answering While You Type: Optimizing Time-to-Answer with Streaming Generation](https://arxiv.org/abs/2610.26296) | 2026.10 | Arxiv | Starts generating from partial user input and revises as input arrives |
| [Keep the Lineages Alive: Diversity-Preserving SMC for Diffusion LLM Decoding](https://arxiv.org/abs/2610.25932) | 2026.10 | ICLR | Preserves diverse denoising paths through particle resampling and weight floors |
| [GRAFT: Restoring the Missing Sampling Interface in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.29136) | 2026.10 | Arxiv | Restores rare-word sampling during continuous denoising with intermediate lexical commitments |
| [An ODE-based Sampler for Discrete Diffusion Models](https://arxiv.org/abs/2610.40618) | 2026.10 | ICLR | Discrete probability-flow sampler |
| [RangeSWA: Training-Free Length Extrapolation for Continuous Diffusion Language Models](https://arxiv.org/abs/2610.42084) | 2026.10 | Arxiv | Extends continuous diffusion generation length with range-aware sliding attention |
| [DiffuPlex: Accelerating Full-Duplex Spoken Dialog Models via Rolling Masked Diffusion](https://arxiv.org/abs/2610.12214) | 2026.10 | Arxiv | Uses rolling masked decoding for concurrent text and audio generation |
| [Predict, Don't Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models](https://arxiv.org/abs/2609.02108) | 2026.09 | EMNLP | Predicts infill length by probing before running diffusion decoding |
| [Routing by Reasoning Need: Trajectory-Aware Decoding Control for Diffusion Vision-Language Models](https://arxiv.org/abs/2609.11315) | 2026.09 | EMNLP Findings | Allocates multimodal denoising steps based on an answer's reasoning trajectory |
| [Rethinking Soft Tokens for Parallel Decoding in Diffusion Language Models](https://arxiv.org/abs/2609.37391) | 2026.09 | Arxiv | Studies how soft token representations affect parallel diffusion sampling |
| [Self-Repulsive Sampling for Diffusion Language Models](https://arxiv.org/abs/2609.39560) | 2026.09 | Arxiv | Diversifies parallel diffusion generations using commitments from peer samples |
| [Implicit EOS Density for Online Bidirectional Length Adaptation in Masked Diffusion LLMs](https://openreview.net/forum?id=NWE5oGOrVo) | 2026.09 | ICLR | Adapts masked canvas length using evolving end-of-sequence density |
| [RETHINKING WORKSPACE CONTROL FOR OPEN-ENDED DIFFUSION LANGUAGE MODELS](https://openreview.net/forum?id=odltECWrHs) | 2026.09 | ICLR | Controls future masked workspace exposure to regulate open-ended generation |
| [A Method-of-Types Interpretation of Token Distribution Convergence for Denoising Step Reduction in Uniform-State Diffusion LLMs](https://openreview.net/forum?id=2lwe43E1SI) | 2026.09 | ICLR | Uses type-based convergence probabilities to reduce uniform-state denoising steps |
| [DAVET: Denoising-Aware Visual Evidence Trajectory Allocation for Diffusion Vision-Language Models](https://arxiv.org/abs/2608.01821) | 2026.08 | Arxiv | Allocates visual evidence dynamically across multimodal denoising steps |
| [CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing](https://arxiv.org/abs/2608.13925) | 2026.08 | EMNLP | Distills late denoising predictions into earlier stages to increase parallelism |
| [CAI-DLLM: Convergence Aware Inference for Diffusion Language Models](https://arxiv.org/abs/2608.22646) | 2026.08 | Arxiv | Uses first-step token confidence to allocate denoising computation |
| [Accelerating Diffusion Language Models via Structured Suffix Modeling](https://arxiv.org/abs/2608.23167) | 2026.08 | NeurIPS | Models unresolved suffix positions structurally to reduce inference cost |
| [Survival-Guided Length Control for Efficient Diffusion Language Models](https://arxiv.org/abs/2608.26374) | 2026.08 | EMNLP | Uses a survival-based stopping rule to control generated sequence length |
| [CARVE: Verified Expansion for Variable-Length Generation in Diffusion Language Models](https://arxiv.org/abs/2608.30922) | 2026.08 | EMNLP Findings | Expands masked canvases with verified token reveals during variable-length generation |
| [PACE-dLLM: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models](https://arxiv.org/abs/2609.26249) | 2026.08 | NeurIPS | Sets the decoding horizon using an estimated confidence cliff |
| [Accelerating Discrete Diffusion Models with Parallel-In-Time Sampling](https://arxiv.org/abs/2607.00773) | 2026.07 | Arxiv | Parallelizes discrete diffusion timesteps using Picard iterations of tau-leaping |
| [Adaptive Multi-Step Lookahead Decoding for Diffusion Language Models](https://arxiv.org/abs/2607.15655) | 2026.07 | Arxiv | Recursively explores multi-step denoising paths using a learned planner |
| [FlowBlock: Wavefront-Parallel Decoding for Self-Correcting Diffusion Language Models](https://arxiv.org/abs/2607.17652) | 2026.07 | Arxiv | Gates entry to a parallel block wavefront so revisions remain possible |
| [Speculative Correction: Draft-then-Refine Decoding for Diffusion Language Models](https://arxiv.org/abs/2608.02625) | 2026.07 | Arxiv | Generates a complete draft and refines it with bidirectional diffusion |
| [CORA-Diff: Confidence-Oriented Residual Acceptance for Efficient Diffusion Language Model Inference](https://arxiv.org/abs/2608.11235) | 2026.07 | Arxiv | Uses confidence and persistence to commit unresolved tokens in parallel |
| [SAID: Accelerating Diffusion-Based Language Models via Scaffold-Aware Iterative Decoding](https://arxiv.org/abs/2606.04974) | 2026.06 | Arxiv | Allocates iterative denoising computation according to a scaffold of tokens |
| [Diffusion Language Model Parallel Decoding via Product-of-Experts Bridge](https://arxiv.org/abs/2606.08048) | 2026.06 | ICML | Bridges independent token predictions with a product-of-experts decoding distribution |
| [AsyncLane: Decoupling Refinement from Advancement in Diffusion Language Model Decoding](https://arxiv.org/abs/2606.08411) | 2026.06 | Arxiv | Separates token refinement from advancing the decoding window |
| [Unified Energy for Invariant and Independent Decoding in Diffusion Language Models](https://arxiv.org/abs/2606.09159) | 2026.06 | Arxiv | Uses a shared energy to coordinate invariant parallel token updates |
| [Attention-Discounted Adaptive Sampler for Masked Diffusion Language Models](https://arxiv.org/abs/2606.10829) | 2026.06 | NeurIPS | Discounts token confidence based on attention to already selected tokens |
| [Mean-Field Parallel Decoding for Discrete Diffusion Language Models](https://arxiv.org/abs/2606.15805) | 2026.06 | NeurIPS | Coordinates simultaneous discrete denoising updates with a mean-field approximation |
| [LESS Is More: Mutual-Stability Sampling for Diffusion Language Models](https://arxiv.org/abs/2606.16908) | 2026.06 | Arxiv | Commits tokens when their predictions are mutually stable |
| [Speculative Refinement: A Hybrid Autoregressive Diffusion Decoding Strategy and Its Behavior Across Benchmarks](https://arxiv.org/abs/2606.27474) | 2026.06 | Arxiv | Selectively masks uncertain autoregressive draft tokens for diffusion refinement |
| [$x$-Prediction Flow: Efficient Continuous Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2606.29066) | 2026.06 | Arxiv | Uses continuous token updates to accumulate revisable decoding progress |
| [Focus on the Core: Empowering Diffusion Large Language Models by Self-Contrast](https://arxiv.org/abs/2605.01373) | 2026.05 | Arxiv | Uses self-contrast to emphasize high-discrepancy tokens during denoising |
| [Roll Out and Roll Back: Diffusion LLMs are Their Own Efficiency Teachers](https://arxiv.org/abs/2605.16941) | 2026.05 | Arxiv | Rolls back unreliable commitments to support faster parallel decoding |
| [Dystruct: Dynamically Structured Diffusion Language Model Decoding via Bayesian Inference](https://arxiv.org/abs/2605.09820) | 2026.05 | NeurIPS | Infers generation length, block boundaries, and block order jointly |
| [Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](https://arxiv.org/abs/2604.02560) | 2026.04 | NeurIPS | Predicts token dependencies from hidden states to schedule parallel reveals |
| [Stability-Weighted Decoding for Diffusion Language Models](https://arxiv.org/abs/2604.17068) | 2026.04 | Arxiv | Reweights token confidence by prediction stability across denoising steps |
| [R²-dLLM: Accelerating Diffusion Large Language Models via Spatio-Temporal Redundancy Reduction](https://arxiv.org/abs/2604.18995) | 2026.04 | Arxiv | Targets spatial and temporal decoding redundancy through inference and training changes |
| [Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models](https://arxiv.org/abs/2603.04893) | 2026.03 | NeurIPS | Increases sample diversity without retraining to improve pass-at-k performance |
| [Efficient Self-Evaluation for Diffusion Language Models via Sequence Regeneration](https://arxiv.org/abs/2603.02760) | 2026.03 | ACL | Uses regeneration confidence to select a stopping point for variable-length decoding |
| [Swordsman: Entropy-Driven Adaptive Block Partition for Efficient Diffusion Language Models](https://arxiv.org/abs/2602.04399) | 2026.02 | ICML | Adapts decoding block lengths using token entropy |
| [Divide and Conquer: Accelerating Diffusion-Based Large Language Models via Adaptive Parallel Decoding](https://arxiv.org/abs/2602.23792) | 2026.02 | Arxiv | Uses a three-phase divide-and-conquer schedule for adaptive parallel decoding |
| [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/abs/2602.08676) | 2026.02 | Arxiv | Uses separate confidence thresholds for filling masks and editing tokens |
| [Fast-Decoding via Progress-Aware Confidence Schedules](https://arxiv.org/abs/2512.02892) | 2025.12 | ACL Findings | Stops denoising using a progress-dependent threshold on aggregate logit margins |
| [ReFusion: A Diffusion Large Language Model with Parallel Autoregressive Decoding](https://arxiv.org/abs/2512.13586v1) | 2025.12 | ICLR | Reorders token positions to combine parallel proposals with causal decoding |
| [Context-Aware Initialization for Reducing Generative Path Length in Diffusion Language Models](https://arxiv.org/abs/2512.19004v1) | 2025.12 | Arxiv | Warm-starts masked denoising with prompt-conditioned predictions from an auxiliary model |
| [Orchestrating Dual-Boundaries: An Arithmetic Intensity Inspired Acceleration Framework for Diffusion Language Models](https://arxiv.org/abs/2511.21759v1) | 2025.11 | DAC | Tunes prefill and denoising boundaries to their different arithmetic intensities |
| [Beyond Confidence: Adaptive and Coherent Decoding for Diffusion Language Models](https://arxiv.org/abs/2512.02044v1) | 2025.11 | ICML | Selects parallel decoding updates using contextual coherence as well as confidence |
| [Loopholing Discrete Diffusion: Deterministic Bypass of the Sampling Wall](https://arxiv.org/abs/2510.19304) | 2025.10 | ICLR | Carries information across stochastic denoising steps through a deterministic pathway |
| [Saber: Efficient Sampling with Backtracking Enhanced Remasking](https://arxiv.org/abs/2510.18165) | 2025.10 | ACL | Backtracks and remasks when earlier commitments impair structured decoding |
| [CreditDecoding: Parallel Decoding with Trace Credits](https://arxiv.org/abs/2510.06133) | 2025.10 | ACL | Uses evidence from prior denoising steps to commit tokens sooner |
| [Accelerating dLLM Inference via Local Determinism Propagation](https://arxiv.org/abs/2510.07081) | 2025.10 | Arxiv | Propagates local token determinism to permit more parallel updates |
| [Fast and Fluent Diffusion Language Models via Convolutional Decoding and Rejective Fine-tuning](https://arxiv.org/abs/2509.15188v1) | 2025.09 | NeurIPS | Combines convolutional decoding with fine-tuning on rejected generation candidates |
| [AdaBlock-dLLM: Semantic-Aware Inference via Adaptive Block Size](https://arxiv.org/pdf/2509.26432) | 2025.09 | ICLR | Adapts inference block size to semantic structure without training |
| [dParallel: Learnable Parallel Decoding for dLLMs](https://arxiv.org/abs/2509.26488) | 2025.09 | ICLR | Learns which tokens can be decoded together in parallel |
| [Learning to Parallel: Accelerating dLLMs via Learnable Parallel Decoding](https://arxiv.org/abs/2509.25188) | 2025.09 | ICLR | Predicts which intermediate token proposals will match final predictions |
| [Beyond Fixed: Training-Free Variable-Length Denoising for Diffusion Large Language Models](https://arxiv.org/abs/2508.00819) | 2025.08 | ICLR | Makes fixed-canvas diffusion models generate variable-length outputs without retraining |
| [DPad: Efficient Diffusion Language Models with Suffix Dropout](https://arxiv.org/abs/2508.14148v2) | 2025.08 | ICLR | Truncates suffix attention to a small local diffusion scratchpad |
| [Wide-In, Narrow-Out: Revokable Decoding for Effective dLLMs](https://arxiv.org/pdf/2507.18578) | 2025.07 | ICLR | Overgenerates provisional candidates and revokes weak commitments during decoding |
| [Accelerating Diffusion Large Language Models with SlowFast Sampling: The Three Golden Principles](https://arxiv.org/abs/2506.10848v2) | 2025.06 | ICLR | Alternates exploratory and accelerated denoising according to decoding progress |
| [Plan for Speed: Dilated Scheduling for Masked Diffusion Language Models](https://arxiv.org/abs/2506.19037) | 2025.06 | ICML | Reveals nonadjacent token groups in parallel on a dilated schedule |
| [DLM-One: Diffusion Language Models for One-Step Generation](https://arxiv.org/pdf/2506.00290) | 2025.05 | Arxiv | Distills continuous text diffusion into one-step sequence generation |
| [Accelerating Diffusion LLMs via Adaptive Parallel Decoding (APD)](https://arxiv.org/abs/2506.00413v1) | 2025.05 | NeurIPS | Combines diffusion marginals with a small autoregressive model's joint probabilities |

### 5.3 Distillation, Quantization & Sparsity
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Student Anchoring for Few-Step Distillation of Unified Masked Diffusion Models](https://arxiv.org/abs/2612.32009) | 2026.12 | Arxiv | Anchors few-step multimodal distillation with lightweight student statistic estimation |
| [Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models](https://arxiv.org/abs/2612.27657) | 2026.12 | NeurIPS Workshop | Restricts active MoE expert pools according to denoising phases |
| [DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention](https://arxiv.org/abs/2612.19852) | 2026.12 | Arxiv | Trains a sparse indexer to select shared history across draft positions |
| [Bidirectional Centered Score Matching for Discrete Diffusion Distillation](https://arxiv.org/abs/2611.04279) | 2026.11 | Arxiv | Discrete score distillation |
| [DUET: Dual-Sparse Inference for Block Diffusion Language Models](https://arxiv.org/abs/2611.09239) | 2026.11 | Arxiv | Sparsifies prefix keys and values alongside early denoising queries |
| [DRAMA: Dissecting Attention Redundancy for Accelerating Multimodal Diffusion Large Language Models](https://arxiv.org/abs/2611.16345) | 2026.11 | NeurIPS | Multimodal attention sparsity |
| [RISA: Recoverable Sparse Attention for Block-Diffusion Language Models](https://arxiv.org/abs/2611.22191) | 2026.11 | Arxiv | Recoverable sparse attention |
| [Quantizing Diffusion LLMs under Parallel Decoding: Commitment Risk and the Parallelism Tax](https://arxiv.org/abs/2611.30587) | 2026.11 | Arxiv | Reweights layer quantization calibration by the risk of incorrect commitments |
| [CommitQuant: Commitment-Aware Quantization for Multimodal Diffusion Language Models](https://arxiv.org/abs/2611.35760) | 2026.11 | Arxiv | Quantizes multimodal diffusion models while preserving position and token commitments |
| [ITC-MoE: Importance-guided Token-aware Compression for MoE Diffusion Language Models](https://arxiv.org/abs/2610.01296) | 2026.10 | Arxiv | MoE low-rank compression |
| [Preserving Mathematical Reasoning in Compressed Diffusion Language Models via Trajectory-Aware Low-Rank Approximation](https://arxiv.org/abs/2610.03326) | 2026.10 | Arxiv | Trajectory-aware low-rank compression |
| [SoloQ: Calibration-Free Quantization for Diffusion Language Models](https://arxiv.org/abs/2610.07121) | 2026.10 | Arxiv | Calibration-free 4-bit quantization |
| [Omni-Diffusion-Distill: Few-Step Distillation of Unified Multimodal Diffusion Large Language Models](https://arxiv.org/abs/2610.10990) | 2026.10 | ICLR | Multimodal few-step distillation |
| [Different Tasks, Different Timesteps: Temporal Task-Aware Quantization for Diffusion Language Models](https://arxiv.org/abs/2610.31198) | 2026.10 | Arxiv | Allocates activation precision across tasks and denoising steps |
| [HiLo-RD: Cross-Budget Self-Distillation for Masked Diffusion Language Models](https://arxiv.org/abs/2610.36901) | 2026.10 | Arxiv | Distills high-budget denoising representations into generations with fewer steps |
| [KV Cache Quantization for Diffusion Language Models](https://arxiv.org/abs/2610.39853) | 2026.10 | EMNLP Findings | KV cache quantization |
| [Step-dLLM: Adaptive Step-aware Sparse Attention for Efficient Diffusion LLM Inference](https://arxiv.org/abs/2611.01320) | 2026.10 | NeurIPS | Step-aware sparse attention |
| [Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models](https://arxiv.org/abs/2609.15177) | 2026.09 | ICLR | Distills predictions across denoising times on model-generated trajectories |
| [Hesitation-Aware On-Policy Distillation for Diffusion Language Models](https://arxiv.org/abs/2609.33301) | 2026.09 | Arxiv | Distills teacher distributions across all masked positions to capture uncertainty |
| [JustQuant: You Don't Need Smoothing, SVD, or Rotation for 4-Bit Activation Quantization](https://arxiv.org/abs/2609.33601) | 2026.09 | Arxiv | Trains diffusion models for simple four-bit activation quantization at deployment |
| [Distribution Matching Distillation for Continuous Diffusion Language Models](https://arxiv.org/abs/2609.40235) | 2026.09 | ICLR | Distills continuous text denoisers by matching student and teacher distributions |
| [Understanding and Enabling Score Distillation in Continuous Diffusion Language Models](https://openreview.net/forum?id=EKOJO3jGHl) | 2026.09 | ICLR | Adapts score distillation while preserving noise-dependent variation in generated text |
| [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](https://openreview.net/forum?id=LoTA2X1BKF) | 2026.09 | ICLR | Optimizes independent quantization bases for four-bit speculative draft models |
| [How to Train Your Latent Flow Map for Few-Step Text Generation](https://openreview.net/forum?id=bPRgkZ2qJC) | 2026.09 | ICLR | Distills latent diffusion into flow maps with aligned decoders |
| [SwiftDLM: From Trajectory Imitation to Self-Exploration in Diffusion Language Models](https://openreview.net/forum?id=4YH7vRE8JL) | 2026.09 | ICLR | Distills intermediate trajectories before efficiency-aware reinforcement learning |
| [REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches](https://openreview.net/forum?id=69ScEMmTG7) | 2026.09 | ICLR | Distills dense teachers into students conditioned on approximate cached states |
| [S²I-dLLM: From Sparsity and Specialization to Adaptive Acceleration in Multimodal Diffusion LLMs](https://openreview.net/forum?id=FZ0RQAyVHY) | 2026.09 | ICLR | Adapts layer, channel, and token computation to multimodal task demands |
| [REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models](https://arxiv.org/abs/2608.01784) | 2026.08 | AAAI | Allocates expert computation by refinement needs while preserving the router |
| [OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models](https://arxiv.org/abs/2608.02942) | 2026.08 | AAAI | Distills on-policy transitions with consistency-guided compression for few-step generation |
| [SelFusion: Self-distillation for Diffusion Language Models](https://arxiv.org/abs/2608.22898) | 2026.08 | ACL | Transfers supervision bidirectionally between two modes of a diffusion model |
| [Loop-Distill: Refining Information Flow in Diffusion Large Language Models](https://openreview.net/forum?id=w9AtxUbfFB) | 2026.08 | ICLR | Distills recurrent shallow-layer masked-state refinement into single-pass diffusion models |
| [Seeing the End at Step Zero: Accelerating Diffusion MLLMs via MLP Sparsity-Aware Truncation](https://arxiv.org/abs/2607.14557) | 2026.07 | ACM MM | Detects an MLP sparsity boundary for one-shot inference truncation |
| [Trace-Based On-Policy Distillation for Masked Diffusion Language Models](https://arxiv.org/abs/2607.16872) | 2026.07 | Arxiv | Transfers reasoning from teacher traces on student-generated diffusion trajectories |
| [Multi-Mask Diffusion Language Models for Few-Step Generation](https://arxiv.org/abs/2607.19686) | 2026.07 | COLM | Introduces multiple mask states and a closed-form few-step training objective |
| [Neuromorphic Diffusion Language Models: Addressing Compute and Memory Bottlenecks via Sparsity and Block Denoising](https://arxiv.org/abs/2607.24841) | 2026.07 | IEEE SiPS Workshop | Combines sparse computation and block diffusion for neuromorphic inference |
| [STaR-Quant: State-Time Consistent Post-Training Quantization for Diffusion Large Language Models](https://arxiv.org/abs/2606.04945) | 2026.06 | Arxiv | Calibrates diffusion model quantization across denoising states and times |
| [FAIR-Calib: Frontier-Aware Instability-Reweighted Calibration for Post-Training Quantization of Diffusion Large Language Models](https://arxiv.org/abs/2606.06547) | 2026.06 | ICML | Reweights quantization calibration toward unstable tokens near the decoding frontier |
| [TAD: Temporal-Aware Trajectory Self-Distillation for Fast and Accurate Diffusion LLM](https://arxiv.org/abs/2605.09536) | 2026.05 | ICLR | Self-distills diffusion trajectories with supervision adapted to token timing |
| [Infinite Mask Diffusion for Few-Step Distillation](https://arxiv.org/abs/2605.10518) | 2026.05 | ICML | Introduces stochastic infinite-state masks to distill few-step generators |
| [Self-Distilled Trajectory-Aware Boltzmann Modeling for Diffusion Language Models](https://arxiv.org/abs/2605.11854) | 2026.05 | Arxiv | Ranks self-generated denoising trajectories with a Boltzmann training objective |
| [DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling](https://arxiv.org/abs/2605.23605) | 2026.05 | NeurIPS | Adds semantic latents and consistency distillation for faster masked generation |
| [Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation](https://arxiv.org/abs/2605.07924) | 2026.05 | NeurIPS | Distills energy-shaped discrete flow trajectories into few-step language generators |
| [FastDiSS: Few-step Match Many-step Diffusion Language Model on Sequence-to-Sequence Generation](https://arxiv.org/abs/2604.05551) | 2026.04 | ACL Findings | Distills many-step sequence-to-sequence diffusion while addressing self-conditioning errors |
| [On the Quantization Robustness of Diffusion Language Models in Coding Benchmarks](https://arxiv.org/abs/2604.20079) | 2026.04 | Arxiv | Tests GPTQ and Hessian-aware post-training quantization on diffusion coding models |
| [Turning the TIDE: Cross-Architecture Distillation for Diffusion Large Language Models](https://arxiv.org/abs/2604.26951) | 2026.04 | Arxiv | Distills diffusion language models across different student and teacher architectures |
| [Sink-Aware Pruning for Diffusion Language Models](https://arxiv.org/abs/2602.17664) | 2026.02 | Arxiv | Uses attention sink variability to guide diffusion model pruning |
| [Dynamic Expert Sharing: Decoupling Memory from Parallelism in Mixture-of-Experts Diffusion LLMs](https://arxiv.org/abs/2602.00879) | 2026.01 | NeurIPS | Shares selected experts across each parallel diffusion decoding block |
| [CDLM: Consistency Diffusion Language Models For Faster Sampling](https://arxiv.org/abs/2511.19269) | 2025.11 | MLSys | Trains denoising consistency across steps to accelerate parallel sampling |
| [Ultra-Fast Language Generation via Discrete Diffusion Divergence Instruct](https://arxiv.org/abs/2509.25035v2) | 2025.09 | ICLR | Distills pretrained denoisers for few-step generation through discrete divergence matching |
| [FS-DFM: Few-Step Diffusion Language Model](https://arxiv.org/abs/2509.20624) | 2025.09 | ICLR | Trains discrete flow matching for few-step language generation |
| [SparseD: Sparse Attention for Diffusion Language Models](https://arxiv.org/abs/2509.24014) | 2025.09 | ICLR | Sparsifies attention to accelerate inference in diffusion language models |
| [LLaDA-MoE: A Sparse MoE Diffusion Language Model](https://arxiv.org/abs/2509.24389v1) | 2025.09 | Arxiv | Uses sparse expert routing with 1.4B active parameters out of 7B |
| [Sparse-dLLM: Accelerating Diffusion LLMs with Dynamic Cache Eviction](https://arxiv.org/abs/2508.02558) | 2025.08 | Arxiv | Dynamically evicts cached states and uses delayed bidirectional sparse attention |
| [DLLMQuant: Quantizing Diffusion-based Large Language Models](https://arxiv.org/abs/2508.14090) | 2025.08 | ICML | Calibrates post-training quantization across masked denoising states |
| [Beyond Autoregression: Fast LLMs via Self-Distillation Through Time](https://arxiv.org/abs/2410.21035) | 2024.10 | ICLR | Self-distills across denoising timesteps to train parallel token generation |

### 5.4 Inference Frameworks & Systems
> **New section**: production-grade frameworks and runtime engineering for dLLMs.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models](https://arxiv.org/abs/2612.27657) | 2026.12 | NeurIPS Workshop | Batches nearby denoising phases to increase cross-request expert reuse |
| [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](https://arxiv.org/abs/2612.21600) | 2026.12 | Arxiv | Schedules block-diffusion serving around dynamic denoising steps and multi-GPU throughput |
| [BASIL: Breaking the Autoregressive Bandwidth Limit with Co-Designed Speculative Inference on Edge FPGAs](https://arxiv.org/abs/2612.19859) | 2026.12 | Arxiv | Co-designs FPGA processing engines for DFlash drafting and target verification |
| [dLLMSlice: Elastic SM Partitioning and Layer-Preemptible Refresh for Diffusion LLM Serving](https://arxiv.org/abs/2612.13541) | 2026.12 | Arxiv | Preempts layerwise cache refreshes to share GPU multiprocessors elastically |
| [Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10463) | 2026.12 | Arxiv | Optimizes batching, committed-token reuse, and communication in diffusion MoE serving |
| [Split-KV: Efficient Context Parallelism for Training Diffusion Drafters](https://arxiv.org/abs/2611.05926) | 2026.11 | Arxiv | Distributes drafter training while keeping key–value shards local across ranks |
| [The Hidden Cost of MoE Diffusion Decoding: Profiling and Fixing the Sampler](https://arxiv.org/abs/2611.21852) | 2026.11 | NeurIPS Workshop | MoE sampler kernels |
| [SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches](https://arxiv.org/abs/2611.35534) | 2026.11 | Arxiv | Compressed drafter-training caches |
| [SpecSearch: Towards Hardware-Aware Efficient Speculative Decoding](https://arxiv.org/abs/2611.22296) | 2026.11 | Arxiv | Tunes DFlash deployment for GPU and workload characteristics |
| [DynaTE: Accelerating Diffusion LLMs via Dynamic Token Execution](https://arxiv.org/abs/2610.11284) | 2026.10 | Arxiv | Adapts accelerator execution to changing token states during diffusion decoding |
| [Prefilling-dLLM v2: Learned Chunk Routing for Long-Context Diffusion Language Models](https://arxiv.org/abs/2610.17868) | 2026.10 | Arxiv | Learned chunk routing |
| [TableTune: Measured, Self-Correcting Draft-Length Tables for Dynamic Speculative Decoding](https://arxiv.org/abs/2610.38968) | 2026.10 | Arxiv | Online draft-length tuning |
| [DWISE: Denoising Workload-Informed Scheduling Engine](https://arxiv.org/abs/2610.39852) | 2026.10 | Arxiv | Schedules serving requests using predicted denoising workloads |
| [Hardware Acceleration of Block-Diffusion LLM for Edge Devices](https://arxiv.org/abs/2609.01084) | 2026.09 | Arxiv | Designs hardware for single-stream block diffusion inference on edge devices |
| [Epoch: Compiling Diffusion Blocks for Sparse MoE Serving](https://arxiv.org/abs/2609.09748) | 2026.09 | Arxiv | Compiles diffusion blocks into execution plans for sparse expert serving |
| [Block Parallelism For Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242) | 2026.09 | ICLR | Distributes corrupted-block computation across ranks for long-context diffusion training |
| [OLED-MoE: Accelerating MoE-Based dLLM Inference via Inter-Iteration Locality-Aware Expert Offloading](https://arxiv.org/abs/2609.33385) | 2026.09 | EuroSys | Retains experts across denoising iterations to reduce offloading costs |
| [Faster Block-Diffusion Serving with Distribution-Free Risk Guarantees](https://arxiv.org/abs/2609.33887) | 2026.09 | Arxiv | Calibrates block diffusion serving configurations with distribution-free risk guarantees |
| [Denoising Surface: Modeling and Predicting Inference Cost for Diffusion LLM Serving](https://arxiv.org/abs/2610.00499) | 2026.09 | ICLR | Predicts serving cost from a block-by-step map of denoising work |
| [Serving Masked Diffusion LLMs: Characterization and Design Principles from Real Hardware](https://arxiv.org/abs/2608.23807) | 2026.08 | Arxiv | Measures serving bottlenecks on hardware and derives a batching timeout |
| [FlashDrive: Flash Vision-Language-Action Inference for Autonomous Driving](https://arxiv.org/abs/2608.12932) | 2026.08 | Arxiv | Co-designs the inference pipeline for autonomous-driving vision–language–action models |
| [TailSieve: Partial-Rollout-Guided Tail Routing for LLM Rollouts](https://arxiv.org/abs/2608.22788) | 2026.08 | ICLR | Routes slow inference requests and allocates replicas from partial rollouts |
| [Sangam: Efficiently Serving Diffusion LLMs with the AR Stack](https://arxiv.org/abs/2607.04206) | 2026.07 | Arxiv | Adapts autoregressive serving infrastructure for cached block diffusion inference |
| [BlockServe: Block-Grained Continuous Batching for High-Throughput Diffusion LLM Serving](https://arxiv.org/abs/2607.08930) | 2026.07 | Arxiv | Continuously batches requests and evicts completions at diffusion block boundaries |
| [Efficient On-Device Diffusion LLM Inference with Mobile NPU](https://arxiv.org/abs/2606.13740) | 2026.06 | Arxiv | Coordinates cache reuse and speculative decoding for mobile NPU inference |
| [DiLaServe: High SLO Attainment Serving for Diffusion Language Models](https://arxiv.org/abs/2606.29094) | 2026.06 | Arxiv | Schedules diffusion inference across a cluster against service-level objectives |
| [dlmserve](https://github.com/iOptimizeThings/dlmserve) | 2026.05 | Repo | Serves LLaDA models with step-level batching and an OpenAI-compatible API |
| [TIDE: Efficient and Lossless MoE Diffusion LLM Inference with I/O-aware Expert Offload](https://arxiv.org/abs/2605.20179) | 2026.05 | ICLR | Offloads mixture-of-experts weights by exploiting activation stability across denoising |
| [FOCUS: DLLMs Know How to Tame Their Compute Bound](https://arxiv.org/abs/2601.23278) | 2026.01 | ICML | Evicts tokens from active computation to increase diffusion inference throughput |
| [dInfer: An Efficient Inference Framework for Diffusion Language Models](https://arxiv.org/abs/2510.08666v2) | 2025.10 | Arxiv | Decouples model execution and sampling in a modular diffusion inference framework |
| [JetEngine (SDAR)](https://github.com/JetAstra/SDAR) | 2025.10 | Repo | Serves SDAR block diffusion through a lightweight high-throughput inference engine |
| [Seed Diffusion: Large-Scale dLLM with High-Speed Inference](https://lf3-static.bytednsdoc.com/obj/eden-cn/hyvsmeh7uhobf/sdiff_updated.pdf) | 2025.08 | Arxiv | Introduces a code-focused diffusion language model designed for fast inference |
| [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298v1) | 2025.06 | Arxiv | Releases commercial-scale text diffusion models for low-latency generation |

### 5.5 Speculative Decoding & Draft Verification
> **Scope**: Drafting, self-speculation, draft trees, and verification methods developed or evaluated with an active diffusion language drafter or verifier. Hybrid pipelines qualify when the diffusion language model drafts or verifies tokens.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding](https://arxiv.org/abs/2612.30324) | 2026.12 | ICLR | Retrieves relevant long-video context dynamically for DFlash draft attention |
| [DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling](https://arxiv.org/abs/2612.30164) | 2026.12 | ECCV | Speculates sliding diffusion blocks and verifies consistency across consecutive trajectories |
| [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | 2026.12 | Arxiv | Uses shallow diffusion drafting with causal verification and shared prefix caches |
| [ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference](https://arxiv.org/abs/2612.26034) | 2026.12 | Arxiv | Recovers target-supported sibling branches from rejected DFlash draft trees |
| [Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding](https://arxiv.org/abs/2612.26162) | 2026.12 | Arxiv | Calibrates draft-tree scores and separates prefix from masked-suffix verification |
| [OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](https://arxiv.org/abs/2612.25785) | 2026.12 | Arxiv | Decouples block-diffusion proposals from frozen autoregressive targets using lightweight adapters |
| [LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models](https://arxiv.org/abs/2612.26350) | 2026.12 | Arxiv | Denoises temporary noise positions in shallow loops and reuses repeated suffixes |
| [DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding](https://arxiv.org/abs/2612.25909) | 2026.12 | Arxiv | Serially corrects shortlisted masked draft candidates before building large trees |
| [Zero Entropy Speculative Decoding](https://arxiv.org/abs/2612.25280) | 2026.12 | Arxiv | Fixes sampling randomness to improve speculation with a DFlash 2 drafter |
| [SpeCo: Unifying Draft Model Training for Speculative Decoding](https://arxiv.org/abs/2612.23918) | 2026.12 | Arxiv | Unifies diffusion drafter training with online policy co-training and multiple backends |
| [Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding](https://arxiv.org/abs/2612.23699) | 2026.12 | Arxiv | Fuses target features and mixes draft slots across diffusion drafter architectures |
| [DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding](https://arxiv.org/abs/2612.23924) | 2026.12 | Arxiv | Combines retrieved continuations with neural diffusion draft candidates under shared budgets |
| [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239) | 2026.12 | Arxiv | Adapts attention with switchable LoRA for bidirectional self-drafting and causal verification |
| [When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE](https://arxiv.org/abs/2612.19754) | 2026.12 | Arxiv | Tests speculation-consistent verifier alignment and contracted co-distilled diffusion drafters |
| [DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention](https://arxiv.org/abs/2612.19852) | 2026.12 | Arxiv | Batches context retrieval across diffusion draft layers to accelerate speculation |
| [BASIL: Breaking the Autoregressive Bandwidth Limit with Co-Designed Speculative Inference on Edge FPGAs](https://arxiv.org/abs/2612.19859) | 2026.12 | Arxiv | Matches diffusion draft blocks and training distributions to hardware deployment |
| [PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding](https://arxiv.org/abs/2612.18073) | 2026.12 | Arxiv | Previews target-cache paths and redrafts Domino subtrees before verification |
| [LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models](https://arxiv.org/abs/2612.19204) | 2026.12 | Arxiv | Prunes target experts within speculative verification windows for DFlash and MTP |
| [Reducing Verification and Drafting Costs in Lossless Speculative Decoding](https://arxiv.org/abs/2612.17739) | 2026.12 | Arxiv | Combines sparse DSpark drafting with graph-aware verification budgets and calibration |
| [VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents](https://arxiv.org/abs/2612.14598) | 2026.12 | Arxiv | Compacts multimodal agent histories and rectifies features for speculative drafting |
| [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) | 2026.12 | Arxiv | Selects distant evidence using target attention to improve diffusion draft acceptance |
| [LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10513) | 2026.12 | Arxiv | Allocates forest verification budgets across recurrent depths with DFlash 2 |
| [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](https://arxiv.org/abs/2612.06227) | 2026.12 | Arxiv | Overlaps drafting and verification using verifier-guided next-block proposals |
| [DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR](https://arxiv.org/abs/2612.04814) | 2026.12 | ICLR | Trains a cache-sharing diffusion adapter using acceptance-aligned reinforcement learning |
| [LoopD: Diffusion Drafting for Looped Language Models](https://arxiv.org/abs/2612.03418) | 2026.12 | Arxiv | Drafts future tokens with shallow diffusion loops and overlaps tree verification |
| [Far, Not Just Long: What Limits Long-Context Speculative Decoding](https://arxiv.org/abs/2612.03576) | 2026.12 | Arxiv | Retrieves distant evidence within the effective range of diffusion drafters |
| [SpecOPD: Branch-Parallel On-Policy Distillation for Speculative Decoding](https://arxiv.org/abs/2611.02846) | 2026.11 | Arxiv | Parallelizes on-policy drafter sampling and teacher supervision across branches |
| [Hybrid Spark: Adaptive Speculative Decoding That Lets the Content Choose the Drafter](https://arxiv.org/abs/2611.05611) | 2026.11 | Arxiv | Chooses between a DSpark diffusion drafter and n-gram proposals |
| [D3D: Decoupled Diffusion Drafting for Asynchronous Speculative Decoding](https://arxiv.org/abs/2611.06425) | 2026.11 | ICLR | Asynchronous diffusion drafting |
| [SpecCTMC: Exact Speculative Simulation of Diffusion Language Model Continuous-Time Markov Chains](https://arxiv.org/abs/2611.08362) | 2026.11 | Arxiv | Exact CTMC speculation |
| [D-REAL: Acceptance-Length Optimization with Unbiased Gradients for Speculative Decoding](https://arxiv.org/abs/2611.10432) | 2026.11 | Arxiv | Drafter RL, accepted length |
| [D3Tree: Learning to Prune Block-Diffusion Draft Trees for Efficient Verification](https://arxiv.org/abs/2611.11371) | 2026.11 | Arxiv | Learned draft-tree pruning |
| [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](https://arxiv.org/abs/2611.12356) | 2026.11 | Arxiv | Fork-aware draft trees |
| [Multi-Future Drafting: Mixture Block Drafters for Tree-Verified Speculative Decoding](https://arxiv.org/abs/2611.13017) | 2026.11 | Arxiv | Mixture block drafting |
| [ForeSpark: Joint Draft and Verification Budget Scheduling for Parallel Speculative Decoding](https://arxiv.org/abs/2611.13442) | 2026.11 | Arxiv | Schedules DFlash 2 drafting and target verification jointly |
| [REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding](https://arxiv.org/abs/2611.14399) | 2026.11 | Arxiv | Optimizes expected accepted length for the Domino diffusion drafter |
| [MMFlash: Faster Speculative Decoding for Vision-Language Models](https://arxiv.org/abs/2611.18482) | 2026.11 | Arxiv | Weights visually dependent tokens more heavily when training speculative drafters |
| [DynaDFlash: Dynamic Feature Projection for Block Diffusion Speculators](https://arxiv.org/abs/2611.19085) | 2026.11 | Arxiv | Dynamically gates target hidden layers before projecting features for drafting |
| [DNeo: Your Parallel Draft Model Needs Better Target Feature Encoding](https://arxiv.org/abs/2611.21925) | 2026.11 | Arxiv | Encodes rejected draft proposals in a working memory for feature attention |
| [VisHead-Spec: Head-Routed Visual Attention for Multimodal Speculative Decoding](https://arxiv.org/abs/2611.21839) | 2026.11 | Arxiv | Visual KV head routing |
| [NarrowSpec: Draft Hidden Width Need Not Match the Target in Speculative Decoding](https://arxiv.org/abs/2611.23835) | 2026.11 | Arxiv | Narrows the drafter residual stream while largely preserving speculative acceptance |
| [Beam Model Technical Report (DFlash 2)](https://arxiv.org/abs/2611.26358) | 2026.11 | Arxiv | Trains a DFlash 2 drafter for long-context language generation; [§4.6](https://arxiv.org/html/2611.26358#S4.SS6) |
| [CoPyro: Feeding Copy Proposals to Parallel Drafters](https://arxiv.org/abs/2611.27217) | 2026.11 | Arxiv | Conditions parallel speculative drafters on copied tokens in place of masks |
| [Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs](https://arxiv.org/abs/2611.28349) | 2026.11 | Arxiv | Combines grammar proposals with DFlash and other learned drafters |
| [Look Back, Draft Ahead: Corrective Prefix Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2611.31112) | 2026.11 | Arxiv | Corrective prefix attention |
| [Wavefront: Low-Rank Drafting with Parallel Causal Refinement for Speculative Decoding](https://arxiv.org/abs/2611.31638) | 2026.11 | Arxiv | Reduces DFlash draft readout cost with parallel causal refinement |
| [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](https://arxiv.org/abs/2611.32269) | 2026.11 | Arxiv | Noise-coupled draft trees |
| [DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity](https://arxiv.org/abs/2611.34776) | 2026.11 | Arxiv | Reuses sparse target caches when denoising parallel draft blocks |
| [SpecGUI: Co-Designing Phase-Specialised Speculative Decoding and Visual Token Pruning for Efficient GUI Agents](https://arxiv.org/abs/2611.36290) | 2026.11 | Arxiv | Combines phase-specific speculative decoding and visual pruning for GUI agents |
| [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](https://arxiv.org/abs/2611.35587) | 2026.11 | Arxiv | Verifies DFlash draft trees with in-call cache repair on NPUs |
| [DMTP: A Better First Token for Block Drafting via MTP](https://arxiv.org/abs/2611.37561) | 2026.11 | Arxiv | MTP and DFlash |
| [Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) | 2026.11 | ICLR | Overlaps looped masked drafting with target-model verification |
| [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](https://arxiv.org/abs/2611.04055) | 2026.11 | Arxiv | Adapts verification length for DFlash drafts on hybrid targets |
| [Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters](https://arxiv.org/abs/2611.38735) | 2026.11 | Arxiv | Reranks DFlash 2 candidate paths with a mixture of speculators |
| [SpecFold: Folding Multi-Branch Redundancy for Faster Speculative Decoding in Diffusion Language Models](https://arxiv.org/abs/2610.04875) | 2026.10 | Arxiv | Shares redundant branch states during multi-branch speculative verification |
| [OCRia-1 Technical Report (DFlash 2)](https://arxiv.org/abs/2611.00092) | 2026.10 | Arxiv | Uses dynamic programming to select DFlash 2 drafts for document OCR; [§E.2](https://arxiv.org/html/2611.00092#A5.SS2) |
| [DRelay: Global Draft Context for Prefix-Aware Parallel Speculative Decoding Repair](https://arxiv.org/abs/2610.01439) | 2026.10 | Arxiv | Repairs masked-block draft paths using cross-position candidate evidence |
| [SharpDraft: Accelerating Long-Context Speculative Decoding with Cardinality-Aware Query Scaling](https://arxiv.org/abs/2610.05106) | 2026.10 | Arxiv | Long-context draft attention |
| [AdaSpark: Adaptive DSpark with Online Learning for Tree Verification and N-gram Fill](https://arxiv.org/abs/2610.05774) | 2026.10 | Arxiv | Online verification scheduling |
| [D-Loop: Looped Diffusion Drafting for Speculative Decoding](https://arxiv.org/abs/2610.06011) | 2026.10 | ICLR | Looped diffusion drafter |
| [DLoop: Looped Speculative Decoding](https://arxiv.org/abs/2610.07659) | 2026.10 | ICLR | Looped draft verification |
| [Training Parallel Speculative Draft Models by Directly Minimizing Expected Decoding Rounds](https://arxiv.org/abs/2610.10411) | 2026.10 | ICLR | Expected decoding rounds |
| [Factorization-Guided Training and Inference for Diffusion-Drafted Speculative Decoding](https://arxiv.org/abs/2610.23935) | 2026.10 | Arxiv | Uses complementary factorizations to guide diffusion drafting and verification |
| [Contextual Correction of Parallel Drafts for Speculative Decoding](https://arxiv.org/abs/2610.12570) | 2026.10 | Arxiv | DFlash draft correction |
| [ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models](https://arxiv.org/abs/2610.20503) | 2026.10 | Arxiv | Recurrent target states |
| [TreeSpark: Learning to Draft the Trees You Verify for Speculative Decoding](https://arxiv.org/abs/2610.20175) | 2026.10 | Arxiv | Trains a semi-autoregressive drafter on tree-verification outcomes |
| [On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](https://arxiv.org/abs/2610.22543) | 2026.10 | ICLR | Predicts commitment order to accelerate speculative diffusion decoding |
| [PV-Decoding: Progressive Verification Decoding with Decode Gating for Diffusion Language Models](https://arxiv.org/abs/2610.24722) | 2026.10 | EMNLP Findings | Progressively verifies block diffusion drafts using confidence gating |
| [DStill: Trajectory Consistency Distillation for Accelerated One-Step Drafting in Block Diffusion Speculative Decoding](https://arxiv.org/abs/2610.27379) | 2026.10 | Arxiv | One-step drafter distillation |
| [ReAnchor: Reusing Rejected Verifier States for Diffusion Drafting](https://arxiv.org/abs/2610.26531) | 2026.10 | Arxiv | Reuses rejected verifier states to draft blocks from shifted positions |
| [TeCoP: Accelerating Diffusion Large Language Model Decoding via Tentative Context Pipelining](https://arxiv.org/abs/2610.27583) | 2026.10 | Arxiv | Overlaps neighboring block denoising with tentative context and draft verification |
| [One Call Ahead: Packed Self-Speculative Decoding with Diffusion Drafting](https://arxiv.org/abs/2610.33379) | 2026.10 | Arxiv | Packs self-speculative drafting and verification into one forward pass |
| [Multi-Draft On-Policy Distillation for Diffusion Drafters](https://arxiv.org/abs/2610.37778) | 2026.10 | Arxiv | Distills diffusion drafts using supervision from multiple candidate prefixes |
| [TraceSpec: Understanding and Improving Speculative Decoding for LLM Agents](https://arxiv.org/abs/2610.41177) | 2026.10 | Arxiv | Uses agent rollout trajectories to guide adaptive drafter training |
| [DFlow: Enabling Verifier Information Flow in Block Diffusion Speculative Decoding](https://arxiv.org/abs/2609.06498) | 2026.09 | Arxiv | Transfers hidden information from the verifier across drafting rounds |
| [Carryover Drafting: Recycling Rejected States for Speculative Decoding](https://arxiv.org/abs/2609.14717) | 2026.09 | ICLR | Recycles rejected verification states to condition subsequent speculative drafts |
| [H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache](https://arxiv.org/abs/2609.24197) | 2026.09 | ICLR | Combines target cache and hidden states without a separate drafter cache |
| [When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396) | 2026.09 | ICLR | Guarantees overlap between parallel drafting and verification in each round |
| [From Position Risks to Block Survival: Faster Generation for Diffusion Language Models](https://arxiv.org/abs/2609.33390) | 2026.09 | ICLR | Trains and selects draft proposals to maximize verified block progress |
| [Tsubame: Tree Replay for Diffusion-Based Speculative Decoding](https://arxiv.org/abs/2609.33652) | 2026.09 | Arxiv | Replays draft trees for stochastic diffusion-based speculative decoding |
| [Reciprocal Guidance: Orchestrating Draft and Verify Budgets for Advancing the Diffusion-AR Self-Speculation Frontier](https://arxiv.org/abs/2609.34388) | 2026.09 | Arxiv | Adapts draft and verification budgets to changing serving load |
| [BV Loss: Block Verification-Aware Loss for Block Diffusion Speculative Decoding](https://arxiv.org/abs/2609.34832) | 2026.09 | ICLR | Trains block drafters to maximize expected accepted prefix length |
| [Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](https://arxiv.org/abs/2609.36173) | 2026.09 | ICLR | Injects causal information across draft layers to improve token dependencies |
| [LongSpark: Efficient speculative decoding with a fixed-cost parallel drafter](https://arxiv.org/abs/2609.37029) | 2026.09 | Arxiv | Keeps drafting cost fixed using multiscale summaries of verifier states |
| [DScale: Scaling Block-Diffusion Speculative Decoding with Adaptive Verification](https://arxiv.org/abs/2609.37532) | 2026.09 | Arxiv | Adapts verification while preserving the block drafter and draft length |
| [DEdit: Iterative Draft Editing for Speculative Decoding](https://arxiv.org/abs/2609.38510) | 2026.09 | ICLR | Drafts by parallel unmasking and iteratively edits speculative token proposals |
| [Recovering Off-Policy Supervision for Speculative Decoding](https://arxiv.org/abs/2609.38795) | 2026.09 | Arxiv | Recovers supervision for off-policy speculative drafts with training rollouts |
| [UBTree: Parallel Tree Drafting via Unigram and Bigram Models for Speculative Decoding](https://arxiv.org/abs/2609.39972) | 2026.09 | ICLR | Builds draft trees from DFlash proposals with bigram scoring |
| [Diffusion Drafts, AR Verifies: Accelerating Document OCR with Self-Speculative Decoding](https://arxiv.org/abs/2609.26638) | 2026.09 | Arxiv | Drafts document OCR tokens with diffusion and verifies them autoregressively |
| [Request Forest: Jointly Growing Verification Trees for Speculative Decoding](https://openreview.net/forum?id=NzEMaGTbQ8) | 2026.09 | ICLR | Allocates DFlash2 verification trees across concurrent requests by path priorities |
| [ReDraft: Your Verifier Is Secretly a Depth Supervisor for Recurrent Speculative Decoding](https://openreview.net/forum?id=uu9k80L7nK) | 2026.09 | ICLR | Allocates recurrent DFlash drafter depth using verifier-derived acceptance curves |
| [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](https://openreview.net/forum?id=LoTA2X1BKF) | 2026.09 | ICLR | Calibrates low-bit diffusion drafters to preserve verifier-accepted token prefixes |
| [SPEAR: Exact Self-Speculative Sampling from the Autoregressive-Order Policy of Diffusion Language Models](https://openreview.net/forum?id=lueiowOZZ7) | 2026.09 | ICLR | Verifies parallel drafts against exact autoregressive-order diffusion conditionals |
| [D2-SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models](https://openreview.net/forum?id=M8d3T9zDTc) | 2026.09 | ICLR | Uses dual diffusion draft models to diversify verified token continuations |
| [SpecGrove: Reusable Tree Capacity for Concurrent Diffusion Speculation](https://openreview.net/forum?id=kUybwAFqOH) | 2026.09 | ICLR | Allocates nested verification-tree tiers across concurrent DFlash requests |
| [Branch-Jacobi: Prefix-Conditioned Multi-Pass Drafting for Speculative Decoding](https://openreview.net/forum?id=6lDsDQnFPa) | 2026.09 | ICLR | Refines DFlash proposals with packed prefix-conditioned branches before target verification |
| [SAS: Scaling Speculative Drafting for Efficient 1T LLM Serving with Semi-Autoregressive Decoding](https://openreview.net/forum?id=RARM3oKsSJ) | 2026.09 | ICLR | Scales DFlash drafting through repeated causal groups and shared-weight rounds |
| [xPress: Parallel Refinement for Diffusion Drafters in Speculative Decoding](https://arxiv.org/abs/2608.02438) | 2026.08 | ICLR | Refines parallel diffusion drafts with a lightweight causal model |
| [DBLAST: Dependent Block Drafting for Stochastic Speculative Decoding](https://arxiv.org/abs/2608.05448) | 2026.08 | Arxiv | Models dependencies between draft tokens for stochastic speculative verification |
| [LibraSpec: Dynamic Diffusion-Based Speculative Decoding via Marginal-Gain-Driven Optimization](https://arxiv.org/abs/2608.08721) | 2026.08 | Arxiv | Chooses draft length by balancing marginal gain and verification cost |
| [From Positionwise Confidence to Prefix Scheduling: Verifier Skipping in Speculative Decoding](https://arxiv.org/abs/2608.14787) | 2026.08 | EMNLP Workshop | Compares confidence signals for committing speculative prefixes without verification |
| [LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](https://arxiv.org/abs/2608.20530) | 2026.08 | ICLR | Correlates per-position diffusion marginals with a lightweight likelihood model |
| [Trajectory-Level Speculative Decoding for Diffusion Language Models](https://arxiv.org/abs/2608.27514) | 2026.08 | ICML | Builds and verifies speculative denoising trajectories through confidence-stratified tree search |
| [ReTrace: Rejected-Trajectory Conditioning for Speculative Decoding](https://arxiv.org/abs/2608.29748) | 2026.08 | Arxiv | Conditions later speculative drafts on information from rejected trajectories |
| [From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding](https://arxiv.org/abs/2608.02123) | 2026.08 | Arxiv | Reuses parent-conditioned predictions to build speculative draft trees |
| [Approximate Speculative Decoding](https://arxiv.org/abs/2608.03447) | 2026.08 | AAAI | Selects the longest acceptable speculative prefix under an error budget |
| [TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding](https://arxiv.org/abs/2609.22098) | 2026.08 | Arxiv | Calibrates tree edge acceptance and adapts draft trees to load |
| [DARTree: Speculative Diffusion Decoding with Autoregressive Draft Trees](https://arxiv.org/abs/2608.13524) | 2026.08 | Arxiv | Extends a pretrained autoregressive correction head to tree drafting |
| [Verification-Aware Training for Speculative Decoding](https://arxiv.org/abs/2608.30135) | 2026.08 | NeurIPS | Trains DFlash and EAGLE-3 on simulated verifier acceptance outcomes |
| [Vision Is Not Overhead: One-Pass Block Drafting for Lossless Speculative Decoding in Vision-Language Models](https://arxiv.org/abs/2609.00355) | 2026.08 | Arxiv | Drafts visual-language token blocks in one pass for lossless speculation |
| [DominoTree: Conditional Tree-Structured Drafting with Domino for Speculative Decoding](https://arxiv.org/abs/2607.08642) | 2026.07 | Arxiv | Builds conditional speculative draft trees with a Domino drafter |
| [AdaFlash: Adaptive Speculative Decoding via On-Policy Distilled Diffusion Drafters](https://arxiv.org/abs/2607.19223) | 2026.07 | ICLR | Distills adaptive diffusion drafters on their own speculative rollouts |
| [AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding](https://arxiv.org/abs/2607.25852) | 2026.07 | Arxiv | Jointly trains multi-token and block-parallel speculative drafting modes |
| [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147) | 2026.07 | Arxiv | Adds causal correction and adaptive verification to a DFlash backbone |
| [Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://arxiv.org/abs/2607.05722) | 2026.07 | EMNLP | Drafts with diffusion and verifies autoregressively using the same model |
| [Trees from Marginals: Autoregressive drafting with factorized priors](https://arxiv.org/abs/2607.06763) | 2026.07 | ICLR | Conditions autoregressive tree proposals on pretrained DFlash token marginals |
| [Cost-Aware Diffusion Draft Trees for Speculative Decoding](https://arxiv.org/abs/2606.01813) | 2026.06 | Arxiv | Optimizes speculative draft trees for accepted tokens per unit time |
| [DFlare: Scaling Up Draft Capacity for Block Diffusion Speculative Decoding](https://arxiv.org/abs/2606.02091) | 2026.06 | EMNLP | Gives each speculative draft layer its own fused target features |
| [SimSD: Simple Speculative Decoding in Diffusion Language Models](https://arxiv.org/abs/2606.02544) | 2026.06 | NeurIPS | Uses plug-in attention masking for training-free diffusion speculation |
| [Teaching Diffusion to Speculate Left-to-Right](https://arxiv.org/abs/2606.11552) | 2026.06 | Arxiv | Trains diffusion drafters to align with left-to-right speculative verification |
| [BlockPilot: Instance-Adaptive Policy Learning for Diffusion-based Speculative Decoding](https://arxiv.org/abs/2606.31315) | 2026.06 | Arxiv | Learns instance-adaptive draft block sizes for speculative decoding |
| [PRESTO: Prefix-Aligned Tree Drafting for Diffusion Speculative Decoding](https://arxiv.org/abs/2607.22634) | 2026.06 | Arxiv | Builds speculative draft trees with prefix-aligned scoring |
| [GRAFT: Adaptive DLM-Based Draft Tree Construction with Target-Distilled Edge Scoring](https://arxiv.org/abs/2608.20375) | 2026.06 | Arxiv | Builds adaptive diffusion draft trees with target-distilled edge scores |
| [Factorization-Error-Free Discrete Diffusion Language Model via Speculative Decoding](https://arxiv.org/abs/2605.14305) | 2026.05 | Arxiv | Replaces independent token prediction with exact prefix-conditioned factorization |
| [PSD: Pushing the Pareto Frontier of Diffusion LLMs via Parallel Speculative Decoding](https://arxiv.org/abs/2605.15609) | 2026.05 | NeurIPS | Verifies parallel speculative proposals with hierarchical acceptance |
| [Domino: Decoupling Causal Modeling from Autoregressive Drafting in Speculative Decoding](https://arxiv.org/abs/2605.29707) | 2026.05 | EMNLP | Adds lightweight causal correction to DFlash-style masked block drafting |
| [DualDiffusion: A Speculative Decoding Strategy for Masked Diffusion Models](https://arxiv.org/abs/2604.05250) | 2026.04 | Arxiv | Uses approximate drafters and more accurate masked diffusion verifiers |
| [Accelerating Speculative Decoding with Block Diffusion Draft Trees](https://arxiv.org/abs/2604.12989) | 2026.04 | COLM | Constructs draft trees from per-position block diffusion distributions |
| [S2D2: Fast Decoding for Diffusion LLMs via Training-Free Self-Speculation](https://arxiv.org/abs/2603.25702) | 2026.03 | Arxiv | Applies training-free self-speculation to block diffusion decoding |
| [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) | 2026.02 | ICML | Drafts token blocks in parallel with target-conditioned block diffusion |
| [Fail Fast, Win Big: Rethinking the Drafting Strategy in Speculative Decoding via Diffusion LLMs](https://arxiv.org/abs/2512.20573) | 2025.12 | Arxiv | Rejects weak diffusion drafts early in autoregressive speculative decoding |
| [SpecDiff-2: Scaling Diffusion Drafter Alignment](https://arxiv.org/abs/2511.00606) | 2025.11 | MLSys | Aligns diffusion drafters with target models for scalable speculative decoding |
| [Self Speculative Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.04147) | 2025.10 | Arxiv | Uses the same diffusion model to draft and verify losslessly |
| [Spiffy: Multiplying Acceleration via Lossless Speculative Decoding](https://arxiv.org/pdf/2509.18085) | 2025.09 | ICML Workshop | Speculatively accelerates diffusion decoding while preserving its output distribution |
| [DiffuSpec: Unlocking dLLMs for Speculative Decoding](https://www.arxiv.org/pdf/2510.02358) | 2025.09 | ACL Findings | Uses pretrained diffusion models for single-pass speculative drafting |
| [Speculative Diffusion Decoding: Accelerating Language Generation through Diffusion](https://arxiv.org/abs/2408.05636) | 2024.08 | NAACL | Uses a discrete diffusion model to draft multiple speculative tokens |

---

## 6. Multi-modal & Physical AI

### 6.1 Multi-modal dLLMs
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [PITA: Unified Multimodal Flow Modeling in Raw Pixel Space](https://arxiv.org/abs/2612.30448) | 2026.12 | Arxiv | Unifies raw-pixel flow modeling with confidence-gated parallel text decoding |
| [DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling](https://arxiv.org/abs/2612.30164) | 2026.12 | ECCV | Generates document markup through a hybrid diffusion trajectory decoder |
| [Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking](https://arxiv.org/abs/2612.27166) | 2026.12 | Arxiv | Prioritizes multimodally important tokens to strengthen diffusion VLM alignment |
| [Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models](https://arxiv.org/abs/2612.11920) | 2026.12 | Arxiv | Carries denoising attention residuals across steps after removing progress signals |
| [The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX](https://arxiv.org/abs/2612.08794) | 2026.12 | Arxiv | Randomizes padding tails to reduce canvas-dependent stopping errors in table parsing |
| [Unified Continuous Diffusion for Multimodal Modeling](https://arxiv.org/abs/2612.06732) | 2026.12 | Arxiv | Unifies continuous text and image diffusion to align training gradients |
| [Flux Learns to Write](https://arxiv.org/abs/2612.06439) | 2026.12 | Arxiv | Adapts multimodal diffusion transformers to grounded blockwise text generation |
| [PATTS: Parallel-Aware Test-Time Scaling for Thought-Image Generation in Multimodal Discrete Diffusion LLMs](https://arxiv.org/abs/2611.04948) | 2026.11 | WACV | Thought-image test-time scaling |
| [StreamDLM: Streaming Video Understanding with Diffusion Large Language Model](https://arxiv.org/abs/2611.38688) | 2026.11 | Arxiv | Introduces streaming block-diffusion video understanding with gated responses and context packing |
| [Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion](https://arxiv.org/abs/2611.38834) | 2026.11 | Arxiv | Plans three-state clinical findings and generates constrained CT reports via masking |
| [Look Only When Needed: Certificate-Guided Visual Routing for Efficient Diffusion VLMs](https://arxiv.org/abs/2610.36671) | 2026.10 | Arxiv | Uses certificates to skip unnecessary visual processing during denoising |
| [Multimodal Co-Generation With Continuous Bitstream Diffusion](https://arxiv.org/abs/2610.14349) | 2026.10 | Arxiv | Jointly generates text and images through continuous diffusion over binary codes |
| [Intern Lumina U2: A Multi-Codebook Diffusion Large Language Model for Omni-Visual Understanding and Image Generation](https://arxiv.org/abs/2610.20818) | 2026.10 | Arxiv | Multi-codebook visual tokens |
| [Beyond the Sequentiality Bottleneck: A Hybrid Diffusion-Autoregressive Framework for Efficient Multimodal Reasoning](https://arxiv.org/abs/2610.28584) | 2026.10 | Arxiv | Diffusion planner, AR executor |
| [Trion-1: Unifying Language, Protein Sequence, and Structure with Diffusion Language Models](https://arxiv.org/abs/2610.31215) | 2026.10 | Arxiv | Unifies protein sequence, structure, and language in a diffusion model |
| [Nemotron-Labs-Diffusion-Uni: Elastic Self-Refining Unified Diffusion LLM with Cross-Paradigm On-Policy Distillation](https://arxiv.org/abs/2610.36466) | 2026.10 | ICLR | Uses cross-paradigm distillation to train a self-refining multimodal diffusion model |
| [Full-duplex Spoken Language Modeling with Discrete Diffusion](https://arxiv.org/abs/2610.17780) | 2026.10 | Arxiv | Separates turn-taking from speech-conditioned text denoising in DiffusionGemma |
| [LLaDA-Image: Building Strong Image Generators with Fully Open Training Recipes](https://arxiv.org/abs/2609.03796) | 2026.09 | Arxiv | Pairs a diffusion image generator with a frozen LLaDA understanding module |
| [BiMoGen: Bidirectional Motion-Text Generation via Unified Masked Discrete Diffusion](https://arxiv.org/abs/2609.35407) | 2026.09 | NeurIPS | Jointly denoises motion and text tokens for bidirectional cross-modal generation |
| [GroundAnything: Reconciling Parallel Decoding with Precise Visual Grounding at Flash Speed](https://arxiv.org/abs/2609.39600) | 2026.09 | Arxiv | Uses blockwise denoising to predict precise visual grounding in parallel |
| [Gestalt: Large Multimodal Interplay Model](https://arxiv.org/abs/2610.00576) | 2026.09 | Arxiv | Models interactions across modalities in a unified multimodal generator |
| [Diffusion Drafts, AR Verifies: Accelerating Document OCR with Self-Speculative Decoding](https://arxiv.org/abs/2609.26638) | 2026.09 | Arxiv | Trains an image-conditioned OCR decoder jointly for causal and masked prediction |
| [Narrate to Simulate: Trajectory-Language Diffusion for Multi-Agent Scenes](https://openreview.net/forum?id=mOPRJ6oPfF) | 2026.09 | ICLR | Jointly diffuses multi-agent trajectories, possession states, and event narrations |
| [Bridging Semantic Reasoning and Geometric Refinement with Diffusion Language Models for Multimodal 3D Human Pose](https://openreview.net/forum?id=PfWQktVdYn) | 2026.09 | ICLR | Evaluates textual joint coordinates alongside LLaDA-based continuous pose refinement |
| [Adaptive Curriculum Learning for Multimodal Diffusion Language Models in Biology](https://openreview.net/forum?id=oHy35TjgKe) | 2026.09 | ICLR | Allocates modality-specific corruption and training routes with adaptive curricula |
| [Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?](https://arxiv.org/abs/2608.07006) | 2026.08 | AAAI | Finds indiscriminate visual retrieval can reduce diffusion answer quality |
| [Concurrent Image Understanding and Generation: Self-Correcting Coupled Markov Jump Processes](https://arxiv.org/abs/2607.13188) | 2026.07 | NeurIPS | Couples image and text denoising through confidence-dependent transitions |
| [UAT: Unified Audio-Text Diffusion for Audio Generation, Editing, and Captioning](https://arxiv.org/abs/2606.04939) | 2026.06 | Arxiv | Uses a unified diffusion framework for audio generation, editing, and captioning |
| [Efficient Reinforcement for Visual-Textual Thinking with Discrete Diffusion Model](https://arxiv.org/abs/2606.14792) | 2026.06 | Arxiv | Reinforcement-learns interleaved visual and textual reasoning with discrete diffusion |
| [PerceptionDLM: Parallel Region Perception with Multimodal Diffusion Language Models](https://arxiv.org/abs/2606.19534) | 2026.06 | ICLR | Predicts multiple grounded image regions in parallel with structured attention |
| [LLaDA2.0-Uni: Unifying Multimodal Understanding and Generation](https://arxiv.org/abs/2604.20796) | 2026.04 | Arxiv | Combines block diffusion and quantized visual tokens for multimodal generation |
| [Fast-dVLM: Efficient Block-Diffusion VLM via Direct Conversion from Autoregressive VLM](https://arxiv.org/abs/2604.06832) | 2026.04 | Arxiv | Converts autoregressive vision–language models into cache-compatible block diffusion models |
| [BARD: Bridging AutoRegressive and Diffusion Vision-Language Models via Highly Efficient Progressive Block Merging and Stage-Wise Distillation](https://arxiv.org/abs/2604.16514) | 2026.04 | Arxiv | Adapts autoregressive vision–language models through progressive block merging and staged distillation |
| [Omni-Diffusion: Unified Multimodal Understanding and Generation with Masked Discrete Diffusion](https://arxiv.org/abs/2603.06577) | 2026.03 | ICML | Uses masked discrete diffusion across text, speech, and image modalities |
| [Dynin-Omni: Omnimodal Unified Large Diffusion Language Model](https://arxiv.org/abs/2604.00007) | 2026.03 | ICLR | Uses one masked-token backbone across multiple input and output modalities |
| [LaViDa-R1: Advancing Reasoning for Unified Multimodal Diffusion Language Models](https://arxiv.org/abs/2602.14147) | 2026.02 | ICML | Post-trains a unified multimodal diffusion model for reasoning with reinforcement learning |
| [Analyzing Diffusion and Autoregressive VLMs in Multimodal Embedding Space](https://arxiv.org/abs/2602.06056) | 2026.01 | Arxiv | Compares embedding representations learned by autoregressive and diffusion vision–language models |
| [DIFFA-2: A Practical Diffusion Large Language Model for General Audio Understanding](https://arxiv.org/abs/2601.23161) | 2026.01 | ACL Findings | Adapts a diffusion language backbone for general audio understanding |
| [DiffusionVL: Translating AR Models into Diffusion VL Models](https://arxiv.org/abs/2512.15713) | 2025.12 | Arxiv | Converts autoregressive vision–language models into diffusion vision–language models |
| [SDAR-VL: Stable and Efficient Block-wise Diffusion for Vision-Language Understanding](https://arxiv.org/abs/2512.14068) | 2025.12 | ACL | Scales blockwise discrete diffusion to vision–language understanding |
| [Dream-VL: Open Vision-Language Model with Diffusion Backbone](https://arxiv.org/abs/2512.22615) | 2025.12 | Arxiv | Adapts Dream-7B to visual instruction following and multimodal understanding |
| [MMaDA-Parallel: Thinking-Aware Editing and Generation](https://arxiv.org/pdf/2511.09611) | 2025.11 | ICLR | Jointly denoises text and images for interleaved reasoning and editing |
| [Lumina-DiMOO: Omni Diffusion LLM for Generation](https://arxiv.org/abs/2510.06308) | 2025.10 | Arxiv | Unifies multimodal understanding and generation in an open diffusion model |
| [Diffuse Everything: Multimodal Diffusion on Arbitrary Spaces](https://www.arxiv.org/abs/2506.07903) | 2025.06 | ICML | Couples diffusion processes on different state spaces for multimodal generation |
| [LLaDA-V: Diffusion LLMs with Visual Instruction Tuning](https://arxiv.org/abs/2505.16933) | 2025.05 | Arxiv | Tunes masked LLaDA with visual instructions for multimodal understanding |
| [LaViDa: A Large Diffusion LLM for Multimodal Understanding](https://arxiv.org/abs/2505.16839) | 2025.05 | NeurIPS Spotlight | Adds a vision encoder and jointly tunes diffusion models for multimodal instructions |
| [MMaDA: Multimodal Large Diffusion Language Models](https://arxiv.org/abs/2505.15809) | 2025.05 | NeurIPS | Uses a shared multimodal diffusion model for reasoning and image generation |
| [Dimple: Discrete Diffusion Multimodal LLM with Parallel Decoding](https://arxiv.org/abs/2505.16990) | 2025.05 | EMNLP | Adapts discrete diffusion to multimodal instruction following with parallel decoding |
| [Muddit: Liberating Generation Beyond Text-to-Image](https://arxiv.org/pdf/2505.23606) | 2025.05 | ICLR | Generates text and images in parallel with unified discrete diffusion |
| [Unified Multimodal Discrete Diffusion (UniDisc)](https://arxiv.org/abs/2503.20853) | 2025.03 | Arxiv | Uses discrete diffusion to jointly understand and generate text and images |
| [Dual Diffusion for Unified Image Generation and Understanding](https://arxiv.org/pdf/2501.00289) | 2024.12 | Arxiv | Jointly denoises text and images for generation and multimodal understanding |


### 6.2 Vision-Language-Action (VLA)
> **Scope note**: this section covers VLA models that *use a diffusion/masked-diffusion language model as the backbone* (dVLM-based VLA) **or** apply *discrete diffusion as the action-decoding mechanism* (not continuous diffusion action heads grafted onto an AR VLM). Pure continuous-diffusion-policy VLAs such as DiVLA (Wen et al., 2024), HybridVLA, and ProgressVLA are intentionally excluded because their language model is autoregressive — only the action head is diffusion-based.

**(a) dVLM-backbone VLA** — language backbone itself is a diffusion language model.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Concertina: Embodying Manipulation and Cognition in One Diffusion Vision-Language Model](https://arxiv.org/abs/2611.07513) | 2026.11 | Arxiv | Reuses a diffusion vision–language backbone to reconstruct continuous action trajectories |
| [Dynin-Robotics: Omnimodal Unified Diffusion Vision-Language-Action Model](https://arxiv.org/abs/2609.13053) | 2026.09 | NeurIPS | Predicts visual goals and dynamics alongside language-conditioned robot actions |
| [MMaDA-VLA: Large Diffusion VLA with Unified Multi-Modal Instruction and Generation](https://arxiv.org/abs/2603.25406) | 2026.03 | ACM MM | Unifies multimodal instructions and action generation with native discrete diffusion |
| [Dream-VLA: Open Vision-Language-Action Model with Diffusion Backbone](https://arxiv.org/abs/2512.22615) | 2025.12 | Arxiv | Adapts a Dream-7B diffusion backbone for vision-conditioned robot action generation |
| [LLaDA-VLA: Vision Language Diffusion Action Models](https://arxiv.org/abs/2509.06932) | 2025.09 | Arxiv | Adapts a pretrained diffusion vision–language model to robotic manipulation |
| [dVLA: Diffusion VLA with Multimodal Chain-of-Thought](https://arxiv.org/pdf/2509.25681) | 2025.09 | Arxiv | Uses multimodal chain-of-thought to connect perception, reasoning, and robot control |

**(b) Discrete-diffusion action decoding** — language backbone may still be AR-VLM, but action chunks are decoded via discrete diffusion. Closely tied to dLLM literature for inference techniques.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [SUAVE: Unified Video-Action Models via Masked Diffusion](https://arxiv.org/abs/2610.04009) | 2026.10 | Arxiv | Masked discrete video-action model |
| [UniWALM: Unified World Action Language Model for Embodied Robot Control](https://arxiv.org/abs/2610.28626) | 2026.10 | Arxiv | Text and action co-denoising |
| [Humanoid Loco-Manipulation With Discrete VLA Model](https://arxiv.org/abs/2609.35709) | 2026.09 | Arxiv | Expands the language model vocabulary with discrete humanoid action tokens |
| [TBD-VLA: Temporal Block Diffusion Vision Language Action Model](https://arxiv.org/abs/2606.07895) | 2026.06 | Arxiv | Generates temporal blocks of discrete action tokens with diffusion |
| [BlockVLA: Accelerating Autoregressive VLA via Block Diffusion Finetuning](https://arxiv.org/abs/2605.13382) | 2026.05 | Arxiv | Converts autoregressive policies to parallel denoising over discrete action blocks |
| [E0: Enhancing Generalization and Fine-Grained Control in VLA Models via Tweedie Discrete Diffusion](https://arxiv.org/abs/2511.21542) | 2025.11 | NeurIPS | Generates quantized action tokens through iterative Tweedie discrete denoising |
| [Discrete Diffusion VLA: Action Decoding in VLA Policies](https://arxiv.org/abs/2508.20072) | 2025.08 | ICML | Denoises discretized action chunks within a unified vision–language–action transformer |

### 6.3 Autonomous Driving / World Models
> **Scope note**: works that apply *discrete diffusion / masked-diffusion language modeling* to driving trajectories, action codebooks, or tokenized world states. Continuous trajectory-diffusion planners (e.g., classical Diffusion Policy applied to driving) are out of scope.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model](https://arxiv.org/abs/2611.15238) | 2026.11 | Arxiv | Masked diffusion driving |
| [Towards Data-Efficient, Real-Time World Models](https://arxiv.org/abs/2611.22497) | 2026.11 | Arxiv | Discrete gameplay world model |
| [WAM-Diff2: Hierarchical AR-to-Diffusion Distillation for Highly Efficient Autonomous Driving VLA](https://arxiv.org/abs/2608.01035) | 2026.08 | Arxiv | Distills autoregressive driving capabilities into a discrete diffusion action model |
| [Fast-dDrive: Efficient Block-Diffusion VLM for Autonomous Driving](https://arxiv.org/abs/2605.23163) | 2026.05 | Arxiv | Denoises semantic blocks bidirectionally and uses speculative scaffolds for driving |
| [Efficient and Explainable End-to-End Autonomous Driving via Masked Vision-Language-Action Diffusion](https://arxiv.org/abs/2602.20577) | 2026.02 | Arxiv | Generates driving trajectories from an action codebook through masked diffusion |
| [ReflectDrive: Discrete Diffusion for Reflective Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2509.20109) | 2025.09 | ICLR | Revises discretized driving trajectories through a reflection-conditioned diffusion model |
| [Copilot4D: Learning Unsupervised World Models for Autonomous Driving via Discrete Diffusion](https://arxiv.org/abs/2311.01017) | 2023.11 | ICLR | Tokenizes point-cloud observations and predicts their future with discrete diffusion |

---

## 7. Agentic & Tool-Use dLLMs
> **New section** — emerging line: how dLLMs behave as agents (planning, multi-turn, tool calling). Critical for connecting dLLMs to robotics and physical-AI agent stacks.

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [SKETCH-AND-ACT: Rethinking Planning for Diffusion Language Agents](https://arxiv.org/abs/2612.21593) | 2026.12 | Arxiv | Binds shared plan variables using execution observations in embodied environments |
| [Safe Tool Calls under Hidden Facts and Uncertain Intent](https://arxiv.org/abs/2612.06620) | 2026.12 | Arxiv | Constrains tool-call decoding to actions safe under unresolved facts |
| [Plan-and-Patch: Diffusion Language Models for Agentic Planning](https://arxiv.org/abs/2610.10786) | 2026.10 | NeurIPS Workshop | Agentic plan repair |
| [Masked Diffusion Language Agents for Tool-Integrated Chemical Reasoning](https://arxiv.org/abs/2610.13330) | 2026.10 | NeurIPS | Tool-integrated chemical reasoning |
| [Only What You've Signed up For: Secure Workflows with Constrained Diffusion Agents](https://arxiv.org/abs/2610.15177) | 2026.10 | Arxiv | Enforces task-specific security policies within diffusion agent denoising |
| [DiffuPlan: Editable Planning State for Diffusion Language Model Agents](https://arxiv.org/abs/2610.24717) | 2026.10 | Arxiv | Maintains an editable search plan and reconstructs steps affected by evidence |
| [DiffResearch: Accelerating Deep Research with Diffusion Language Models](https://arxiv.org/abs/2610.28909) | 2026.10 | EMNLP Industry | Uses diffusion models throughout a multi-agent deep research workflow |
| [Hidden Messages Between Diffusion Language Model Agents: Causal Evidence for Latent Communication](https://arxiv.org/abs/2610.28905) | 2026.10 | NeurIPS Workshop | Tests causal transfer of latent messages between independent diffusion agents |
| [Metacognitive Decoding: Efficient Inference for Diffusion Language Agents](https://arxiv.org/abs/2610.37642) | 2026.10 | Arxiv | Adapts denoising compute to response and environment needs in agent loops |
| [LLaDA-UI: Bringing Block-wise Diffusion to Vision-Language GUI Agents](https://arxiv.org/abs/2609.13287) | 2026.09 | Arxiv | Builds a sparse block diffusion vision–language agent for GUI control |
| [Does This Action Still Explain the Task? Reverse Scoring for Diffusion Language Model Agents](https://arxiv.org/abs/2609.38536) | 2026.09 | Arxiv | Reverse-scores proposed agent actions against the original task |
| [Continuous Interaction Diffusion: A Diffusion-Native Runtime for Asynchronous Tool-Augmented Reasoning](https://arxiv.org/abs/2608.10438) | 2026.08 | Arxiv | Proposes asynchronous tool calls within an iterative denoising runtime |
| [Masked Diffusion Language Models are Strong and Steerable Text-Based World Models for Agentic RL](https://arxiv.org/abs/2607.16204) | 2026.05 | NeurIPS | Uses steerable text diffusion world models to train agents via reinforcement learning |
| [DLLM Agent: See Farther, Run Faster](https://arxiv.org/abs/2602.07451) | 2026.02 | Arxiv | Benchmarks diffusion and autoregressive backbones in a matched agent workflow |
| [The Bitter Lesson of Diffusion Language Models for Agentic Workflows: A Comprehensive Reality Check](https://arxiv.org/abs/2601.12979) | 2026.01 | ACL | Benchmarks diffusion models on embodied planning and tool-calling agent tasks |
| [Agents of Diffusion: Enhancing Diffusion Language Models with Multi-Agent Reinforcement Learning for Structured Data Generation](https://arxiv.org/abs/2601.07152) | 2026.01 | AAMAS | Coordinates diffusion and autoregressive agents for structured data generation |

---

## 8. Theory, Guidance & Applications

### 8.1 Theory & Analysis
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [A Shared Causal Interface for Variable Binding Across Language Model Architectures](https://arxiv.org/abs/2612.32943) | 2026.12 | Arxiv | Tests shared causal variable-binding interfaces across autoregressive and masked diffusion models |
| [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041) | 2026.12 | Arxiv | Diagnoses batch-dependent decoding changes from stopping and expert computation |
| [Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair](https://arxiv.org/abs/2612.28808) | 2026.12 | ICLR | Measures how correlated local repair trajectories limit distinct answer coverage |
| [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | 2026.12 | Arxiv | Tests auxiliary graph supervision against shortcut learning in small DLMs |
| [When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE](https://arxiv.org/abs/2612.19754) | 2026.12 | Arxiv | Diagnoses serving bottlenecks and verifier limits in hybrid block-diffusion MoE models |
| [From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2612.14222) | 2026.12 | Arxiv | Separates prediction and selection errors to explain model-scheduler interactions |
| [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | 2026.12 | Arxiv | Diagnoses cross-block reversal failures and introduces training views with folded context |
| [Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds](https://arxiv.org/abs/2612.09773) | 2026.12 | AAAI | Bounds parallel denoising rounds using dependency depth and cut capacity |
| [The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX](https://arxiv.org/abs/2612.08794) | 2026.12 | Arxiv | Measures canvas-dependent termination bias before denoising and under tail-length interventions |
| [Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models](https://arxiv.org/abs/2612.07723) | 2026.12 | NeurIPS Workshop | Separates masking-rate, token-weight variance, and signal effects with matched controls |
| [Coordination or Conditioning? What Parallel Decoding Loses in Diffusion Language Models](https://arxiv.org/abs/2612.06600) | 2026.12 | Arxiv | Decomposes parallel decoding loss into coordination and conditioning gaps |
| [STORK: STeps Or Reduced-precision Kernels?](https://arxiv.org/abs/2612.02199) | 2026.12 | Arxiv | Analyzes schedule sensitivity under approximate denoisers and reduced-precision sampling |
| [Beyond Autoregression: Diffusion Language Model is All Analog In-Memory Computing Need](https://arxiv.org/abs/2611.32223) | 2026.11 | Arxiv | Measures diffusion robustness to weight noise in analog in-memory computing |
| [Masked diffusion as random sequential adsorption: an exactly solvable model for parallel decoding](https://arxiv.org/abs/2611.07845) | 2026.11 | Arxiv | Statistical mechanics of decoding |
| [Schedule-Calibrated Commitment Order in Blockwise Masked Diffusion Language Models](https://arxiv.org/abs/2611.15234) | 2026.11 | Arxiv | Commitment order analysis |
| [Fast at the Frontier, Wrong at the Fallback: A Commit-Level Analysis of Threshold Decoding in Diffusion Language Models](https://arxiv.org/abs/2611.20693) | 2026.11 | Arxiv | Commit-level error analysis |
| [The Price of Not Planning: Parallel Sampling Depth Peaks at the Reconstruction Threshold](https://arxiv.org/abs/2611.21285) | 2026.11 | Arxiv | Parallel decoding depth bounds |
| [Auditing Post-Training Unlearning in Diffusion Language Models using Sparse Autoencoders](https://arxiv.org/abs/2611.27652) | 2026.11 | NeurIPS Workshop | Audits unlearning through sparse autoencoder features across denoising stages |
| [Open CDLM: A Benchmark and Library for Continuous Diffusion Language Models](https://arxiv.org/abs/2611.27536) | 2026.11 | Arxiv | Provides a library and sample-distribution benchmark for continuous diffusion text generation |
| [Interaction Retention and Output-Likelihood Training in Parallel Sampling](https://arxiv.org/abs/2611.28858) | 2026.11 | Arxiv | Parallel sampling interactions |
| [The Answer Is Not the State: Trajectory-Level Corrigibility in Diffusion Language Models](https://arxiv.org/abs/2611.29937) | 2026.11 | ICLR | Finds earlier rationales can restore outdated answers after new evidence |
| [How Much Dependency Can a Marginal Rule See? Total Correlation in Diffusion LM Parallel Decoding](https://arxiv.org/abs/2611.31990) | 2026.11 | NeurIPS Workshop | Quantifies dependencies lost by parallel marginal sampling using conditional total correlation |
| [The Activity Geometry of Discrete Generative Sampling](https://arxiv.org/abs/2611.32380) | 2026.11 | ICLR | Sampler coupling geometry |
| [Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2611.33823) | 2026.11 | Arxiv | Tests when dependency-aware scheduling improves parallel decoding accuracy |
| [A Minimal Masked Diffusion Language Model as an Associative Memory](https://arxiv.org/abs/2611.36479) | 2026.11 | Arxiv | Models a minimal masked denoiser as a tractable associative memory |
| [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://arxiv.org/abs/2611.36705) | 2026.11 | EACL | Benchmarks judge accuracy, latency, and bias across model paradigms |
| [Transferable Structural Priors in Continuous Diffusion Language Models](https://aclanthology.org/2026.aacl-short.54/) | 2026.11 | AACL | Diagnoses structured generation errors and traces transferable long-range attention |
| [Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models](https://arxiv.org/abs/2611.39463) | 2026.11 | Arxiv | Separates sampler-induced distribution drift from learning error in self-distillation |
| [Logical Equivariance in Diffusion Language Models](https://arxiv.org/abs/2611.39068) | 2026.11 | Arxiv | Measures logical equivariance across equivalent formulations in diffusion language reasoning |
| [Two Clocks in Diffusion MLLMs: When Answers Stabilize Before Rationales Unfold](https://arxiv.org/abs/2610.00953) | 2026.10 | Arxiv | Multimodal commitment analysis |
| [Temporally-Resolved Token Attribution Reveals the Generation Dynamics of Diffusion Language Models](https://arxiv.org/abs/2610.01177) | 2026.10 | Arxiv | Attributes token predictions to states across layers and denoising timesteps |
| [SOL: Measuring Gaps between Text Distributions by Double Sliced Wasserstein Metrics](https://arxiv.org/abs/2610.06513) | 2026.10 | ICLR | Measures distance between text distributions with double sliced Wasserstein metrics |
| [Uniform Discrete Diffusion Models are Minimax Optimal for Estimating Distributions with Small Effective Support Size](https://arxiv.org/abs/2610.07655) | 2026.10 | ICLR | Uniform-diffusion minimax theory |
| [Disentangling Paradigm, Identifier, and Decoding in Generative Retrieval](https://arxiv.org/abs/2610.08716) | 2026.10 | Arxiv | Controlled retrieval comparison |
| [The Lattice of Transition Laws](https://arxiv.org/abs/2610.11216) | 2026.10 | ICLR | Organizes diffusion and autoregression within a lattice of transition laws |
| [Randomization Beyond Deterministic Adaptivity in Parallel Sampling](https://arxiv.org/abs/2610.03335) | 2026.10 | Arxiv | Randomized reveal schedules |
| [Transformer-Based Masked Diffusion Models Provably Learn Distributions with Latent Structure](https://arxiv.org/abs/2610.12544) | 2026.10 | ICLR | Proves learning guarantees for transformer denoisers on distributions with latent structure |
| [Can Language Models Learn While They Think? Testing Gradient Adaptation Across Architectures](https://arxiv.org/abs/2610.33025) | 2026.10 | Arxiv | Test-time adaptation analysis |
| [Rate-Resolved Text Evaluation with Masked Diffusion Language Models](https://arxiv.org/abs/2610.15667) | 2026.10 | Arxiv | Varies the masking rate to diagnose text evaluation behavior |
| [Label Collapse in Diffusion Language Model In-Context Learning](https://arxiv.org/abs/2610.16839) | 2026.10 | ICLR | In-context label collapse |
| [Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.17590) | 2026.10 | Arxiv | Pretraining scaling laws |
| [Energy Consumption Analysis of Discrete Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.19855) | 2026.10 | GreenSys Workshop | Compares token-level energy costs for discrete diffusion and autoregressive inference |
| [Diffusion Language Models as Open Quantum Systems](https://arxiv.org/abs/2610.21672) | 2026.10 | Arxiv | Represents discrete language diffusion dynamics using an open quantum system framework |
| [Score Mismatch and Set-Constrained Sampling in Zero-Shot Conditional Discrete Diffusion](https://arxiv.org/abs/2610.21061) | 2026.10 | Arxiv | Analyzes conditional score mismatch and derives set-constrained sampling through clamping |
| [Who Gets Unmasked? Sampler-Induced Bias in Diffusion Language Models](https://arxiv.org/abs/2610.24795) | 2026.10 | Arxiv | Shows that the token commitment order can alter generated demographic representation |
| [Diffusion Language Models Change Speed Across Tasks and Languages](https://arxiv.org/abs/2610.25835) | 2026.10 | Arxiv | Cross-language speed analysis |
| [Beyond Model Weights: Sampling-Dependent Fairness in Diffusion Language Models](https://arxiv.org/abs/2610.27584) | 2026.10 | Arxiv | Measures how sampler settings change diffusion model fairness rankings |
| [Factual Access States in Diffusion Language Models: From Mechanism to Knowledge Editing and Retrieval](https://arxiv.org/abs/2610.27580) | 2026.10 | ICLR | Traces factual recall to early interactions between entity and relation representations |
| [A Diagnostic Study of Faithfulness in Diffusion Language Models for Table-to-Text Generation](https://arxiv.org/abs/2610.29602) | 2026.10 | Arxiv | Diagnoses table-to-text errors against highlighted source cells |
| [Harmful Responses Are Jailbreak Templates: Transferring Autoregressive Jailbreaks to Diffusion Language Models](https://arxiv.org/abs/2610.31331) | 2026.10 | Arxiv | Evaluates how adversarial prompts transfer between autoregressive and masked diffusion models |
| [Speculative Diffusion is a Tale of Two Tradeoffs](https://arxiv.org/abs/2610.31819) | 2026.10 | Arxiv | Drafting and acceptance trade-offs |
| [What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models](https://arxiv.org/abs/2610.31576) | 2026.10 | Arxiv | Unmasking policy analysis |
| [From Denoising Dynamics to Endpoint Uncertainty in Diffusion Language Models](https://arxiv.org/abs/2610.35425) | 2026.10 | Arxiv | Links early trajectory concentration to lower uncertainty across final answers |
| [End-to-End Guarantees for Masked Diffusion Models under Conditional Mixing](https://arxiv.org/abs/2610.39444) | 2026.10 | NeurIPS Workshop | Conditional mixing guarantees |
| [The Generative Gap Between Speculative Drafter and Continuous Diffusion Language Model](https://arxiv.org/abs/2610.40847) | 2026.10 | Arxiv | Drafter generation analysis |
| [When i.i.d. Factorization Breaks Language: The Structural Failure of Discrete Diffusion Language Models](https://aclanthology.org/2026.emnlp-main.193/) | 2026.10 | EMNLP | Explains how independent corruption and sampling conflict with language dependencies |
| [Reliability Challenges in Diffusion Vision-Language Models](https://arxiv.org/abs/2609.01318) | 2026.09 | EMNLP | Benchmarks visual hallucination and bias across diffusion vision–language models |
| [Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference](https://arxiv.org/abs/2609.15504) | 2026.09 | Arxiv | Tests speculative decoding losslessness under finite-precision inference |
| [What does FFN compression change downstream? Same-state causal restoration in diffusion language models](https://arxiv.org/abs/2609.31685) | 2026.09 | Arxiv | Restores uncompressed feed-forward layers on matched states to isolate trajectory effects |
| [Parallelism, critical windows, and separations among diffusion language models](https://arxiv.org/abs/2609.20539) | 2026.09 | ICLR | Derives parallelism limits and critical windows for discrete diffusion generation |
| [Limits of Confidence in Diffusion](https://arxiv.org/abs/2609.20581) | 2026.09 | Arxiv | Derives conditional independence requirements for confidence-based parallel token updates |
| [Schedule optimization for tau-leaping in masked discrete diffusion](https://arxiv.org/abs/2609.21960) | 2026.09 | Arxiv | Optimizes tau-leaping schedules to reduce factorization error at fixed cost |
| [Optimizers for Diffusion Models: A Controlled Benchmark](https://arxiv.org/abs/2609.23055) | 2026.09 | Arxiv | Compares optimizers under controlled conditions across four diffusion formulations |
| [Why Jailbreaks Succeed in Diffusion Language Models: An Energy Landscape Analysis](https://arxiv.org/abs/2609.30841) | 2026.09 | NeurIPS | Interprets masked diffusion safety failures through the denoising energy landscape |
| [Does Uniform Discrete Diffusion Need Time?](https://arxiv.org/abs/2609.30977) | 2026.09 | Arxiv | Tests whether uniform discrete diffusion requires explicit time conditioning |
| [The Detectability Gap: Hidden Heterogeneity in Hallucination Detection Across Language Models](https://arxiv.org/abs/2609.35860) | 2026.09 | NeurIPS Workshop | Analyzes which hallucinations sampling-based consistency detectors can identify |
| [Unmask the State: When Does State Adaptation Matter for Masked Diffusion Language Models](https://arxiv.org/abs/2609.33355) | 2026.09 | Arxiv | Tests when denoising states favor adapting the decoding strategy |
| [Simple Diffusion Language Models Are More Effective Few-Step Generators Than Reported](https://arxiv.org/abs/2609.33947) | 2026.09 | Arxiv | Finds better sampler configurations close much of the few-step quality gap |
| [Before the Token Commits: Trajectory-Level Benchmarking of Visual Hallucinations in Diffusion VLMs](https://arxiv.org/abs/2609.34772) | 2026.09 | Arxiv | Benchmarks visual hallucinations across intermediate vision–language denoising states |
| [Why Deterministic PRM Guidance Underperforms in Discrete Diffusion Reasoning](https://arxiv.org/abs/2609.35472) | 2026.09 | NeurIPS | Compares deterministic process-reward guidance with alternatives at matched compute |
| [A Heckler in the Hidden State: Correctness Signals in Diffusion Language Models](https://arxiv.org/abs/2609.36783) | 2026.09 | Arxiv | Probes whether hidden states encode code correctness during denoising |
| [How Should Diffusion Language Models Edit Code?](https://arxiv.org/abs/2609.38257) | 2026.09 | Arxiv | Compares four masked diffusion editing interfaces on code revision |
| [Revision Provably Reduces Sequential Computation in Diffusion Language Models](https://arxiv.org/abs/2612.19053) | 2026.09 | ICLR | Proves that token revision asymptotically reduces sequential diffusion decoding rounds |
| [Soft Confidence Order in Masked Diffusion: Quality–Diversity Trade-offs Across Models](https://openreview.net/forum?id=GAcUNDlz0s) | 2026.09 | ICLR | Isolates confidence-weighted token selection and measures quality-diversity trade-offs |
| [Causal Inductive Biases for In-Context Learning in Diffusion Language Models](https://openreview.net/forum?id=YpfP25KOnB) | 2026.09 | ICLR | Tests positional corruption biases for in-context learning in diffusion transformers |
| [Unmasking Nondeterminism in Masked Diffusion Language Models](https://openreview.net/forum?id=dpHxvmkB39) | 2026.09 | ICLR | Traces transient decoding forks caused by position-selection nondeterminism |
| [Diagnosing Inefficient Training of Diffusion Language Models](https://openreview.net/forum?id=DZzSJxqJKA) | 2026.09 | ICLR | Attributes the diffusion training efficiency gap to learned feature conditioning |
| ["Benign-Shifted Compliance": A Mechanistic Insight into Safety Behaviors of Diffusion Language Models under Adversarial Prefixes](https://openreview.net/forum?id=Uu1fbKxEAb) | 2026.09 | ICLR | Analyzes benign-shifted compliance and early refusal representations under adversarial prefixes |
| [Reveal Policies in Diffusion Language Models](https://openreview.net/forum?id=bSBPmfUHt1) | 2026.09 | ICLR | Characterizes reachable answer distributions under causal token-reveal policies |
| [Parallel Unmasking under Unknown Dependence: Exact Minimax Batching](https://openreview.net/forum?id=0mS7hxLdqQ) | 2026.09 | ICLR | Characterizes minimax unmasking batch sizes under unknown token dependencies |
| [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://openreview.net/forum?id=EhvRgyoKgC) | 2026.09 | ICLR | Studies ambiguity and knowledge uncertainty using denoising-trajectory distributions |
| [Broadcast, Reinforce, Repeat: Attention Dynamics Behind Repetition Collapse in Diffusion Language Model Forecasting](https://openreview.net/forum?id=lHBkoPg6K4) | 2026.09 | ICLR | Analyzes attention-driven repetition collapse in LLaDA and Dream forecasts |
| [ARA: Asynchronous Restoration Attribution for Attention Heads in Diffusion Language Models](https://openreview.net/forum?id=faABsoUN7r) | 2026.09 | ICLR | Attributes attention-head importance along asynchronous context restoration paths |
| [DUEL: Exact Likelihood for Masked Diffusion Reveals Improved Pre-Training Scaling Laws](https://openreview.net/forum?id=hkyBDlvrLe) | 2026.09 | ICLR | Computes exact deterministic-sampler likelihoods to reassess diffusion pretraining scaling |
| [One Trajectory Can Be Enough with Wise Step Selection for Semantic Uncertainty Quantification in Large Language Diffusion Models](https://openreview.net/forum?id=eFuG7pSeey) | 2026.09 | ICLR | Selects denoising steps that approximate independent generations for semantic uncertainty |
| [Ceiling-Clipped Acceptance Histograms Indicate Stranded Speed-up in Block-Diffusion Speculative Decoding](https://arxiv.org/abs/2608.30427) | 2026.08 | TMLR | Diagnoses unused speedup from acceptance histograms clipped at draft length |
| [Answer First, Reason Later: When Commitment Order Costs Accuracy in Diffusion Language Models](https://arxiv.org/abs/2608.05687) | 2026.08 | Arxiv | Tests when committing answers before reasoning reduces accuracy |
| [Lost in Interpolation: Why Predictive Feedback Fails in Diffusion Language Models](https://arxiv.org/abs/2608.06529) | 2026.08 | Arxiv | Replaces linear predictive feedback with spherical aggregation of candidate embeddings |
| [Scaling Inherently Interpretable Language Models](https://arxiv.org/abs/2608.07594) | 2026.08 | Arxiv | Studies how inherent interpretability scales in language models |
| [Unsure but Certain: Uncovering the Representation-Confidence Gap in Diffusion Language Models](https://arxiv.org/abs/2608.08791) | 2026.08 | Arxiv | Probes reliability signals hidden from diffusion models' final token confidence |
| [Minimax Optimality of Score-Entropy Discrete Diffusion](https://arxiv.org/abs/2608.20635) | 2026.08 | Arxiv | Derives minimax optimality results for masking and uniform discrete diffusion |
| [Conditional Total Correlation and the Serial Depth of Adaptive Parallel Sampling](https://arxiv.org/abs/2608.25505) | 2026.08 | Arxiv | Uses conditional total correlation to bound adaptive parallel decoding rounds |
| [Separating quantum circuits from classical LLMs](https://arxiv.org/abs/2608.03962) | 2026.08 | ICLR | Proves complexity separations for quantum circuits and classical language models |
| [Beyond Parallel Blindness: Information Floors and Model Gaps in Block Drafting](https://arxiv.org/abs/2608.27339) | 2026.08 | Arxiv | Separates missing path information from model errors in block drafting |
| [LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models](https://arxiv.org/abs/2608.03457) | 2026.08 | ICLR | Measures how compute allocation and expert-pool design scale in MoE diffusion |
| [Ermine: Neural Differential Scaling Laws for Diffusion Language Models](https://openreview.net/forum?id=xowZZM2XqB) | 2026.08 | ICLR | Derives timestep-dependent capacity and data scaling laws for diffusion LMs |
| [Where Quality Breaks in Compressed Short-Text Generation: Staged Bottleneck Localization](https://arxiv.org/abs/2607.24176) | 2026.07 | FRUCT | Separates compression and generation errors in a controlled short-text pipeline; [project](https://aogavrilov.com/publications/where-quality-breaks/) |
| [Low Perplexity is Repetition: A One-Dimensional Self-Conditioning Attractor in Continuous Diffusion LMs](https://arxiv.org/abs/2607.00588) | 2026.07 | Arxiv | Links repetitive continuous diffusion outputs to a self-conditioning attractor |
| [Subliminal Clocks: Latent Time Modelling in Diffusion Language Models](https://arxiv.org/abs/2607.01774) | 2026.07 | EMNLP | Probes representations of denoising time in diffusion model residual streams |
| [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](https://arxiv.org/abs/2607.12422) | 2026.07 | Arxiv | Finds high prefix acceptance insufficient for adapter-based speculative speedups |
| [Induction in Both Directions: A Mechanistic Analysis of In-Context Learning in Masked Diffusion Language Models](https://arxiv.org/abs/2607.15893) | 2026.07 | Arxiv | Identifies bidirectional induction mechanisms in masked diffusion in-context learning |
| [Beyond the Bidirectional Promise: Re-evaluating the Robustness of Diffusion Language Models](https://arxiv.org/abs/2607.27386) | 2026.07 | Arxiv | Evaluates masked diffusion robustness across different adversarial settings |
| [Faster but Different: Diagnosing and Controlling Content Drift in Accelerated Multimodal Diffusion Language Models](https://arxiv.org/abs/2607.29079) | 2026.07 | Arxiv | Measures output content drift under caching and accelerated multimodal decoding |
| [What Does a Discrete Diffusion Model Learn?](https://arxiv.org/abs/2607.05381) | 2026.07 | NeurIPS Workshop | Relates denoisers, bridge distributions, and scores through the reverse process |
| [Continuous Language Diffusion as a Decoder-Interface Problem](https://arxiv.org/abs/2606.08810) | 2026.06 | Arxiv | Tests whether simple readouts recover lexical decisions from diffusion latents |
| [Neither Parallel Nor Sequential: How DiffusionGemma Actually Commits Tokens](https://arxiv.org/abs/2606.14620) | 2026.06 | Arxiv | Measures a partial left-to-right commitment bias in DiffusionGemma |
| [Diffusion Language Models: An Experimental Analysis](https://arxiv.org/abs/2606.19475) | 2026.06 | Arxiv | Benchmarks sensitivity to generation-time design choices in diffusion language models |
| [Understanding Parallel Samplers in Masked Diffusion via Random Walks on Graphs](https://arxiv.org/abs/2606.22976) | 2026.06 | NeurIPS Workshop | Uses graph random walks to analyze dependencies in parallel sampling |
| [When Top-1 Fails: Calibrating LoRA Monitors for Masked Diffusion LMs](https://arxiv.org/abs/2606.24119) | 2026.06 | Arxiv | Tests calibration of confidence monitors during parameter-efficient masked diffusion tuning |
| [Understanding Evaluation Illusion in Diffusion Large Language Models](https://arxiv.org/abs/2606.29228) | 2026.06 | Arxiv | Measures how prompt templates and compute budgets affect diffusion evaluations |
| [CaRE Compute-aware Remasking Evaluation Protocol for Masked Diffusion Language Models](https://arxiv.org/abs/2607.24763) | 2026.06 | Arxiv | Standardizes remasking evaluations by actual model evaluations and multiple metrics |
| [Understanding and Accelerating the Training of Masked Diffusion Language Models](https://arxiv.org/abs/2605.13026) | 2026.05 | Arxiv | Uses local token dependencies to motivate bell-shaped timestep sampling |
| [Uncertainty Quantification for Large Language Diffusion Models](https://arxiv.org/abs/2605.14570) | 2026.05 | NeurIPS | Derives zero-shot uncertainty signals from iterative denoising for hallucination detection |
| [Why Gaussian Diffusion Models Fail on Discrete Data?](https://arxiv.org/abs/2604.02028) | 2026.04 | COLM | Analyzes Gaussian diffusion sampling failures on distributions over discrete points |
| [Generative Frontiers: Why Evaluation Matters for Diffusion Language Models](https://arxiv.org/abs/2604.02718) | 2026.04 | Arxiv | Connects generative perplexity and entropy to reference-distribution divergence |
| [Lost in Diffusion: Uncovering Hallucination Patterns and Failure Modes in Diffusion Large Language Models](https://arxiv.org/abs/2604.10556) | 2026.04 | ACL Findings | Compares hallucination patterns in diffusion and autoregressive language models |
| [Early Decisions Matter: Proximity Bias and Initial Trajectory Shaping in Non-Autoregressive Diffusion Language Models](https://arxiv.org/abs/2604.10567) | 2026.04 | ICML | Measures how early denoising decisions bias nearby token predictions |
| [Measuring Temporal Linguistic Emergence in Diffusion Language Models](https://arxiv.org/abs/2604.23235) | 2026.04 | Arxiv | Probes when linguistic features become decodable during masked diffusion |
| [Language Diffusion Models are Associative Memories Capable of Retrieving Unseen Data](https://arxiv.org/abs/2604.26841) | 2026.04 | EMNLP | Characterizes language diffusion as associative memory that can retrieve unseen data |
| [TrustDLM: Benchmarking Trustworthiness in Diffusion Language Models](https://arxiv.org/abs/2606.00023) | 2026.04 | EMNLP | Benchmarks safety, privacy, and fairness across diffusion decoding settings |
| [Efficient Self-Evaluation for Diffusion Language Models via Sequence Regeneration](https://arxiv.org/abs/2603.02760) | 2026.03 | ACL | Estimates sequence likelihood and uncertainty from token regeneration probabilities |
| [Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](https://arxiv.org/abs/2603.22248) | 2026.03 | NeurIPS | Proves efficiency guarantees for entropy-based parallel token unmasking |
| [Characterizing Memorization in Diffusion Language Models: Generalized Extraction and Sampling Effects](https://arxiv.org/abs/2603.02333) | 2026.03 | NeurIPS | Characterizes how sampling choices affect memorization in diffusion language models |
| [Skip to the Good Part: Representation Structure & Inference-Time Layer Skipping in Diffusion vs. Autoregressive LLMs](https://arxiv.org/abs/2603.07475) | 2026.03 | Arxiv | Measures representation redundancy and tests skipping early denoiser layers |
| [Autoregressive vs. Masked Diffusion Language Models: A Controlled Comparison](https://arxiv.org/abs/2603.22075) | 2026.03 | Arxiv | Compares autoregressive and masked diffusion language models under controlled settings |
| [Adaptation to Intrinsic Dependence in Diffusion Language Models](https://arxiv.org/abs/2602.20126) | 2026.02 | Arxiv | Analyzes unmasking schedules that adapt to unknown token dependence |
| [Why Diffusion Language Models Struggle with Truly Parallel (Non-Autoregressive) Decoding?](https://arxiv.org/abs/2602.23225) | 2026.02 | Arxiv | Diagnoses autoregressive bias in supervision and tests parallel alternatives |
| [Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models](https://arxiv.org/abs/2601.14758) | 2026.01 | EMNLP | Measures how masked diffusion post-training reorganizes computation on globally constrained tasks |
| [On the Role of Discreteness in Diffusion LLMs](https://arxiv.org/abs/2512.22630v1) | 2025.12 | Arxiv | Separates diffusion mechanics from language-specific modeling requirements |
| [Diffusion Language Models are Super Data Learners](https://arxiv.org/abs/2511.03276) | 2025.11 | Arxiv | Compares diffusion and autoregressive learning as unique training data decreases |
| [What Makes Diffusion Language Models Super Data Learners?](https://arxiv.org/pdf/2510.04071) | 2025.10 | Arxiv | Investigates why diffusion models learn efficiently from limited training data |
| [Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models](https://arxiv.org/abs/2510.04146v1) | 2025.10 | Arxiv | Profiles where diffusion and autoregressive inference differ in throughput |
| [ParallelBench: Understanding the Trade-offs of Parallel Decoding in Diffusion LLMs](https://arxiv.org/abs/2510.04767) | 2025.10 | ICLR | Benchmarks parallel decoding across tasks with different token dependencies |
| [Why mask diffusion does not work](https://arxiv.org/pdf/2510.03289) | 2025.09 | Arxiv | Analyzes the tension between parallel generation and bidirectional context |
| [Beyond Autoregression: Empirical Study for Code Generation](https://arxiv.org/abs/2509.11252) | 2025.09 | ACM TOSEM | Benchmarks nine diffusion language models on four code-generation suites |
| [Quantization Meets dLLMs: Post-training Quantization Study](https://arxiv.org/pdf/2508.14896) | 2025.08 | Machine Intelligence Research | Benchmarks post-training quantization methods and bit widths for diffusion models |
| [Empirical Analysis of Decoding Biases in Masked Diffusion Models](https://arxiv.org/abs/2508.13021) | 2025.08 | ACL | Calibrates diffusion unmasking to compensate for empirical decoding biases |
| [Time Is a Feature: Exploiting Temporal Dynamics in dLLMs](https://arxiv.org/pdf/2508.09138v1) | 2025.08 | ICLR | Aggregates predictions across timesteps to exploit denoising consistency |
| [Diffusion LLMs Know the Answer Before Decoding](https://arxiv.org/abs/2508.19982) | 2025.08 | ICLR | Uses early semantic predictions to commit answers before full decoding |
| [Your Absorbing Discrete Diffusion Secretly Models the Bayesian Posterior](https://arxiv.org/pdf/2507.07586) | 2025.07 | Arxiv | Interprets absorbing diffusion as posterior inference and ensembles denoising passes |
| [The Diffusion Duality](https://arxiv.org/abs/2506.10892) | 2025.06 | ICML | Derives a continuous–discrete duality and applies it to training and distillation |
| [Unifying Continuous and Discrete Text Diffusion with Non-simultaneous Diffusion Processes](https://arxiv.org/abs/2505.22165v1) | 2025.05 | ACL | Links continuous and discrete text diffusion through nonsimultaneous token processes |
| [Generalized Interpolating Discrete Diffusion (GIDD)](https://arxiv.org/abs/2503.04482) | 2025.03 | ICML | Generalizes discrete diffusion through interpolated noising and a new likelihood bound |
| [Understanding the Quality-Diversity Trade-off in Diffusion Language Models](https://arxiv.org/abs/2503.10683v1) | 2025.03 | ICML | Compares guidance and stochastic clamping for controlling quality and diversity |
| [Theoretical Benefit and Limitation of Diffusion Language Model](https://arxiv.org/abs/2502.09622) | 2025.02 | NeurIPS | Analyzes masked diffusion under token- and sequence-level error metrics |
| [Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling](https://arxiv.org/abs/2409.02908) | 2024.09 | ICLR | Derives equivalent first-hitting sampling and diagnoses categorical sampling artifacts |
| [TEncDM: Understanding the Properties of the Diffusion Model in the Space of Language Model Encodings](https://arxiv.org/abs/2402.19097) | 2024.02 | AAAI | Denoises pretrained language model encodings for text generation |
| [Can Diffusion Model Achieve Better Performance in Text Generation? Bridging the Gap between Training and Inference!](https://arxiv.org/abs/2305.04465) | 2023.05 | ACL Findings | Uses distance penalties and adaptive sampling to bridge training and inference |

### 8.2 Guidance & Downstream Applications
| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](https://arxiv.org/abs/2612.28745) | 2026.12 | Arxiv | Monitors masked and completed hidden states with two safety probes |
| [Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness](https://arxiv.org/abs/2612.28946) | 2026.12 | Arxiv | Detects hallucination from sparse commitments and late masked-token entropy |
| [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | 2026.12 | Arxiv | Cascades masked code repair with test-gated edits and full rewrites |
| [Towards Membership Inference on the Pretraining Data of Diffusion Language Models](https://arxiv.org/abs/2612.16080) | 2026.12 | AAAI | Detects pretraining membership from spatiotemporal diffusion token preferences |
| [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](https://arxiv.org/abs/2612.13589) | 2026.12 | Arxiv | Uses late-stage factual evidence to guide search over alternative denoising trajectories |
| [Where, When, and How to Steer Diffusion Language Models](https://arxiv.org/abs/2612.11158) | 2026.12 | Arxiv | Compares token regions, denoising steps, and directions for activation steering |
| [Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space](https://arxiv.org/abs/2612.05484) | 2026.12 | Arxiv | Extracts refusal directions at masked decoding positions for safety interventions |
| [Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation](https://arxiv.org/abs/2612.03629) | 2026.12 | Arxiv | Generates persona-conditioned counterspeech using discrete Markov diffusion and latent style codes |
| [Additive write-time verification corrects early-committed visual errors](https://arxiv.org/abs/2612.04227) | 2026.12 | Arxiv | Verifies emerging visual claims before errors propagate through diffusion decoding |
| [Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models](https://arxiv.org/abs/2612.02055) | 2026.12 | Arxiv | Unlearns along anchored denoising trajectories with ordered preference optimization |
| [AdaDual: Adaptive Dual Guidance for Constrained Discrete Diffusion](https://arxiv.org/abs/2612.00816) | 2026.12 | Arxiv | Adapts discrete diffusion guidance through a state-dependent constraint-cost budget |
| [Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](https://arxiv.org/abs/2611.03454) | 2026.11 | ICLR | Tracks class posteriors online to guide conditional discrete diffusion |
| [Training-Free Character-Length Control in Summarization with Diffusion Language Models](https://arxiv.org/abs/2611.06371) | 2026.11 | EMNLP | Adjusts masked canvas size to control summary length in characters |
| [Beyond the Prompt: Leveraging Pre-Decoding States for Jailbreak Detection in dLLMs](https://arxiv.org/abs/2611.10258) | 2026.11 | NeurIPS | Detects jailbreak attempts from masked response states before decoding |
| [Global Context Guidance for Diffusion Large Language Models](https://arxiv.org/abs/2611.10577) | 2026.11 | NeurIPS | Global context guidance |
| [Token Commitment as a Control Surface for Steering Masked Diffusion Generation](https://arxiv.org/abs/2611.21669) | 2026.11 | Arxiv | Steers text by controlling token commitments and adaptively allocating guidance |
| [StitchRAG: Constructing Compact and Evidence-Preserving Contexts for RAG with Diffusion-Based Stitching](https://arxiv.org/abs/2611.22766) | 2026.11 | Arxiv | Compresses retrieved passages into evidence-preserving contexts using diffusion |
| [TRAC: Efficient Diffusion Language Models for Machine Translation via Length-Aware Decoding](https://arxiv.org/abs/2611.25643) | 2026.11 | Arxiv | Machine translation, length control |
| [Mitigating Backdoors in Masked Diffusion Language Models](https://arxiv.org/abs/2611.28640) | 2026.11 | ICLR | Detects and removes backdoors from masked diffusion language models |
| [TAP: Policy Interfaces for Diffusion Language Models](https://arxiv.org/abs/2611.30406) | 2026.11 | EMNLP | Typed policy control |
| [Bidirectional Across Items, Sequential Within IDs: Hierarchy-Preserving Masked Discrete Diffusion for Generative Recommendation](https://arxiv.org/abs/2611.37093) | 2026.11 | Arxiv | Preserves semantic item hierarchies with bidirectional inter-item masking and ordered IDs |
| [Dgrammar: Efficient Constrained Decoding for DLMs](https://aclanthology.org/2026.aacl-long.225/) | 2026.11 | AACL | Repairs grammar violations in place during parallel diffusion decoding |
| [TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport](https://arxiv.org/abs/2611.39168) | 2026.11 | ICLR | Watermarks jointly generated tokens using sparse multi-marginal optimal transport |
| [Noise Out, Bias In: Targeted Bias Injection in Diffusion Language Models via Closed-Loop Activation Steering](https://arxiv.org/abs/2610.05894) | 2026.10 | Arxiv | Studies how intermediate diffusion states expose generations to targeted bias |
| [Exploring the Design Space of Permutation Diffusion LLMs](https://arxiv.org/abs/2610.20635) | 2026.10 | Arxiv | Permutation diffusion, reranking |
| [Understanding Unified VLMs: From Attention Probing to Guidance Tuning for Multimodal Generation](https://arxiv.org/abs/2610.15227) | 2026.10 | Arxiv | Tunes guidance in attention heads sensitive to multimodal conditioning |
| [Intent-Triggered Anchoring for Multi-Token Format Units in Parallel Decoding of Diffusion Language Models](https://arxiv.org/abs/2610.16516) | 2026.10 | Arxiv | Structured output control |
| [TRACESTEER: Trace Driven Activation Steering for Hallucination Mitigation in Diffusion Language Models](https://arxiv.org/abs/2610.18173) | 2026.10 | Arxiv | Uses prior denoising predictions to adapt activation steering against hallucinations |
| [The Tokens Strike Back: Safety-Aware Denoising with Directional Embedding-based Revision](https://arxiv.org/abs/2610.17636) | 2026.10 | Arxiv | Revises token predictions using directional safety signals in embedding space |
| [Rethinking User Encoders: Routing Diffusion States for Scenario-Adaptive User Representation](https://arxiv.org/abs/2610.22400) | 2026.10 | Arxiv | Recommendation, user representations |
| [Rethinking in Spikes: Mitigating Hallucinations in MDLMs with Step-Aware Decoding](https://arxiv.org/abs/2611.12901) | 2026.10 | NeurIPS | Step-aware hallucination mitigation |
| [Multi-Target Few-Shot Prompting with Diffusion Language Models](https://arxiv.org/abs/2610.22294) | 2026.10 | Arxiv | Multi-target few-shot prompting |
| [Enhanced Masked Diffusion Unlearning](https://arxiv.org/abs/2610.25447) | 2026.10 | Arxiv | Improves masked diffusion unlearning with a frozen, fully masked response anchor |
| [Guided Diffusion for Trustworthy Synthetic Text Generation](https://arxiv.org/abs/2610.27259) | 2026.10 | Arxiv | Privacy-preserving synthetic text |
| [Self-Decomposing Diffusion for Code Generation](https://arxiv.org/abs/2610.27600) | 2026.10 | Arxiv | Decomposition for code generation |
| [DConstrain: Compiling Context-Parameterized Transitions for Diffusion Language Model Constrained Decoding](https://arxiv.org/abs/2610.30920) | 2026.10 | ICLR | Compiles output schemas into context-dependent transitions for constrained denoising |
| [Diffusion Language Models for Perplexity-Aware Black-Box Attacks](https://arxiv.org/abs/2610.31558) | 2026.10 | Arxiv | Evaluates black-box adversarial robustness using diffusion-generated prompts |
| [DELA: Learning Controllable Edits for Diffusion Language Models](https://arxiv.org/abs/2610.32096) | 2026.10 | Arxiv | Controllable draft editing |
| [Watermarking Diffusion Language Models with Learned Foresight and Balanced Bands](https://arxiv.org/abs/2610.32205) | 2026.10 | Arxiv | Learns vocabulary bands and effects of token choices for diffusion watermarking |
| [Diff Diffusion: Predicting Edit Paths with Diffusion Models for Efficient Code Editing](https://arxiv.org/abs/2610.17831) | 2026.10 | NeurIPS Workshop | Denoises code edits through iterative insertion, deletion, and replacement |
| [Membership Inference in Fine-tuned Diffusion Language Models via Token-level Memorization Asymmetry](https://arxiv.org/abs/2609.00873) | 2026.09 | EMNLP Findings | Studies how token memorization asymmetry reveals fine-tuning membership |
| [DIVA: Exploiting Cross-Step Conditional Propagation for Visual Jailbreaks in Discrete Diffusion Vision-Language Models](https://arxiv.org/abs/2609.05525) | 2026.09 | EMNLP | Evaluates visual red-teaming risks in discrete diffusion vision–language models |
| [In-Place Instruction Following in Diffusion Language Models](https://arxiv.org/abs/2609.07160) | 2026.09 | Arxiv | Tests instruction following at arbitrary output positions using diffusion infilling |
| [Decomposition-Guided Diffusion Language Models for Inertial Confinement Fusion Prediction](https://arxiv.org/abs/2609.07756) | 2026.09 | EMNLP Findings | Adapts LLaDA to forecast waveforms using decomposition-guided masked prediction |
| [DenMark: Robust Semantic Watermarking for Diffusion Language Models](https://arxiv.org/abs/2609.14257) | 2026.09 | NeurIPS Workshop | Watermarks masked diffusion by injecting semantic signals during denoising |
| [Efficient One-to-Many Translation with Joint Multi-Stream Diffusion](https://arxiv.org/abs/2609.16312) | 2026.09 | Arxiv | Jointly denoises multiple candidate translations in parallel streams |
| [How to Guide Your Language Flow](https://arxiv.org/abs/2609.19356) | 2026.09 | ICLR | Develops flow-matching guidance using insights from language-model training dynamics |
| [The Temporal Tug-of-War: Visualizing and Detecting RAG Conflicts in Diffusion Models via Trajectory Variance](https://arxiv.org/abs/2609.31684) | 2026.09 | EMNLP Workshop | Uses variation along denoising trajectories to detect retrieval conflicts |
| [LADDER: Graph-Guided Diffusion Language Models for Efficient Multi-Hop Reasoning](https://arxiv.org/abs/2609.24346) | 2026.09 | ICLR | Uses graph retrieval to guide parallel diffusion decoding for multi-hop reasoning |
| [Constraints Are Graphs, Not Chains: Exact Decoding for Diffusion Language Models](https://arxiv.org/abs/2609.32900) | 2026.09 | Arxiv | Enforces finite-domain constraints with factor-graph inference at each denoising step |
| [Safety Reconstructed: Generative Modeling via Masked Diffusion Builds Strong Safety Guardrails](https://arxiv.org/abs/2609.33634) | 2026.09 | NeurIPS | Classifies safety by comparing label-conditioned reconstruction scores over full sequences |
| [TANGO: Watermarking Masked Diffusion Language Models in Token Pairs](https://arxiv.org/abs/2609.35224) | 2026.09 | ICLR | Watermarks newly revealed tokens using nearby already unmasked tokens |
| [Twist, Don't Tilt: Trajectory-Exact Constrained Decoding for Masked Diffusion Models](https://arxiv.org/abs/2609.35609) | 2026.09 | ICLR | Derives trajectory corrections for exact constrained masked diffusion sampling |
| [Grab a Coffee: Future-Aware Guidance for Discrete Diffusion with Compiled Objectives](https://arxiv.org/abs/2609.35924) | 2026.09 | ICLR | Compiles objective functions for future-aware guidance during discrete denoising |
| [FastGuide: Accelerating Reward Guidance for Diffusion Large Language Models](https://arxiv.org/abs/2609.36202) | 2026.09 | Arxiv | Combines parallel and autoregressive decoding to reduce reward-guidance cost |
| [HyperZip: Efficient Data Compression through Personalized Diffusion LLMs with Hypernetworks](https://arxiv.org/abs/2609.36357) | 2026.09 | Arxiv | Uses personalized diffusion language models for efficient lossless data compression |
| [Error-Aware Flexible-Length Diffusion Language Model](https://openreview.net/forum?id=kBBg5ns9EU) | 2026.09 | ICLR | Learns realistic speech-recognition error corruption and diffusion text correction |
| [OptDiff: Formulating Optimization Problems with Masked Diffusion Language Models](https://openreview.net/forum?id=lsd33efhiv) | 2026.09 | ICLR | Generates solver-ready optimization formulations through structured masked text prediction |
| [Multi-Bit Watermarking for Discrete Diffusion Language Models via Bitwise Evidence Feedback](https://openreview.net/forum?id=Uh2vvMhjmA) | 2026.09 | ICLR | Embeds multi-bit watermarks with feedback from partially decoded tokens |
| [JUMP: Efficient Membership Inference on Fine-Tuned Diffusion Language Models](https://openreview.net/forum?id=DedRNvfkYc) | 2026.09 | ICLR | Detects fine-tuning membership through uncertainty-guided joint mask probing |
| [Conditioning-Aware Adaptive Noising for Factual and Edit-Sensitive Graph-to-Sequence Generation](https://openreview.net/forum?id=2Kk96rlMaz) | 2026.09 | ICLR | Modulates diffusion noise using graph-conditioned token support to improve factuality |
| [SONAR: Spectral Diversity for Lost Reasoning Modes in Masked Diffusion LMs](https://openreview.net/forum?id=sb0KCgyAc0) | 2026.09 | ICLR | Steers diffusion samples with spectral diversity to recover reasoning modes |
| [D-Miner: Extract Alignment Data from Masked Diffusion Language Models](https://openreview.net/forum?id=UUcPqCJLiM) | 2026.09 | ICLR | Extracts alignment data from masked models by steering hidden representations |
| [$\mathcal{D}^2$-Monitor: $\mathcal{D}$ynamic Safety Monitoring for $\mathcal{D}$iffusion LLMs via Hesitation Signals](https://openreview.net/forum?id=kL5s1daacQ) | 2026.09 | ICLR | Escalates safety monitoring when intermediate denoising probes repeatedly hesitate |
| [EchoChange: A Diffusion Language Model with Dual Pass Remasking for Factual Remote Sensing Disaster Change Captioning](https://arxiv.org/abs/2608.01856) | 2026.08 | Arxiv | Uses two remasking passes to caption changes in satellite imagery |
| [Stoicheia: Character-Level Masked Diffusion for Ancient Greek Textual Restoration, Parsing, and Metrical Scansion](https://arxiv.org/abs/2608.07249) | 2026.08 | Arxiv | Uses character-level masked diffusion for Ancient Greek restoration, parsing, and scansion |
| [Diffusion LLMs as Targets and Adversaries: Mechanistic Safety Exploits](https://arxiv.org/abs/2608.07430) | 2026.08 | Arxiv | Examines safety vulnerabilities when diffusion models face or generate adversarial inputs |
| [Commitment Before Realization: When Classifier-Free Guidance Becomes Unnecessary in Masked Diffusion Language Models](https://arxiv.org/abs/2608.08082) | 2026.08 | Arxiv | Measures when partial sequences can satisfy constraints without further guidance |
| [Diffuse to Compress: Leveraging Diffusion LMs for Lossless Compression](https://arxiv.org/abs/2608.11249) | 2026.08 | Arxiv | Evaluates diffusion language models as probability models for lossless text compression |
| [Discrete Diffusion Inference-Time Control with Nested Sequential Monte Carlo](https://arxiv.org/abs/2608.20123) | 2026.08 | Arxiv | Steers discrete text diffusion toward sequence rewards with nested particle sampling |
| [SAC-Copula: Quality-Preserving Watermarking for Diffusion Language Models via Smooth Correlated Gumbel Fields](https://arxiv.org/abs/2608.20839) | 2026.08 | EMNLP Findings | Watermarks diffusion output with locally correlated Gumbel perturbations |
| [Length-Adaptive Decoding for Masked Diffusion Machine Translation](https://arxiv.org/abs/2608.22274) | 2026.08 | EMNLP | Selects translation canvas length by measuring all-mask predictive entropy |
| [DRRG: A Discrete Diffusion Framework for Radiology Report Generation](https://arxiv.org/abs/2608.24105) | 2026.08 | Arxiv | Generates and iteratively refines radiology reports with discrete diffusion |
| [Wiener Representation Filtering for VLM Hallucination Suppression](https://arxiv.org/abs/2608.08167) | 2026.08 | Arxiv | Filters vision–language hidden states to suppress hallucinations without training |
| [BiGraph-Diffuse: A Bidirectional Diffusion Language Model with Graph-Structured Retrieval For Mental Health Counseling](https://arxiv.org/abs/2609.29519) | 2026.08 | Arxiv | Combines graph-structured retrieval with bidirectional diffusion for counseling dialogue |
| [Weak Ties, Strong Signals: Efficient Training Data Detection in Diffusion LLMs via Independent Token Sampling](https://arxiv.org/abs/2609.22145) | 2026.08 | EMNLP Findings | Approximates joint training-data detection scores with independent token sampling |
| [DiffPDE: Masked Diffusion Language Models as PDE Solver](https://arxiv.org/abs/2608.30532) | 2026.08 | EMNLP Findings | Uses masked diffusion and iterative reinforcement learning to repair PDE code |
| [Beyond Token Positions: Safety Alignment Across Denoising Steps in Diffusion Language Models](https://arxiv.org/abs/2609.00495) | 2026.08 | EMNLP | Analyzes early refusal signals and uses them to guide safe commitment |
| [DIGAA: Decoupling Information Gathering and Accurate Answering in Retrieval-Augmented Diffusion Language Models](https://openreview.net/forum?id=ZDx5RN3YOE) | 2026.08 | ICLR | Decouples broad knowledge retrieval from accurate answer generation in DLMs |
| [Diffusion-GR2: Diffusion Generative Reasoning Re-ranker](https://arxiv.org/abs/2607.01170) | 2026.07 | Arxiv | Converts an autoregressive reasoning reranker into a block diffusion reranker |
| [Discrete Diffusion Language Models for Interactive Radiology Report Drafting](https://arxiv.org/abs/2607.01436) | 2026.07 | Arxiv | Tests discrete diffusion for interactive drafting and revision of radiology reports |
| [Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](https://arxiv.org/abs/2607.07026) | 2026.07 | NeurIPS | Samples exactly from constrained mean-field posteriors using finite automata |
| [Audio-Native Speech Recognition with a Frozen Discrete-Diffusion Language Model](https://arxiv.org/abs/2607.13013) | 2026.07 | Arxiv | Trains an audio interface for speech recognition with frozen DiffusionGemma |
| [Diffusion Language Model for Recommendation](https://arxiv.org/abs/2607.21519) | 2026.07 | Arxiv | Uses discrete diffusion to predict item sequences for recommendation |
| [Exploring More to Solve More: Boosting Diversity in Text Diffusion Models via Entropy-Based Guidance](https://arxiv.org/abs/2608.00024) | 2026.07 | ICML | Uses semantic kernel entropy to diversify diffusion text samples |
| [DeMTS: Denoising Trajectories as Multivariate Time Series for Hallucination Detection in Diffusion Language Models](https://arxiv.org/abs/2608.14632) | 2026.07 | Arxiv | Models denoising traces as multivariate time series to detect hallucinations |
| [Knowledge Editing in Masked Diffusion Language Models](https://arxiv.org/abs/2606.03924) | 2026.06 | EMNLP | Accounts for intermediate masking states to improve multi-token knowledge edits |
| [MaskForge: Structure-Aware Adaptive Attacks for Jailbreaking Diffusion Large Language Models](https://arxiv.org/abs/2606.04027) | 2026.06 | NeurIPS | Evaluates masked diffusion safety through black-box structural red-teaming |
| [Global Sketch-Based Watermarking for Diffusion Language Models](https://arxiv.org/abs/2606.04486) | 2026.06 | Arxiv | Watermarks diffusion outputs by steering a global sketch of the text |
| [Dynamic Infilling Anchors for Format-Constrained Generation in Diffusion Large Language Models](https://arxiv.org/abs/2606.04535) | 2026.06 | ACL | Predicts an end anchor before infilling to satisfy output formats |
| [Self-Augmenting Retrieval for Diffusion Language Models](https://arxiv.org/abs/2606.06474) | 2026.06 | ICML | Uses entities surfaced during denoising to trigger additional retrieval |
| [TimpaTeks: Automatic In-place Text Sequence Modification via Diffusion Language Model Steering](https://arxiv.org/abs/2606.08408) | 2026.06 | Arxiv | Uses activation steering to modify sequences in place during diffusion |
| [Detect, Remask, Repair: Diffusion Editing for Faithful Summarization of Evolving Contexts](https://arxiv.org/abs/2606.12807) | 2026.06 | EMNLP | Repairs outdated summary spans with remasking and preserves supported content |
| [TimeROME-DLM: Temporal Causal Tracing and Low-Rank Inference-Time Knowledge Editing for Masked Diffusion Language Models](https://arxiv.org/abs/2606.12841) | 2026.06 | Arxiv | Uses temporal causal tracing for low-rank inference-time knowledge edits |
| [Self-Generated Error Training for Token Editing in Diffusion Language Models](https://arxiv.org/abs/2606.17175) | 2026.06 | Arxiv | Trains token editing on mistakes sampled from the model's own drafts |
| [TAG-DLM: Diffusion Language Models for Text-Attributed Graph Learning](https://arxiv.org/abs/2606.31166) | 2026.06 | Arxiv | Combines graph message passing and text reasoning within masked diffusion |
| [TRE: Training-Free Hallucination Detection for Diffusion Language Models](https://arxiv.org/abs/2607.22661) | 2026.06 | Arxiv | Estimates hallucination risk from token-level evidence during diffusion decoding |
| [All you need to break LLMs are Black-Box, Adapting, Efficient, Transferable, Harmful, Applicable ... Attacks](https://arxiv.org/abs/2606.03647) | 2026.06 | ICLR | Trains masked diffusion attackers with iterative judge-based preference optimization |
| [Chainwash: Multi-Step Rewriting Attacks on Diffusion Language Model Watermarks](https://arxiv.org/abs/2605.05503) | 2026.05 | Arxiv | Evaluates diffusion watermark robustness against repeated text rewriting |
| [DiffRetriever: Parallel Representative Tokens for Retrieval with Diffusion Language Models](https://arxiv.org/abs/2605.07210) | 2026.05 | Arxiv | Builds retrieval embeddings from parallel predictions at representative masked positions |
| [Guidance Is Not a Hyperparameter: Learning Dynamic Control in Diffusion Language Models](https://arxiv.org/abs/2605.07701) | 2026.05 | Arxiv | Reinforcement-learns dynamic classifier-free guidance scales during denoising |
| [Steering Without Breaking: Mechanistically Informed Interventions for Discrete Diffusion Language Models](https://arxiv.org/abs/2605.10971) | 2026.05 | ICLR | Uses sparse autoencoders to diagnose when attribute steering degrades generation |
| [Constrained Code Generation with Discrete Diffusion](https://arxiv.org/abs/2605.16829) | 2026.05 | NeurIPS | Enforces symbolic code constraints within discrete diffusion decoding |
| [Prompt Compression in Diffusion Large Language Models: Evaluating LLMLingua-2 on LLaDA](https://arxiv.org/abs/2605.17932) | 2026.05 | IAIT | Tests whether LLMLingua-2 prompt compression transfers to LLaDA |
| [Machine Unlearning for Masked Diffusion Language Models](https://arxiv.org/abs/2605.18253) | 2026.05 | Arxiv | Formulates machine unlearning for masked diffusion language models |
| [BadDLM: Backdooring Diffusion Language Models with Diverse Targets](https://arxiv.org/abs/2605.09397) | 2026.05 | ICLR | Studies trigger-aware poisoning across concept, attribute, and alignment targets |
| [GPO-V: Jailbreak Diffusion Vision Language Model by Global Probability Optimization](https://arxiv.org/abs/2605.07399) | 2026.05 | ICLR | Optimizes global denoising probabilities to evaluate diffusion VLM jailbreak vulnerability |
| [Diffusion Language Models for Speech Recognition](https://arxiv.org/abs/2604.14001) | 2026.04 | Arxiv | Rescores speech recognition hypotheses using masked and uniform diffusion language models |
| [Unlocking Prompt Infilling Capability for Diffusion Language Models](https://arxiv.org/abs/2604.03677) | 2026.04 | Arxiv | Masks prompts and responses jointly during fine-tuning to learn prompt infilling |
| [DiffuMask: Diffusion Language Model for Token-level Prompt Pruning](https://arxiv.org/abs/2604.06627) | 2026.04 | Arxiv | Prunes examples and tokens from prompts through iterative mask prediction |
| [BiMol-Diff: A Unified Diffusion Framework for Molecular Generation and Captioning](https://arxiv.org/abs/2604.24089) | 2026.04 | ACL | Uses one diffusion framework for text-conditioned molecule generation and captioning |
| [HIVE: Hidden-Evidence Verification for Hallucination Detection in Diffusion Large Language Models](https://arxiv.org/abs/2604.26139) | 2026.04 | Arxiv | Conditions a hallucination verifier on selected hidden states from denoising |
| [Adaptive Guidance for Retrieval-Augmented Masked Diffusion Models](https://arxiv.org/abs/2603.17677) | 2026.03 | EMNLP Findings | Adapts guidance when retrieved evidence conflicts with masked model predictions |
| [DynHD: Hallucination Detection for Diffusion Large Language Models via Denoising Dynamics Deviation Learning](https://arxiv.org/abs/2603.16459) | 2026.03 | EMNLP Findings | Detects hallucinations from spatial and temporal deviations in denoising |
| [TabDLM: Free-Form Tabular Data Generation via Joint Numerical-Language Diffusion](https://arxiv.org/abs/2602.22586) | 2026.02 | NeurIPS | Generates free-form tables by jointly denoising numerical and text representations |
| [Syntax-Guided Diffusion Language Models with User-Integrated Personalization](https://arxiv.org/abs/2510.01028v1) | 2025.10 | Arxiv | Adds syntactic supervision and user conditioning to personalized text generation |
| [Don't Let It Fade: Preserving Edits via Token Timestep Allocation](https://arxiv.org/abs/2510.26200) | 2025.10 | NeurIPS | Preserves requested edits through token-specific denoising timesteps |
| [TraceDet: Hallucination Detection from the Decoding Trace of Diffusion Large Language Models](https://arxiv.org/abs/2510.01274v1) | 2025.09 | ICLR | Detects hallucinations from intermediate diffusion decoding traces |
| [Tree Reward-Aligned Search for TReASURe in Masked Diffusion Language Models](https://arxiv.org/abs/2509.23146v1) | 2025.09 | Arxiv | Uses reward-guided tree search to steer masked text generation |
| [Improving Text Style Transfer using Masked Diffusion Language Models with Inference-time Scaling](https://arxiv.org/abs/2508.10995v2) | 2025.08 | ECAI | Uses verifier-guided denoising at inference time for text style transfer |
| [Seed Diffusion: Large-Scale dLLM with High-Speed Inference](https://lf3-static.bytednsdoc.com/obj/eden-cn/hyvsmeh7uhobf/sdiff_updated.pdf) | 2025.08 | Arxiv | Demonstrates large-scale diffusion language modeling for high-speed code generation |
| [TreeDiff: AST-Guided Code Generation with Diffusion LLMs](https://arxiv.org/abs/2508.01473) | 2025.08 | Arxiv | Incorporates abstract syntax trees into code corruption and denoising |
| [Unveiling the Potential of Diffusion Large Language Model in Controllable Generation](https://arxiv.org/abs/2507.04504v1) | 2025.07 | ICLR | Uses adaptive schema scaffolds to generate structured outputs with diffusion |
| [Arg-LLaDA: Argument Summarization via Large Language Diffusion Models and Sufficiency-Aware Refinement](https://arxiv.org/abs/2507.19081v1) | 2025.07 | ACL | Remasks and regenerates argument summaries using sufficiency feedback |
| [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298v1) | 2025.06 | Arxiv | Introduces commercial-scale diffusion models for low-latency code generation |
| [DiffuCoder: Improving Masked Diffusion for Code Generation](https://arxiv.org/abs/2506.20639) | 2025.06 | ICLR | Pretrains a masked code denoiser and post-trains with coupled sampling |
| [CtrlDiff: Boosting dLLMs with Dynamic Block Prediction](https://arxiv.org/abs/2505.14455) | 2025.05 | Arxiv | Reinforcement-learns semantically adaptive block lengths for controllable generation |
| [Diffusion vs. Autoregressive Language Models: A Text Embedding Perspective](https://arxiv.org/abs/2505.15045) | 2025.05 | Arxiv | Benchmarks bidirectional diffusion language models for text embeddings |
| [DINGO: Constrained Inference for Diffusion LLMs](https://arxiv.org/abs/2505.23061) | 2025.05 | Arxiv | Uses dynamic programming for distribution-preserving constrained diffusion decoding |
| [Inference-Time Scaling of Discrete Diffusion Models via Importance Weighting and Optimal Proposal Design](https://arxiv.org/abs/2505.22524) | 2025.05 | ICLR | Uses importance-weighted particle sampling for inference-time control of discrete diffusion |
| [Planning with Diffusion Models for Target-Oriented Dialogue Systems](https://arxiv.org/abs/2504.16858) | 2025.04 | ACL | Uses diffusion for nonsequential planning in target-oriented dialogue |
| [Constrained Discrete Diffusion](https://arxiv.org/abs/2503.09790) | 2025.03 | NeurIPS | Enforces sequence constraints during categorical diffusion sampling |
| [EdiText: Controllable Coarse-to-Fine Text Editing with Diffusion Language Models](https://arxiv.org/abs/2502.19765) | 2025.02 | ACL | Controls text revision at coarse and fine granularities with diffusion |
| [Segment-Level Diffusion: A Framework for Controllable Long-Form Generation with Diffusion Language Models](https://arxiv.org/abs/2412.11333) | 2024.12 | ACL | Models text segments with diffusion for controllable long-form generation |
| [DiffLM: Controllable Synthetic Data Generation via Diffusion Language Models](https://arxiv.org/abs/2411.03250) | 2024.11 | ACL Findings | Uses a diffusion latent prior for controllable synthetic data generation |
| [Diffusion Guided Language Modeling](https://arxiv.org/abs/2408.04220) | 2024.08 | ACL Findings | Steers autoregressive generation using attribute-guided diffusion over latent proposals |
| [DiffusionDialog: A Diffusion Model for Diverse Dialog Generation with Latent Space](https://arxiv.org/abs/2404.06760) | 2024.04 | LREC-COLING | Denoises continuous latent representations to diversify dialogue responses |
| [DiffuCOMET: Contextual Commonsense Knowledge Diffusion](https://arxiv.org/abs/2402.17011) | 2024.02 | ACL | Denoises implicit commonsense relations conditioned on narrative context |
| [P^3SUM: Preserving Author's Perspective in News Summarization with Diffusion Language Models](https://arxiv.org/abs/2311.09741) | 2023.11 | NAACL | Uses diffusion to preserve authors' political perspectives in news summaries |
| [ParaGuide: Guided Diffusion Paraphrasers for Plug-and-Play Textual Style Transfer](https://arxiv.org/abs/2308.15459) | 2023.08 | AAAI | Applies inference-time guidance to adapt diffusion paraphrases to target styles |
| [DiffusEmp: A Diffusion Model-Based Framework with Multi-Grained Control for Empathetic Response Generation](https://arxiv.org/abs/2306.01657) | 2023.06 | ACL | Controls empathy expression at multiple levels in diffusion dialogue generation |
| [DiffuDetox: A Mixed Diffusion Model for Text Detoxification](https://arxiv.org/abs/2306.08505) | 2023.06 | ACL Findings | Combines conditional and unconditional diffusion to rewrite toxic text |
| [PoetryDiffusion: Towards Joint Semantic and Metrical Manipulation in Poetry Generation](https://arxiv.org/abs/2306.08456) | 2023.06 | AAAI | Guides poem generation toward semantic and metrical constraints |

---

## 9. Seminal Diffusion Papers

| Paper Title | Year | Venue | Remark |
| :--- | :---: | :---: | :--- |
| [Consistency Models](https://arxiv.org/abs/2303.01469) | 2023.03 | ICML | Learns direct noise-to-data mappings that support single-step generation |
| [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748) | 2022.12 | ICCV | Scales latent image diffusion with transformers over latent patches |
| [Analog Bits: Generating Discrete Data using Diffusion](https://arxiv.org/abs/2208.04202) | 2022.08 | ICLR | Generates discrete data through continuous diffusion of binary encodings |
| [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | 2022.07 | NeurIPS | Blends conditional and unconditional scores for guidance without a classifier |
| [DPM-Solver: Fast ODE Solver for Sampling](https://arxiv.org/abs/2206.00927) | 2022.06 | NeurIPS | Solves diffusion ODEs with specialized high-order numerical updates |
| [Progressive Distillation for Fast Sampling](https://arxiv.org/abs/2202.00512) | 2022.02 | ICLR | Progressively halves the sampling steps through teacher–student distillation |
| [High-Resolution Image Synthesis with Latent Diffusion (LDM)](https://arxiv.org/abs/2112.10752) | 2021.12 | CVPR | Generates high-resolution images by denoising compressed autoencoder latents |
| [Vector Quantized Diffusion Model (VQ-Diffusion)](https://arxiv.org/abs/2111.14822) | 2021.11 | CVPR | Denoises vector-quantized image tokens conditioned on text |
| [Structured Denoising Diffusion in Discrete State-Spaces (D3PM)](https://arxiv.org/abs/2107.03006) | 2021.07 | NeurIPS | Extends diffusion to discrete states with structured categorical transitions |
| [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233) | 2021.05 | NeurIPS | Improves diffusion image synthesis with architectural changes and classifier guidance |
| [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) | 2020.11 | ICLR | Unifies score-based generation with forward and reverse stochastic differential equations |
| [Denoising Diffusion Implicit Models (DDIM)](https://arxiv.org/abs/2010.02502) | 2020.10 | ICLR | Reuses diffusion training with non-Markovian processes for faster sampling |
| [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) | 2020.06 | NeurIPS | Trains a denoiser to reverse Gaussian noise for image synthesis |
| [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/pdf/1503.03585) | 2015.03 | ICML | Learns generative distributions by reversing gradual stochastic corruption |

---

## 🤝 Contact
* Maintainers: jake630@snu.ac.kr / wjk9904@snu.ac.kr 
* Contributions via Pull Requests are welcome!
