# Portfolio — ML & Data Engineering Projects

Five graduate-level projects spanning big data analytics, computer vision, reinforcement learning, and applied generative AI.

---

## Projects

### [Reddit AI Discourse Analysis](./reddit-ai-discourse-analysis/)

Large-scale NLP and ML analysis of 11M Reddit posts across 100+ AI-focused subreddits (2023–2024).

- **Stack:** Apache Spark (AWS EC2), S3, PySpark MLlib, VADER, LDA, Quarto
- **Highlights:** Distributed EDA on a 446 GB dataset; sentiment polarization analysis; K-means user clustering (6 archetypes); Random Forest engagement prediction

---

### [Real-Time Sign Language Detection](./sign-language-detection/)

Two-stage CV pipeline for live ASL recognition (A–Y) via webcam.

- **Stack:** YOLOv8, ResNet101, PyTorch, OpenCV, Streamlit
- **Highlights:** YOLOv8 hand detector → ResNet101 classifier running end-to-end in a Streamlit app at webcam frame rate

---

### [Obsidian AI Tutor](./obsidian-ai-tutor/)

Multi-agent study system that turns a learner's own notes into adaptive practice sessions inside Obsidian.

- **Stack:** FastAPI, TypeScript (Obsidian plugin), OpenAI / Anthropic / Groq APIs, Pytest
- **Highlights:** Agent pipeline builds a concept dependency graph, generates problems top-down by prerequisite depth, grades answers per-concept (not scalar), and tracks Elo-style mastery to promote mastered concepts to integration problems

---

### [Santorini Reinforcement Learning](./santorini-reinforcement-learning/)

Self-play reinforcement learning for Santorini, comparing CNN and residual policy-value networks with Monte Carlo Tree Search.

- **Stack:** PyTorch, NumPy, pandas, Matplotlib, Seaborn, Jupyter
- **Highlights:** Custom 5×5 game environment; neural-network-guided MCTS; 120-iteration training configuration; checkpoint evaluation against random, greedy, and lower-budget MCTS opponents

---

### [Semantic Image Synthesis](./semantic-image-synthesis/)

Two-stage image synthesis that converts an uploaded scene into a semantic map, then generates a realistic-style image with Pix2Pix.

- **Stack:** PyTorch, torchvision, Hugging Face Transformers, Mask2Former, Pix2Pix, Streamlit
- **Highlights:** 19-class Cityscapes segmentation → 256×256 image generation; side-by-side interactive demo; notebook for training and qualitative evaluation

---

*All projects completed as part of Georgetown DSAN graduate coursework.*
