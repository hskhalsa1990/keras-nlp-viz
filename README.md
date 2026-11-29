# keras-nlp-viz

**387 visualizations of Keras and KerasNLP: transformer and NLP diagrams, 3D plots, benchmark charts and reproducible generator scripts. Everything lives in one flat folder.**

![License](https://img.shields.io/badge/license-MIT-blue) ![Images](https://img.shields.io/badge/images-387-brightgreen) ![Layout](https://img.shields.io/badge/layout-flat-lightgrey)

This project analyses the [Keras](https://github.com/keras-team/keras) and [KerasNLP](https://github.com/keras-team/keras-nlp) code bases and explains core ML and NLP ideas (attention, tokenization, embeddings, training) with diagrams and charts. All files sit in the repository root, with no sub-folders, so it is easy to upload and browse on any device.

## At a glance

| Item | Count |
|---|---|
| Diagrams (`diagram_*.png`, many in 3D) | 258 |
| Charts (`chart_*.png`, 2D and 3D) | 108 |
| Comparison tables (`table_*.png`) | 9 |
| Procedural images (`image_*.png`) | 12 |
| **Total images** | **387** |

This README shows 57 of the most useful ones. The full list is in [INDEX.md](INDEX.md).

## Quick start

```bash
pip install -r requirements.txt
make all        # charts, diagrams, images, tables, verify, index
make test       # structure and consistency checks
```

Or run the pieces yourself: `python generate_diagrams.py`, `python generate_charts.py`, `python generate_images.py`, `python generate_comparisons.py`.
Open `keras_nlp_viz.ipynb` for the main notebook (all figures plus NumPy, pandas, scikit-learn, TensorFlow, PyTorch and Keras code cells).

## Gallery

### Transformer & NLP architecture

**Transformer encoder (detailed)**

![Transformer encoder (detailed)](diagram_01_transformer_encoder_detailed.png)

**BERT vs GPT**

![BERT vs GPT](diagram_02_bert_vs_gpt_architecture.png)

**Encoder–decoder seq2seq**

![Encoder–decoder seq2seq](diagram_03_encoder_decoder_seq2seq.png)

**Multi-head attention split**

![Multi-head attention split](diagram_155_multihead_attention_split.png)

**Causal mask matrix**

![Causal mask matrix](diagram_220_causal_mask_matrix.png)

**Transformer architecture (chart view)**

![Transformer architecture (chart view)](chart_83_transformer_architecture_diagram.png)

**NLP pipeline flow**

![NLP pipeline flow](chart_84_nlp_pipeline_flow.png)

### Tokenization & embeddings

**Tokenization flow**

![Tokenization flow](diagram_22_tokenization_flow.png)

**BPE merge tree**

![BPE merge tree](diagram_16_bpe_merge_tree.png)

**Text preprocessing steps**

![Text preprocessing steps](diagram_157_text_preprocessing_steps.png)

**Embedding lookup**

![Embedding lookup](diagram_156_embedding_lookup.png)

**Padding and attention mask**

![Padding and attention mask](diagram_158_padding_attention_mask.png)

**Next-token sampling**

![Next-token sampling](diagram_224_llm_next_token_sampling.png)

### 3D diagrams

**3D transformer stack**

![3D transformer stack](diagram_163_3d_transformer_stack.png)

**3D attention heads grid**

![3D attention heads grid](diagram_162_3d_attention_heads_grid.png)

**3D multi-head attention planes**

![3D multi-head attention planes](diagram_245_3d_multihead_planes.png)

**3D neural network graph**

![3D neural network graph](diagram_18_3d_neural_network_graph.png)

**3D isometric model stack**

![3D isometric model stack](diagram_17_3d_isometric_model_stack.png)

**3D positional encoding bars**

![3D positional encoding bars](diagram_160_3d_positional_bars.png)

**3D word-vector arithmetic**

![3D word-vector arithmetic](diagram_161_3d_wordvector_arithmetic.png)

**3D MLP loss landscape**

![3D MLP loss landscape](diagram_134_3d_mlp_loss_landscape.png)

**3D gradient flow**

![3D gradient flow](diagram_164_3d_gradient_flow.png)

**3D layer stack**

![3D layer stack](diagram_21_3d_layer_stack.png)

### Training & Keras workflow

**Keras model lifecycle**

![Keras model lifecycle](diagram_132_keras_model_lifecycle.png)

**Deep-learning training step**

![Deep-learning training step](diagram_117_dl_training_step.png)

**Backprop computation graph**

![Backprop computation graph](diagram_129_backprop_computation_graph.png)

**Optimizer convergence**

![Optimizer convergence](diagram_146_optimizer_convergence.png)

**Training-curve diagnosis**

![Training-curve diagnosis](diagram_204_training_curve_diagnosis.png)

**Transfer learning (freeze layers)**

![Transfer learning (freeze layers)](diagram_222_transfer_learning_freeze.png)

**Training curves**

![Training curves](chart_45_training_curves.png)

**Optimizer paths 2D/3D**

![Optimizer paths 2D/3D](chart_48_optimizer_paths_2d_3d.png)

### Charts (attention, encodings, analysis)

**Attention heatmaps**

![Attention heatmaps](chart_42_attention_heatmaps.png)

**Positional encoding**

![Positional encoding](chart_43_positional_encoding.png)

**3D attention surfaces**

![3D attention surfaces](chart_77_3d_attention_surfaces.png)

**3D positional surface**

![3D positional surface](chart_69_3d_positional_surface.png)

**Softmax temperature**

![Softmax temperature](chart_44_softmax_temperature.png)

**Activation functions**

![Activation functions](chart_39_activation_functions.png)

**3D loss landscape and descent**

![3D loss landscape and descent](chart_80_3d_loss_landscape_descent.png)

**Correlation heatmap**

![Correlation heatmap](chart_64_correlation_heatmap.png)

**Repo overview**

![Repo overview](chart_06_repo_overview_bars_donut.png)

**Language treemap**

![Language treemap](chart_13_treemap_languages.png)

### Pipelines & ML fundamentals

**scikit-learn pipeline**

![scikit-learn pipeline](diagram_124_sklearn_pipeline.png)

**Cross-validation folds**

![Cross-validation folds](diagram_125_cross_validation_folds.png)

**Data-leakage flow**

![Data-leakage flow](diagram_127_data_leakage_flow.png)

**Supervised ML workflow**

![Supervised ML workflow](diagram_203_supervised_ml_workflow.png)

**CI/CD pipeline**

![CI/CD pipeline](diagram_14_cicd_pipeline.png)

**Python ecosystem map**

![Python ecosystem map](diagram_186_python_ecosystem_map.png)

### GPU / CUDA

**CUDA thread hierarchy**

![CUDA thread hierarchy](diagram_231_cuda_thread_hierarchy.png)

**GPU memory hierarchy**

![GPU memory hierarchy](diagram_232_gpu_memory_hierarchy.png)

**CUDA host–device flow**

![CUDA host–device flow](diagram_233_cuda_host_device_flow.png)

### Measured comparison tables

**Repo summary**

![Repo summary](table_01_repo_summary.png)

**Polyglot benchmark (measured)**

![Polyglot benchmark (measured)](table_02_polyglot_measured.png)

**Language status**

![Language status](table_04_language_status.png)

**Framework comparison**

![Framework comparison](table_05_framework_comparison.png)

### Procedural images

**Mandelbrot set**

![Mandelbrot set](image_01_mandelbrot_set.png)

**Wave interference**

![Wave interference](image_11_wave_interference.png)

**Gradient magnitude map**

![Gradient magnitude map](image_12_gradient_magnitude_map.png)

## Files

| File | Purpose |
|---|---|
| `keras_nlp_viz.ipynb` | Main notebook: all diagrams and charts, plus code examples |
| `keras_keras_nlp_merged.ipynb` | Original notebook: repo scan, Keras/KerasNLP demos, chart code |
| `generate_diagrams.py`, `generate_charts.py`, `generate_images.py`, `generate_comparisons.py` | Scripts that produce every PNG |
| `build_index.py`, `INDEX.md` | Builds and holds the list of all images |
| `verify_outputs.py`, `test_project.py` | Check that every PNG opens and the project stays flat and consistent |
| `*_comparison.csv`, `package_comparison.csv`, `third_party_libs.csv` | Measured result tables |
| `polyglot_demo.*`, `Demo.java` | The same benchmark program in 16 languages |
| `cuda_vector_add.cu`, `cuda_matmul.cu` | CUDA C++ sources |
| `LANGUAGE_STATUS.md` | Which languages were measured and which are source only |
| `CHANGELOG.md`, `CONTRIBUTING.md`, `LICENSE` (MIT) | Project docs |

## About the data

- **Measured data:** the CSV files and polyglot benchmark come from real runs of the notebook.
- **Synthetic or illustrative data:** concept charts (activations, loss, attention, and similar) use generated data to explain an idea. They are not measurements of the real repos, and their titles say "synthetic" or "illustrative".
- **Source-only languages:** only Python, Java, C++, JavaScript, C and Perl were measured. The other benchmark files and the CUDA sources were not compiled or run in the build environment (see `LANGUAGE_STATUS.md`).
- **Repo scan:** notebook cells that scan the code need `keras-master.zip` and `keras-nlp-master.zip`, which are not included here.

## License

MIT, see [LICENSE](LICENSE).
