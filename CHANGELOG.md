# Changelog

## v34
- README rewritten for GitHub: badges, summary table, gallery of 57 key diagrams and charts, data notes. Counts corrected to 387 images. Still flat.

## v33
- GitHub readiness: LICENSE (MIT), CONTRIBUTING.md, test_project.py (`make test`) with checks for flat layout, required files, notebook JSON, Python syntax, stale references, and INDEX.md accuracy.
- Still flat: no sub-folders.

## v32
- 10 more 3D diagrams (258 diagrams total): ML pipeline stages, 3D activation comparison, capital–country word vectors, regression fit, classifier regions, CNN depth stack, multi-head attention planes, RL trajectories, data-lake layers, serving topology.
- The notebook shows new files automatically (folder glob), so no notebook edit was needed.

## v31
- `generate_comparisons.py`: 9 comparison tables (repo summary and measured language benchmark from the real CSVs; language status; framework comparison; classic ML models; evaluation metrics; pandas vs SQL; chart chooser) and 14 extra chart types (stacked area, bullet, candlestick, stem, step, exploded pie, polar bar, confidence band, 2D histogram, ECDF comparison, 3D surface comparison, 3D bubble, 3D pie, 3D stacked contours).
- Notebook section 23 shows all chart and diagram files by folder glob, so new files appear without editing the notebook. Section 24 shows the comparison tables.
- Fixed: notebook had ~80 hard-coded diagram names that broke when numbering changed; now replaced with folder globs. Stale gallery references removed from README; diagram count corrected to 248.

## v30
- CUDA: `cuda_vector_add.cu` and `cuda_matmul.cu` (not compiled here; no GPU or nvcc in the build environment).
- 8 CUDA diagrams: thread hierarchy, memory hierarchy, host-device flow, warp (SIMT), coalescing, streams timeline, occupancy, 3D block grid.
- Notebook section 22: GPU detection, a PyTorch CPU-vs-GPU timing that skips cleanly without a GPU, and a look at the CUDA source. All code cells were run here.
- Fixed a misleading label that suggested CUDA was detected when only numba was installed.

## v29
- Notebook section 21: 13 pandas examples on the real CSVs (load, inspect, select, cleaning, transform, groupby, merge, melt and pivot, sort and rank, string and datetime, rolling, I/O). All were run; two were fixed (datetime resample summed text columns; round-trip check was too loose).

## v28
- 9 more diagrams (240 total): transfer learning, embedding clusters, LLM next-token sampling, k-fold vs stratified, leakage-safe pipeline, grid vs random search, small multiples layout, 3D loss slices, 3D confusion cube.
- Reviewed data-cleaning issues and dashboard layout: both correct.
- Notebook section 20 shows them.

## v27
- 9 more diagrams (231 total): feature engineering flow, one-hot encoding, time-series split, bagging vs boosting (fixed arrow placement), multi-class confusion heatmap, ROC curve, logits-to-loss flow, causal mask matrix, 3D error surface.
- Notebook section 19 shows them.

## v26
- 11 more diagrams (222 total): model selection flow (fixed a logic error where unsupervised led to linear models), supervised ML workflow loop, training-curve diagnosis, pandas read/write formats, NumPy array creation, SQL-vs-pandas flow, dashboard layout, colour accessibility checklist, PNG/SVG/PDF comparison, 3D sankey ribbons, 3D correlated scatter.
- Notebook section 18 shows them.

## v25
- Fixed the perspective checkerboard: it was an aliased moiré pattern; now a proper floor plane with a horizon.

## v24
- `generate_images.py` writes 12 procedural images: Mandelbrot and Julia sets, value and fractal noise, two synthetic scenes, perspective checkerboard, synthetic digits, wave interference, gradient map.
- These are maths or random-seed images, not photographs. No camera or image-generation model was available.
- Notebook section 17 shows them. `make all` builds them.

## v23
- 16 topic diagrams (211 total): Python ecosystem, data cleaning pipeline, common data problems, MCAR/MAR/MNAR, computer vision pipeline and tasks, CNN filters, augmentation, IoU, chart selection guide, visualization grammar, colour scales, CNN classification architecture, 3D image tensor, 3D outliers, 3D feature pyramid.
- Fixed nothing else; reviewed the IoU and computer-vision diagrams visually.
- Notebook section 15: data cleaning on the real package CSV and an IoU function, both executed. Section 16 shows the new diagrams.

## v22
- Fixed the kanban board (stale counts, removed gallery reference, current tasks) and the OKR goal tree (clipped box, lines crossing boxes, stale numbers).

## v21
- `build_index.py` writes INDEX.md: every image grouped by chart, 3D diagram, and diagram.
- Notebook section 14 shows the index. `make all` now builds it too.
- Pausing new diagram batches; the next gains are in checking existing images and in the source-only languages.

## v20
- 11 more 3D diagrams (195 total): LR × epoch surface, k-means partition, GP samples, SVM margins, autoencoder manifold, t-SNE-style clusters, CLT distributions, correlation bars, time-series decomposition, silhouette bars, feature hashing.
- Reviewed 4 earlier 3D diagrams visually; they render correctly.
- Notebook section 13 shows the new ones.

## v19
- 12 more 3D diagrams (184 total): transformer stack, gradient flow, sigmoid neuron, ReLU piecewise surface, convolution input, dropout mask, Adam moments, batch gradient noise, softmax simplex, regularisation path, precision-recall curve, ROC-style surface.
- Notebook section 12 shows them.

## v18
- Visual review round 2. Rewrote: GRU vs LSTM (was empty boxes), embedding lookup (output now shows all three vectors), fault tree (overlapping leaves), mind map (overlapping labels; removed a stale gallery.html reference).

## v17
- Visual review of risky diagrams. Fixed: LSTM cell (overlapping gate boxes, state line outside the cell); rotameter (flow-in arrow pointed the wrong way).
- Verification now includes viewing selected images, not only checking they are non-blank.

## v16
- 12 more diagrams (172 total): CNN pooling types and receptive field; LSTM cell gates, GRU vs LSTM, multi-head attention split; embedding lookup, text preprocessing, padding mask; 3D LSTM unroll, positional magnitudes, word-vector arithmetic, 4-head attention grid.
- Notebook section 11 shows the new diagrams.

## v15
- 15 more diagrams (160 total): pandas pivot and missing-data map and method chaining; NumPy vectorisation scaling; sklearn estimator API; decision-tree split, random forest bagging, k-means iterations, PCA variance; optimizer convergence, regularisation, BatchNorm flow; 3D lifted classes and threshold surface.
- Notebook section 10 shows the new diagrams.

## v14
- 16 more diagrams (146 total): NumPy broadcasting, memory layout, ufunc pipeline; sklearn pipeline, cross-validation folds, train/val/test split, data leakage; gradient descent steps, backprop graph, PyTorch autograd, TensorFlow tracing, Keras lifecycle; 3D NumPy shape, MLP loss landscape, PCA plane, pandas multi-index.
- Notebook gained a section 9 that shows the new diagrams.

## v13
- Main deliverable is now the Jupyter notebook `keras_nlp_viz.ipynb` (README, all diagrams and charts, NumPy, pandas, scikit-learn, TensorFlow, PyTorch, Keras sections). All code cells were executed and run without errors; TF, PyTorch and Keras were not installed, so those cells print a notice.
- Removed HTML app files (gallery.html, keras_dashboard.html) as requested.
- New source-only language files: TypeScript, Swift, Scala, Haskell, Elixir. Not compiled or measured.

## v12
- Data science, ML, DL and pandas diagrams (14 new, 130 total): DS lifecycle, ML taxonomy, bias-variance, overfit/underfit, confusion-matrix metrics, pandas DataFrame structure, groupby split-apply, merge types, DL stack, training step, 3D feature importance, 3D CNN filters, 3D RNN unrolled. One pandas chart uses the real language CSV.

## v11
- Instrument diagrams (9 new, 116 total): SPST/SPDT switch symbols, snap-action switch mechanism, push-button 3D, rotameter schematic and force balance, 3D rotameter, liquid-in-glass thermometer, bimetallic thermometer mechanism, 3D thermocouple.

## v10
- 12 more diagrams (107 total): ML lifecycle cycle, hyperparameter tree, inference time budget, quantization steps, distributed training, plus 3D GPU load, valley walk, embedding clusters, Bayesian posterior, mixture-of-experts routing, k-NN neighbourhood, LayerNorm rows.

## v9
- 10 more diagrams (95 total): CI/CD gates with rollback, output-file relations, release branching, user journey, 3D persona bars, 3D sensor surface, 3D star schema, 3D Pareto front, 3D timeline ribbon, 3D hexagon tiles.
- Merged project shipped as a single zip.

## v8
- Added polyglot sources for Rust, Dart, Go, Kotlin, Ruby (same algorithm). They are NOT measured yet: no compilers were available here. See LANGUAGE_STATUS.md.
- 9 more diagrams (85 total): language status map, 3D language landscape, compiler pipeline, memory hierarchy, thread timelines, tensor slices, git history, cost surface, cluster nodes.

## v7
- 11 more diagrams (76 total): Sankey of training time, BPE vocab growth, entropy curve, residual block, inception module, model-size comparison, 3D block treemap, 3D double helix, 3D LR loss surface, 3D confusion matrix, 3D swiss roll.

## v6
- 10 more 3D diagrams (65 diagrams total): code city, exploded layers, ring pipeline, 3D bar heatmap, clusters, vector field, attention cone, training torus, stacked timeline, knowledge graph.
- Fixed a broken function reference in the diagram list.

## v5
- 10 more diagrams (55 total): GAN, autoencoder, GNN message passing, RL loop, CI test matrix, layered API, event storming, plus 3D stacked layers, two-minima loss, sphere embeddings.

## v4
- 18 more diagrams (45 total): RAG pipeline, model serving, MLOps loop, notebook structure, loss contour map, attention data-flow, CNN feature maps, fault tree, Kanban, OKR goal tree, and 3 more 3D diagrams (clustered columns, dependency tiers, data cube).

## v3
- 9 more diagrams: C4 context, network topology, decision tree for model choice, training-step sequence, 3-set Venn, 3D radial tree, 3D hub-and-spoke, parallel CI Gantt, concept map.
- `verify_outputs.py` checks every PNG opens and is not blank.
- `Makefile` for install / charts / diagrams / verify / clean.

## v2
- `generate_diagrams.py` with 23 diagrams (2D and 3D) and `gallery.html` with search and dark mode.
- Fixed decision-flowchart loop and Sankey label clutter.

## v1
- `generate_charts.py` with 94 charts (2D, 3D, tables, graphs) from the measured CSV tables.
- Notebook, CSV tables, dashboard, and six-language polyglot benchmark.
