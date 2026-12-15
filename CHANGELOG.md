## [1.3.1](https://github.com/gravitee-io/GLiNER4j/compare/1.3.0...1.3.1) (2026-12-15)


### Bug Fixes

* score each batch row on its own schema states in merged exports ([0c8a4c4](https://github.com/gravitee-io/GLiNER4j/commit/0c8a4c4be5292227013f46f88b4d3e70321164cb))

# [1.3.0](https://github.com/gravitee-io/GLiNER4j/compare/1.2.0...1.3.0) (2026-11-05)


### Features

* token usage ([#39](https://github.com/gravitee-io/GLiNER4j/issues/39)) ([19d8932](https://github.com/gravitee-io/GLiNER4j/commit/19d89322ba0eaf9cf3799933618cd6aebe6b26c5))

# [1.2.0](https://github.com/gravitee-io/GLiNER4j/compare/1.1.1...1.2.0) (2026-10-19)


### Features

* gliner2.5-decide - ([#38](https://github.com/gravitee-io/GLiNER4j/issues/38)) ([f0950e3](https://github.com/gravitee-io/GLiNER4j/commit/f0950e3a26bd71da84f117c9ba01d45fbfaa9a55))

## [1.1.1](https://github.com/gravitee-io/GLiNER4j/compare/1.1.0...1.1.1) (2026-09-15)


### Bug Fixes

* llama-only families register as llamacpp and default to it ([#35](https://github.com/gravitee-io/GLiNER4j/issues/35)) ([b5750bc](https://github.com/gravitee-io/GLiNER4j/commit/b5750bc94f698b2cd5097a3bd7f1e1a37d8e5ae2))

# [1.1.0](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0...1.1.0) (2026-09-14)


### Features

* gliner 2.5, streaming gliclass + gliner pii + ggml backend ([#34](https://github.com/gravitee-io/GLiNER4j/issues/34)) ([aecea47](https://github.com/gravitee-io/GLiNER4j/commit/aecea47faadd26e7f1e94915a4f68adb8dcc6446))

# 1.0.0 (2026-08-05)


### Features

* auto-detect execution platform ([#31](https://github.com/gravitee-io/GLiNER4j/issues/31)) ([4a1f9cb](https://github.com/gravitee-io/GLiNER4j/commit/4a1f9cb5081da502ab0478aa9504b72db41483e1))
* **ci-cd:** add CircleCI configuration for build and release workflows ([#19](https://github.com/gravitee-io/GLiNER4j/issues/19)) ([d57390b](https://github.com/gravitee-io/GLiNER4j/commit/d57390b9c380c7f8cb49acac35db71aa56c1c0c1))
* **classifier:** add text classification alongside named entity recognition ([#13](https://github.com/gravitee-io/GLiNER4j/issues/13)) ([e79ba7e](https://github.com/gravitee-io/GLiNER4j/commit/e79ba7edfbaca7d176c83113a413ef810222a9bf))
* **demo:** add interactive chat mode with command switching ([#16](https://github.com/gravitee-io/GLiNER4j/issues/16)) ([73298ed](https://github.com/gravitee-io/GLiNER4j/commit/73298edbec41ea96d8602cc9ba7c130e58c7dc09))
* **extract:** add per-call entity override to extract method ([#3](https://github.com/gravitee-io/GLiNER4j/issues/3)) ([d711b9c](https://github.com/gravitee-io/GLiNER4j/commit/d711b9c9f47428be8676734531da197f23902bfe))
* gliguard support ([#23](https://github.com/gravitee-io/GLiNER4j/issues/23)) ([0d1a20a](https://github.com/gravitee-io/GLiNER4j/commit/0d1a20a9f4bb1b752ea523fc4867df6c1b39488a))
* gliner4j-pii ([#22](https://github.com/gravitee-io/GLiNER4j/issues/22)) ([06d473d](https://github.com/gravitee-io/GLiNER4j/commit/06d473d839a2662127a39f7debdef81bb810b378))
* knowledgator gliner models ([#28](https://github.com/gravitee-io/GLiNER4j/issues/28)) ([fc5dccc](https://github.com/gravitee-io/GLiNER4j/commit/fc5dccc6d1183da37a9dfe3d41a7f0c51a7bc5a3))
* openvino and cuda ([#26](https://github.com/gravitee-io/GLiNER4j/issues/26)) ([08a1be1](https://github.com/gravitee-io/GLiNER4j/commit/08a1be171d4f50c510b39d7c189e50a7c992c69e))
* **perf:** batch processing and ONNX performance improvements ([#6](https://github.com/gravitee-io/GLiNER4j/issues/6)) ([adf4576](https://github.com/gravitee-io/GLiNER4j/commit/adf45760f6756a166f9a8764a9bb0375a3318c96))
* **perf:** optimize ONNX inference pipeline with caching and direct buffers ([#1](https://github.com/gravitee-io/GLiNER4j/issues/1)) ([7e3b73b](https://github.com/gravitee-io/GLiNER4j/commit/7e3b73b6d2a557586b41b17db701bc92ef7a89b8))
* **relation-extraction:** implement relation extraction ([#25](https://github.com/gravitee-io/GLiNER4j/issues/25)) ([40f1356](https://github.com/gravitee-io/GLiNER4j/commit/40f13564f406852fb616faec930ccc5c7c51f44e))
* **schema-extractor:** add JSON structure extraction ([#24](https://github.com/gravitee-io/GLiNER4j/issues/24)) ([00db7da](https://github.com/gravitee-io/GLiNER4j/commit/00db7da833dd933771866d928f74a97054b601f3))
* **schema:** add entity description tokens to schema encoding ([#8](https://github.com/gravitee-io/GLiNER4j/issues/8)) ([c8f0261](https://github.com/gravitee-io/GLiNER4j/commit/c8f0261b50a524a05608d3e581627fd6d0e512d3))
* **telemetry:** add OpenTelemetry instrumentation for classification and extraction metrics ([#17](https://github.com/gravitee-io/GLiNER4j/issues/17)) ([27cb69a](https://github.com/gravitee-io/GLiNER4j/commit/27cb69a229693df6e0a5b7f6f137f3e3dccef4eb))


### Performance Improvements

* **GLiNER2:** ONNX pipeline & inference reliability ([#32](https://github.com/gravitee-io/GLiNER4j/issues/32)) ([73381ec](https://github.com/gravitee-io/GLiNER4j/commit/73381ec0adaf8052bfb6e18db8b503645d6f7268))

# [1.0.0-alpha.9](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.8...1.0.0-alpha.9) (2026-07-22)


### Performance Improvements

* **GLiNER2:** ONNX pipeline & inference reliability ([#32](https://github.com/gravitee-io/GLiNER4j/issues/32)) ([73381ec](https://github.com/gravitee-io/GLiNER4j/commit/73381ec0adaf8052bfb6e18db8b503645d6f7268))

# [1.0.0-alpha.8](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.7...1.0.0-alpha.8) (2026-06-02)


### Features

* auto-detect execution platform ([#31](https://github.com/gravitee-io/GLiNER4j/issues/31)) ([4a1f9cb](https://github.com/gravitee-io/GLiNER4j/commit/4a1f9cb5081da502ab0478aa9504b72db41483e1))

# [1.0.0-alpha.7](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.6...1.0.0-alpha.7) (2026-06-02)


### Features

* knowledgator gliner models ([#28](https://github.com/gravitee-io/GLiNER4j/issues/28)) ([fc5dccc](https://github.com/gravitee-io/GLiNER4j/commit/fc5dccc6d1183da37a9dfe3d41a7f0c51a7bc5a3))

# [1.0.0-alpha.6](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.5...1.0.0-alpha.6) (2026-05-27)


### Features

* openvino and cuda ([#26](https://github.com/gravitee-io/GLiNER4j/issues/26)) ([08a1be1](https://github.com/gravitee-io/GLiNER4j/commit/08a1be171d4f50c510b39d7c189e50a7c992c69e))

# [1.0.0-alpha.5](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.4...1.0.0-alpha.5) (2026-05-26)


### Features

* **relation-extraction:** implement relation extraction ([#25](https://github.com/gravitee-io/GLiNER4j/issues/25)) ([40f1356](https://github.com/gravitee-io/GLiNER4j/commit/40f13564f406852fb616faec930ccc5c7c51f44e))

# [1.0.0-alpha.4](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.3...1.0.0-alpha.4) (2026-05-25)


### Features

* **schema-extractor:** add JSON structure extraction ([#24](https://github.com/gravitee-io/GLiNER4j/issues/24)) ([00db7da](https://github.com/gravitee-io/GLiNER4j/commit/00db7da833dd933771866d928f74a97054b601f3))

# [1.0.0-alpha.3](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.2...1.0.0-alpha.3) (2026-05-25)


### Features

* gliguard support ([#23](https://github.com/gravitee-io/GLiNER4j/issues/23)) ([0d1a20a](https://github.com/gravitee-io/GLiNER4j/commit/0d1a20a9f4bb1b752ea523fc4867df6c1b39488a))

# [1.0.0-alpha.2](https://github.com/gravitee-io/GLiNER4j/compare/1.0.0-alpha.1...1.0.0-alpha.2) (2026-05-25)


### Features

* gliner4j-pii ([#22](https://github.com/gravitee-io/GLiNER4j/issues/22)) ([06d473d](https://github.com/gravitee-io/GLiNER4j/commit/06d473d839a2662127a39f7debdef81bb810b378))

# 1.0.0-alpha.1 (2026-04-10)


### Features

* **ci-cd:** add CircleCI configuration for build and release workflows ([#19](https://github.com/gravitee-io/GLiNER4j/issues/19)) ([d57390b](https://github.com/gravitee-io/GLiNER4j/commit/d57390b9c380c7f8cb49acac35db71aa56c1c0c1))
* **classifier:** add text classification alongside named entity recognition ([#13](https://github.com/gravitee-io/GLiNER4j/issues/13)) ([e79ba7e](https://github.com/gravitee-io/GLiNER4j/commit/e79ba7edfbaca7d176c83113a413ef810222a9bf))
* **demo:** add interactive chat mode with command switching ([#16](https://github.com/gravitee-io/GLiNER4j/issues/16)) ([73298ed](https://github.com/gravitee-io/GLiNER4j/commit/73298edbec41ea96d8602cc9ba7c130e58c7dc09))
* **extract:** add per-call entity override to extract method ([#3](https://github.com/gravitee-io/GLiNER4j/issues/3)) ([d711b9c](https://github.com/gravitee-io/GLiNER4j/commit/d711b9c9f47428be8676734531da197f23902bfe))
* **perf:** batch processing and ONNX performance improvements ([#6](https://github.com/gravitee-io/GLiNER4j/issues/6)) ([adf4576](https://github.com/gravitee-io/GLiNER4j/commit/adf45760f6756a166f9a8764a9bb0375a3318c96))
* **perf:** optimize ONNX inference pipeline with caching and direct buffers ([#1](https://github.com/gravitee-io/GLiNER4j/issues/1)) ([7e3b73b](https://github.com/gravitee-io/GLiNER4j/commit/7e3b73b6d2a557586b41b17db701bc92ef7a89b8))
* **schema:** add entity description tokens to schema encoding ([#8](https://github.com/gravitee-io/GLiNER4j/issues/8)) ([c8f0261](https://github.com/gravitee-io/GLiNER4j/commit/c8f0261b50a524a05608d3e581627fd6d0e512d3))
* **telemetry:** add OpenTelemetry instrumentation for classification and extraction metrics ([#17](https://github.com/gravitee-io/GLiNER4j/issues/17)) ([27cb69a](https://github.com/gravitee-io/GLiNER4j/commit/27cb69a229693df6e0a5b7f6f137f3e3dccef4eb))
