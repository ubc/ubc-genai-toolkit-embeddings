# UBC GenAI Toolkit - Embeddings Module

## Overview

This module provides a standardized interface for generating text embeddings. It uses the Facade pattern to simplify the process of creating vector representations of text, which are essential for tasks like semantic search, retrieval-augmented generation (RAG), and text clustering.

It supports two providers:

-   **`fastembed`**: generates embeddings locally with [fastembed](https://github.com/Anush008/fastembed-js). Models are downloaded from Hugging Face on first use and cached on disk.
-   **`ubc-genai-toolkit-llm`**: generates embeddings through an LLM provider (OpenAI, Ollama, the UBC LLM sandbox/proxy, …) using `ubc-genai-toolkit-llm`.

## Installation

```bash
npm install ubc-genai-toolkit-embeddings ubc-genai-toolkit-core
```

To use the `fastembed` provider, install fastembed as well:

```bash
npm install fastembed
```

fastembed is an optional peer dependency: it brings a native ONNX runtime, so it is only installed by apps that ask for it, and only loaded when the `fastembed` provider is created. Apps that embed through `ubc-genai-toolkit-llm` don't need it.

Requires Node.js 18 or later.

## Core Concepts

-   **`EmbeddingsModule`**: The main class. Create it with the async `EmbeddingsModule.create(config)`.
-   **`EmbeddingsConfig`**: Configuration: the provider type, provider-specific settings, a logger and the batch size.
-   **`embed(texts)`**: Takes a string or an array of strings and resolves to an array of vectors (`number[][]`), one per input text, in order.

## Usage

### Local embeddings with fastembed

```typescript
import { EmbeddingsModule, FastEmbedModel } from 'ubc-genai-toolkit-embeddings';
import { ConsoleLogger } from 'ubc-genai-toolkit-core';

const embeddings = await EmbeddingsModule.create({
	providerType: 'fastembed',
	logger: new ConsoleLogger('Embeddings'),
	fastembedConfig: {
		model: FastEmbedModel.BGESmallENV15, // the default; 384 dimensions
		cacheDir: '/var/cache/my-app/models', // defaults to ./local_cache
		showDownloadProgress: false,
	},
});

const [vector] = await embeddings.embed('This is a test sentence.');
const vectors = await embeddings.embed(['First document.', 'Second document.']);
```

### Embeddings through an LLM provider

```typescript
const embeddings = await EmbeddingsModule.create({
	providerType: 'ubc-genai-toolkit-llm',
	logger: new ConsoleLogger('Embeddings'),
	llmConfig: {
		provider: 'ollama',
		endpoint: 'http://localhost:11434',
		defaultModel: 'llama3.1', // required by the Ollama provider
		embeddingModel: 'nomic-embed-text',
	},
});
```

## Upgrading from 0.2.1

fastembed is no longer installed with this package. If you use the `fastembed` provider, add it to your app with `npm install fastembed`; without it, `EmbeddingsModule.create` fails with a message saying so. Nothing changes for the `ubc-genai-toolkit-llm` provider.

`FastEmbedModel` is now this package's own enum, with the same names and values as fastembed's `EmbeddingModel`. Import it from this package rather than from fastembed.

## Upgrading to 0.2.1 / 0.1.2

These releases update fastembed. Older fastembed versions download models from a Google Cloud Storage location that now returns HTTP 403, so on a host without a cached model they can no longer initialise the `fastembed` provider at all.

What changes for you:

-   **Models now download from Hugging Face** (`huggingface.co` and its CDN). If your servers restrict outbound traffic, allow those hosts. The cache layout changes too, so each model is downloaded once more on first start, for example into `local_cache/Qdrant_bge-small-en-v1.5-onnx-Q`. You can delete old `local_cache/fast-*` folders.
-   **`BGESmallENV15` (the default) and the other BGE models produce the same vectors as before.** No re-indexing is needed.
-   **`AllMiniLML6V2` and `MLE5Large` produce different vectors** because fastembed changed their pooling. If you already have a vector index built with one of these models, set `legacyClsPooling: true` to keep producing compatible vectors:

    ```typescript
    fastembedConfig: { model: FastEmbedModel.AllMiniLML6V2, legacyClsPooling: true }
    ```

    You can then re-index with the new pooling at your own pace and remove the option afterwards. Do not mix vectors from both settings in one collection.

Note that this applies to any fastembed upgrade, including a plain `npm update`, because fastembed made the change in a patch release (1.14.5).

## Error Handling

The module uses the common error types from `ubc-genai-toolkit-core`. Failures while initialising a provider (including invalid provider settings) and while embedding are thrown as an `APIError` whose message describes the cause.
