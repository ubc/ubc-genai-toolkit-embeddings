/**
 * Integration tests for the fastembed provider.
 *
 * They download real models from Hugging Face into test/.model-cache (git-ignored) the first time
 * they run, so the first run needs network access and takes a little while.
 *
 * The reference vectors in fixtures/fastembed-1.14.4-vectors.json were produced by fastembed 1.14.4
 * (the version this package shipped with before the fastembed update). They let us prove which
 * vectors the upgrade keeps and which it changes.
 */
import path from 'path';
import fs from 'fs';
import { describe, it, expect } from 'vitest';
import { NoopLogger } from 'ubc-genai-toolkit-core';
import { EmbeddingsModule, FastEmbedModel } from '../src';
import legacy from './fixtures/fastembed-1.14.4-vectors.json';

const cacheDir = path.join(__dirname, '.model-cache');
const TIMEOUT = 300_000;

function cosine(a: number[], b: number[]): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i] * b[i];
		na += a[i] * a[i];
		nb += b[i] * b[i];
	}
	return dot / Math.sqrt(na * nb);
}

async function embedWith(model: FastEmbedModel, legacyClsPooling?: boolean): Promise<number[][]> {
	const module = await EmbeddingsModule.create({
		providerType: 'fastembed',
		logger: new NoopLogger(),
		fastembedConfig: { model, cacheDir, showDownloadProgress: false, legacyClsPooling },
	});
	return module.embed(legacy.texts);
}

describe('fastembed provider', () => {
	it(
		'BGESmallENV15 (the default model) produces the same vectors as fastembed 1.14.4',
		async () => {
			const vectors = await embedWith(FastEmbedModel.BGESmallENV15);
			expect(vectors).toHaveLength(legacy.texts.length);
			vectors.forEach((v, i) => {
				expect(v).toHaveLength(384);
				expect(cosine(v, legacy.models.BGESmallENV15[i])).toBeGreaterThan(0.99999);
			});
		},
		TIMEOUT
	);

	it(
		'the default model is BGESmallENV15 when no model is configured',
		async () => {
			const module = await EmbeddingsModule.create({
				providerType: 'fastembed',
				logger: new NoopLogger(),
				fastembedConfig: { cacheDir, showDownloadProgress: false },
			});
			const [v] = await module.embed(legacy.texts[0]);
			expect(cosine(v, legacy.models.BGESmallENV15[0])).toBeGreaterThan(0.99999);
		},
		TIMEOUT
	);

	it(
		'AllMiniLML6V2 vectors differ from fastembed 1.14.4 by default (mean pooling since 1.14.5)',
		async () => {
			const vectors = await embedWith(FastEmbedModel.AllMiniLML6V2);
			vectors.forEach((v, i) => {
				expect(v).toHaveLength(384);
				expect(cosine(v, legacy.models.AllMiniLML6V2[i])).toBeLessThan(0.9);
			});
		},
		TIMEOUT
	);

	it(
		'legacyClsPooling reproduces fastembed 1.14.4 AllMiniLML6V2 vectors',
		async () => {
			const vectors = await embedWith(FastEmbedModel.AllMiniLML6V2, true);
			vectors.forEach((v, i) => {
				expect(cosine(v, legacy.models.AllMiniLML6V2[i])).toBeGreaterThan(0.99999);
			});
		},
		TIMEOUT
	);

	it(
		'legacyClsPooling has no effect on models that always used CLS pooling',
		async () => {
			const vectors = await embedWith(FastEmbedModel.BGESmallENV15, true);
			vectors.forEach((v, i) => {
				expect(cosine(v, legacy.models.BGESmallENV15[i])).toBeGreaterThan(0.99999);
			});
		},
		TIMEOUT
	);

	it(
		'downloads models from Hugging Face into the configured cache directory',
		async () => {
			await embedWith(FastEmbedModel.BGESmallENV15);
			const modelDir = path.join(cacheDir, 'Qdrant_bge-small-en-v1.5-onnx-Q');
			expect(fs.existsSync(path.join(modelDir, 'model_optimized.onnx'))).toBe(true);
			expect(fs.existsSync(path.join(modelDir, 'tokenizer.json'))).toBe(true);
		},
		TIMEOUT
	);

	it('batches large inputs and returns one vector per text, in order', async () => {
		const module = await EmbeddingsModule.create({
			providerType: 'fastembed',
			logger: new NoopLogger(),
			batchSize: 2,
			fastembedConfig: { cacheDir, showDownloadProgress: false },
		});
		const texts = [...legacy.texts, ...legacy.texts];
		const vectors = await module.embed(texts);
		expect(vectors).toHaveLength(texts.length);
		expect(cosine(vectors[0], vectors[3])).toBeGreaterThan(0.999999);
		expect(cosine(vectors[2], legacy.models.BGESmallENV15[2])).toBeGreaterThan(0.99999);
	}, TIMEOUT);

	it('rejects FastEmbedModel.CUSTOM with a configuration error', async () => {
		await expect(
			EmbeddingsModule.create({
				providerType: 'fastembed',
				logger: new NoopLogger(),
				fastembedConfig: { model: FastEmbedModel.CUSTOM, cacheDir },
			})
		).rejects.toThrow(/CUSTOM is not supported/);
	});
});
