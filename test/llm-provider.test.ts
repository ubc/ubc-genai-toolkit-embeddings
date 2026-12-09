/**
 * Tests for the 'ubc-genai-toolkit-llm' provider path, using a local stub of Ollama's
 * /api/embed endpoint on 127.0.0.1 (no real model or network needed).
 */
import http from 'http';
import { AddressInfo } from 'net';
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { NoopLogger } from 'ubc-genai-toolkit-core';
import { EmbeddingsModule } from '../src';

let server: http.Server;
let endpoint: string;
const requests: Array<{ model: string; input: string[] }> = [];

beforeAll(async () => {
	server = http.createServer((req, res) => {
		let body = '';
		req.on('data', (c) => (body += c));
		req.on('end', () => {
			if (req.method === 'POST' && req.url === '/api/embed') {
				const parsed = JSON.parse(body) as { model: string; input: string[] };
				requests.push(parsed);
				// A deterministic fake vector per text: [length, index].
				const embeddings = parsed.input.map((t, i) => [t.length, i]);
				res.writeHead(200, { 'Content-Type': 'application/json' });
				res.end(JSON.stringify({ model: parsed.model, embeddings }));
				return;
			}
			res.writeHead(404);
			res.end();
		});
	});
	await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
	endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(async () => {
	await new Promise<void>((resolve) => server.close(() => resolve()));
});

describe('ubc-genai-toolkit-llm provider', () => {
	it('embeds through the LLM module, in batches, preserving order', async () => {
		requests.length = 0;
		const module = await EmbeddingsModule.create({
			providerType: 'ubc-genai-toolkit-llm',
			logger: new NoopLogger(),
			batchSize: 2,
			llmConfig: { provider: 'ollama', endpoint, defaultModel: 'llama3.1', embeddingModel: 'nomic-embed-text' },
		});
		const vectors = await module.embed(['a', 'bb', 'ccc']);
		expect(vectors).toEqual([
			[1, 0],
			[2, 1],
			[3, 0],
		]);
		expect(requests.map((r) => r.input)).toEqual([['a', 'bb'], ['ccc']]);
		expect(requests.every((r) => r.model === 'nomic-embed-text')).toBe(true);
	});

	it('requires llmConfig', async () => {
		await expect(
			EmbeddingsModule.create({ providerType: 'ubc-genai-toolkit-llm', logger: new NoopLogger() })
		).rejects.toThrow(/llmConfig is required/);
	});
});

describe('configuration', () => {
	it('rejects an unknown provider type', async () => {
		await expect(
			EmbeddingsModule.create({ providerType: 'nope' as never, logger: new NoopLogger() })
		).rejects.toThrow(/Invalid providerType/);
	});
});
