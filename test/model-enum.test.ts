/**
 * FastEmbedModel is this package's own copy of fastembed's EmbeddingModel, so that importing the
 * package doesn't load fastembed. This keeps the copy in step with the installed fastembed.
 */
import { describe, it, expect } from 'vitest';
import { EmbeddingModel } from 'fastembed';
import { FastEmbedModel } from '../src';

describe('FastEmbedModel', () => {
	it("has the same names and values as fastembed's EmbeddingModel", () => {
		expect({ ...FastEmbedModel }).toEqual({ ...EmbeddingModel });
	});
});
