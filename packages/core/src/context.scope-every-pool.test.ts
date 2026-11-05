// extension-filter-holds-for-every-result: the caller's scope (categories /
// extensions) reaches every row source: the doc pool and the id fetch.

import { Context } from './context';
import { Embedding, EmbeddingVector } from './embedding';
import { VectorDatabase } from './vectordb';

class TestEmbedding extends Embedding {
    protected maxTokens = 8192;
    async detectDimension(): Promise<number> { return 3; }
    async embed(_text: string): Promise<EmbeddingVector> { return { vector: [1, 0, 0], dimension: 3 }; }
    async embedBatch(texts: string[]): Promise<EmbeddingVector[]> { return texts.map(() => ({ vector: [1, 0, 0], dimension: 3 })); }
    getDimension(): number { return 3; }
    getProvider(): string { return 'test'; }
}

const createVectorDatabase = (): jest.Mocked<VectorDatabase> => ({
    createCollection: jest.fn().mockResolvedValue(undefined),
    createHybridCollection: jest.fn().mockResolvedValue(undefined),
    dropCollection: jest.fn().mockResolvedValue(undefined),
    hasCollection: jest.fn().mockResolvedValue(false),
    listCollections: jest.fn().mockResolvedValue([]),
    insert: jest.fn().mockResolvedValue(undefined),
    insertHybrid: jest.fn().mockResolvedValue(undefined),
    search: jest.fn().mockResolvedValue([]),
    hybridSearch: jest.fn().mockResolvedValue([]),
    delete: jest.fn().mockResolvedValue(undefined),
    query: jest.fn().mockResolvedValue([]),
    getCollectionDescription: jest.fn().mockResolvedValue(''),
    checkCollectionLimit: jest.fn().mockResolvedValue(true),
    getCollectionRowCount: jest.fn().mockResolvedValue(0),
});

const SCOPE = `relativePath like "godot/%" and fileExtension in ['.xml']`;

describe('the caller scope holds for every row source', () => {
    const run = async (scope: string | undefined) => {
        const vectorDatabase = createVectorDatabase();
        const ctx = new Context({ embedding: new TestEmbedding(), vectorDatabase }) as any;
        await ctx.runSubjectHybridPipeline('Camera2D limit_smoothed', [], 'col', scope, 5, 5);
        return vectorDatabase.hybridSearch.mock.calls.map((c: any[]) => c[2]?.filterExpr as string | undefined);
    };

    it('the doc pool, the only pool, receives the scope', async () => {
        const filters = await run(SCOPE);
        expect(filters).toEqual([`(${SCOPE})`]);
    });

    it('no scope: the doc pool runs unfiltered', async () => {
        expect(await run(undefined)).toEqual([undefined]);
    });

    it('an id fetch (prose-graph expansion) carries the scope', async () => {
        const vectorDatabase = createVectorDatabase();
        const ctx = new Context({ embedding: new TestEmbedding(), vectorDatabase }) as any;
        await ctx.fetchChunksByIds('/cb', ['chunk_a'], SCOPE);
        await ctx.fetchChunksByIds('/cb', ['chunk_a']);
        const [scoped, plain] = vectorDatabase.query.mock.calls.map((c: any[]) => c[1]);
        expect(scoped).toBe(`id in ["chunk_a"] and (${SCOPE})`);
        expect(plain).toBe('id in ["chunk_a"]');
        await ctx.fetchChunksByIds('/cb', ['chunk_a'], '  ');
        expect(vectorDatabase.query.mock.calls[2][1]).toBe('id in ["chunk_a"]');
    });
});
