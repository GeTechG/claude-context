// remove-code-from-the-index: the index is one prose collection per version,
// embedded by one embedder. Covers:
//   1) the name (`hybrid<seg>_prose_<hash>`, the split layout's prose name, so a
//      version built before the change is served from its prose collection);
//   2) a second (prose) embedder is refused;
//   3) index state (has, search, clear) is the one collection;
//   4) a code file is walked but yields no chunk; fenced code in markdown stays
//      a `code_example`; an insert of any other content type is refused.

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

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

function makeVectorDb(): jest.Mocked<VectorDatabase> {
    return {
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
    };
}

function makeCtx(vdb: jest.Mocked<VectorDatabase> = makeVectorDb()): Context {
    return new Context({ embedding: new TestEmbedding(), vectorDatabase: vdb });
}

const ENV = ['SPLIT_COLLECTIONS', 'COLLECTION_VERSION', 'HYBRID_MODE', 'CHUNK_CONTEXT_HEADER'];
const saved: Record<string, string | undefined> = {};
beforeEach(() => {
    for (const name of ENV) { saved[name] = process.env[name]; delete process.env[name]; }
});
afterEach(() => {
    for (const [name, value] of Object.entries(saved)) {
        if (value === undefined) delete process.env[name];
        else process.env[name] = value;
    }
});

describe('one prose collection per version', () => {
    it('is named hybrid<seg>_prose_<hash>', () => {
        process.env.COLLECTION_VERSION = 'v8x0';
        const ctx = makeCtx();
        expect(ctx.getCollectionName('/path/to/codebase')).toMatch(/^hybrid_v8x0_prose_[0-9a-f]{8}$/);
        expect(ctx.collectionsOf('/path/to/codebase')).toEqual([ctx.getCollectionName('/path/to/codebase')]);
    });

    it('SPLIT_COLLECTIONS no longer matters: the name is the same either way', () => {
        process.env.COLLECTION_VERSION = 'v6';
        const unset = makeCtx().getCollectionName('/p');
        process.env.SPLIT_COLLECTIONS = 'true';
        expect(makeCtx().getCollectionName('/p')).toBe(unset);
        process.env.SPLIT_COLLECTIONS = 'false';
        expect(makeCtx().getCollectionName('/p')).toBe(unset);
    });

    it('the address helper of the two-collection layout is gone', () => {
        const ctx = makeCtx() as any;
        expect(ctx.getCollectionAddress).toBeUndefined();
        expect(ctx.resolveChunkCollection).toBeUndefined();
    });

    it('the name is byte-stable for one path and env', () => {
        process.env.COLLECTION_VERSION = 'v3';
        const ctx = makeCtx();
        expect(ctx.getCollectionName('/some/path/abc')).toBe(ctx.getCollectionName('/some/path/abc'));
    });
});

describe('one embedder', () => {
    it('a separate prose embedder is refused', () => {
        expect(() => new Context({ embedding: new TestEmbedding(), proseEmbedding: new TestEmbedding() as any, vectorDatabase: makeVectorDb() } as any))
            .toThrow(/proseEmbedding is not accepted/);
    });

    it('the collection is created with the one embedder, its model and dimension recorded', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb) as any;
        await ctx.prepareCollection('/cb');
        expect(vdb.createHybridCollection).toHaveBeenCalledTimes(1);
        const [name, dim, description] = vdb.createHybridCollection.mock.calls[0];
        expect(name).toBe(ctx.getCollectionName('/cb'));
        expect(dim).toBe(3);
        expect(description).toBe('codebasePath:/cb;dense_model:test;dense_dim:3');
    });
});

describe('index state is the one collection', () => {
    it('present answers indexed; absent answers not indexed', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb);
        const name = ctx.getCollectionName('/path/to/codebase');
        vdb.hasCollection.mockImplementation(async (n: string) => n === name);
        expect(await ctx.hasIndex('/path/to/codebase')).toBe(true);
        vdb.hasCollection.mockResolvedValue(false);
        expect(await ctx.hasIndex('/path/to/codebase')).toBe(false);
    });

    it('a search reads the prose collection only, through one pool', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb);
        const name = ctx.getCollectionName('/path/to/codebase');
        vdb.hasCollection.mockImplementation(async (n: string) => n === name);
        await ctx.semanticSearch('/path/to/codebase', 'Reflect.field', 5, 0.5);
        expect(vdb.hybridSearch).toHaveBeenCalledTimes(1);
        expect(vdb.hybridSearch.mock.calls[0][0]).toBe(name);
    });

    it('a search without the collection answers [] and queries nothing', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb);
        expect(await ctx.semanticSearch('/path/to/codebase', 'anything', 5, 0.5)).toEqual([]);
        expect(vdb.hybridSearch).not.toHaveBeenCalled();
    });

    it('clearing an index drops the collection', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb);
        vdb.hasCollection.mockResolvedValue(true);
        await ctx.clearIndex(fs.mkdtempSync(path.join(os.tmpdir(), 'prose-only-clear-')));
        expect(vdb.dropCollection).toHaveBeenCalledTimes(1);
    });
});

describe('code files are walked, not chunked', () => {
    let root: string;
    beforeEach(() => {
        root = fs.mkdtempSync(path.join(os.tmpdir(), 'prose-only-'));
        fs.mkdirSync(path.join(root, 'std'));
        fs.writeFileSync(path.join(root, 'std', 'Reflect.hx'), 'class Reflect {\n    public static function field(o:Dynamic, f:String):Dynamic { return null; }\n}\n');
        fs.writeFileSync(path.join(root, 'guide.md'), '# Reflection\n\nUse `Reflect.field` to read a field.\n\n```haxe\nReflect.field(o, "x");\n```\n');
    });
    afterEach(() => fs.rmSync(root, { recursive: true, force: true }));

    it('the indexer inserts only doc and code_example rows, none from the code file', async () => {
        const vdb = makeVectorDb();
        const ctx = makeCtx(vdb);
        const result = await ctx.indexCodebase(root);
        expect(result.indexedFiles).toBe(2); // both files walked
        const rows = vdb.insertHybrid.mock.calls.flatMap((c: any[]) => c[1]);
        expect(rows.length).toBeGreaterThan(0);
        expect(new Set(rows.map((r: any) => r.content_type))).toEqual(new Set(['doc', 'code_example']));
        expect(rows.every((r: any) => r.relativePath === 'guide.md')).toBe(true);
        expect(vdb.insertHybrid.mock.calls.every((c: any[]) => c[0] === ctx.getCollectionName(root))).toBe(true);
    });

    it('the chunk set a context file is generated over is the prose chunks', async () => {
        const ctx = makeCtx();
        const rows = await ctx.splitForChunkContexts(root);
        expect(rows.length).toBeGreaterThan(0);
        expect(rows.every((r) => r.relativePath === 'guide.md')).toBe(true);
    });

    it('an insert of a code chunk is refused', async () => {
        const ctx = makeCtx() as any;
        await expect(ctx.processChunkBatch([{ content: 'x', metadata: { filePath: path.join(root, 'std', 'Reflect.hx'), startLine: 1, endLine: 1, language: 'haxe', content_type: 'code' } }], root))
            .rejects.toThrow(/refusing to insert a code chunk/);
    });
});
