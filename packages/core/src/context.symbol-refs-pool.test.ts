// rag-symbol-refs-lsp-pool: integration tests for the Context.runSymbolRefsPoolForSubject
// wiring + getter shapes. Mocks the Serena LSP client and the Milvus query
// surface — exercises only the activation gates, env getters and the
// Context-side glue.

import { Context } from './context';
import { Embedding, EmbeddingVector } from './embedding';
import { VectorDatabase } from './vectordb';

class TestEmbedding extends Embedding {
    protected maxTokens = 8192;
    async detectDimension(): Promise<number> { return 3; }
    async embed(_text: string): Promise<EmbeddingVector> {
        return { vector: [1, 0, 0], dimension: 3 };
    }
    async embedBatch(texts: string[]): Promise<EmbeddingVector[]> {
        return texts.map(() => ({ vector: [1, 0, 0], dimension: 3 }));
    }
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

function makeCtx(): Context {
    return new Context({
        embedding: new TestEmbedding(),
        vectorDatabase: createVectorDatabase(),
    });
}

const SAVED_KEYS = [
    'SYMBOL_REFS_POOL',
    'SYMBOL_REFS_POOL_WEIGHT',
    'SYMBOL_REFS_LSP_BASE_URL',
    'SYMBOL_REFS_LSP_TIMEOUT_MS',
    'SYMBOL_REFS_MAX_REFERENCES',
    'SYMBOL_REFS_MAX_IMPLEMENTATIONS',
    'SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE',
];

describe('Context — symbol-refs-pool env getters', () => {
    let saved: Record<string, string | undefined> = {};
    beforeEach(() => {
        saved = {};
        for (const k of SAVED_KEYS) { saved[k] = process.env[k]; delete process.env[k]; }
    });
    afterEach(() => {
        for (const k of SAVED_KEYS) {
            if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
        }
    });

    it('defaults: pool off, weight 1.0, timeout 1500, refs/impls 20/10', () => {
        const ctx = makeCtx() as any;
        expect(ctx.getSymbolRefsPool()).toBe(false);
        expect(ctx.getSymbolRefsPoolWeight()).toBe(1.0);
        expect(ctx.getSymbolRefsLspTimeoutMs()).toBe(1500);
        expect(ctx.getSymbolRefsMaxReferences()).toBe(20);
        expect(ctx.getSymbolRefsMaxImplementations()).toBe(10);
        expect(ctx.getSymbolRefsLspBaseUrl()).toBeUndefined();
    });

    it('reads SYMBOL_REFS_POOL=true and clamps weight to [0, 3]', () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        process.env.SYMBOL_REFS_POOL_WEIGHT = '5.0';
        const ctx = makeCtx() as any;
        expect(ctx.getSymbolRefsPool()).toBe(true);
        expect(ctx.getSymbolRefsPoolWeight()).toBe(3.0);
    });

    it('rejects negative weight by falling back to default', () => {
        process.env.SYMBOL_REFS_POOL_WEIGHT = '-1';
        const ctx = makeCtx() as any;
        expect(ctx.getSymbolRefsPoolWeight()).toBe(1.0);
    });

    // local-rag #64, shipped by ship-the-reference-expansion-bound: the
    // frequency policy is a POSITION in the corpus's own document-frequency
    // distribution. Unset and empty resolve to the SHIPPED default — the bound
    // is on — and an invalid value warns and resolves to the default too:
    // garbage must not fail open to unbounded expansion. Explicit `0` stays
    // the pre-#64 behaviour, by decision.
    it('reads SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE: unset/invalid fall to the shipped default, 0 disables', () => {
        const ctx = makeCtx() as any;
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(Context.DEFAULT_SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE);
        expect(Context.DEFAULT_SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE).toBe(0.995);
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = '0.999';
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(0.999);
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = '';
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(0.995);
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = '0';
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(0);
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = '7';
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(0.995);
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = 'nonsense';
        expect(ctx.getSymbolRefsMaxSymbolFrequencyQuantile()).toBe(0.995);
    });

    it('a corpus with no frequency artifact yields an absent gate: no bound, every frequency unknown', () => {
        const ctx = makeCtx() as any;
        process.env.SYMBOL_REFS_MAX_SYMBOL_FREQUENCY_QUANTILE = '0.999';
        const gate = ctx.getSymbolFrequencyGate('/no/such/codebase');
        expect(gate.source).toBe('absent');
        expect(gate.boundDocuments).toBeNull();
        expect(gate.frequencyOf('offset')).toBeNull();
        expect(gate.atOrAboveBound('offset')).toBe(false);
    });

    it('honours SYMBOL_REFS_LSP_BASE_URL override', () => {
        process.env.SYMBOL_REFS_LSP_BASE_URL = 'http://daemon:9999';
        const ctx = makeCtx() as any;
        expect(ctx.getSymbolRefsLspBaseUrl()).toBe('http://daemon:9999');
    });
});

describe('Context.runSymbolRefsPoolForSubject — activation gates', () => {
    let saved: Record<string, string | undefined> = {};
    beforeEach(() => {
        saved = {};
        for (const k of SAVED_KEYS) { saved[k] = process.env[k]; delete process.env[k]; }
    });
    afterEach(() => {
        for (const k of SAVED_KEYS) {
            if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
        }
    });

    function withVocab(ctx: any, vocab: Set<string>): void {
        ctx.symbolVocabCache.set('/codebase', vocab as ReadonlySet<string>);
    }

    function stubLsp(ctx: any, lsp: { findSymbol: any; findReferencingSymbols: any; findImplementations: any }): void {
        ctx.symbolRefsLspClient = lsp;
    }

    it('returns [] when SYMBOL_REFS_POOL is unset (default off)', async () => {
        const ctx = makeCtx() as any;
        const out = await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out).toEqual([]);
    });

    it('returns [] when codeSignal is false', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        const out = await ctx.runSymbolRefsPoolForSubject('how can i open a file', { codeSignal: false, docSignal: true }, '/codebase', 'col');
        expect(out).toEqual([]);
    });

    it('returns [] when query parses neither as qualified name nor as single-vocab symbol', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['Bytes']));
        const out = await ctx.runSymbolRefsPoolForSubject('do thing now', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out).toEqual([]);
    });

    it('returns [] when qualified-name className is missing from vocab', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['SomethingElse']));
        const out = await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out).toEqual([]);
    });

    it('invokes runSymbolRefsPool when qualified-name + vocab + codeSignal align', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['Bytes', 'toString']));
        const lsp = {
            findSymbol: jest.fn(async () => []),
            findReferencingSymbols: jest.fn(async () => []),
            findImplementations: jest.fn(async () => []),
        };
        stubLsp(ctx, lsp);
        const dbQuery = (ctx.vectorDatabase.query as jest.Mock);
        // Declaration lookup → 1 chunk; hydration → same chunk.
        dbQuery.mockImplementation(async (_col: string, filter: string) => {
            if (/symbol_name == "Bytes"/.test(filter)) return [{ id: 'c1', relativePath: 'std/Bytes.hx' }];
            if (filter.startsWith('id in')) return [{ id: 'c1', relativePath: 'std/Bytes.hx', startLine: 0, endLine: 5, content: 'x', metadata: '{}' }];
            return [];
        });
        const out = await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out.length).toBe(1);
        expect(lsp.findReferencingSymbols).toHaveBeenCalledWith('Bytes/toString', 'std/Bytes.hx', 20);
    });

    it('invokes runSymbolRefsPool with single-symbol parse when no qualifier present', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['BytesBuffer']));
        const lsp = {
            findSymbol: jest.fn(async () => []),
            findReferencingSymbols: jest.fn(async () => []),
            findImplementations: jest.fn(async () => []),
        };
        stubLsp(ctx, lsp);
        const dbQuery = (ctx.vectorDatabase.query as jest.Mock);
        dbQuery.mockImplementation(async (_col: string, filter: string) => {
            if (/symbol_name == "BytesBuffer"/.test(filter)) return [{ id: 'cb', relativePath: 'std/BytesBuffer.hx' }];
            if (filter.startsWith('id in')) return [{ id: 'cb', relativePath: 'std/BytesBuffer.hx', metadata: '{}' }];
            return [];
        });
        await ctx.runSymbolRefsPoolForSubject('how to use BytesBuffer', { codeSignal: true, docSignal: true }, '/codebase', 'col');
        expect(lsp.findReferencingSymbols).toHaveBeenCalledWith('BytesBuffer', 'std/BytesBuffer.hx', 20);
    });

    // extension-filter-holds-for-every-result: the scope given to the Context
    // glue reaches the pool's hydration query.
    it('hands the caller scope through to the hydration query', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['Bytes', 'toString']));
        stubLsp(ctx, {
            findSymbol: jest.fn(async () => []),
            findReferencingSymbols: jest.fn(async () => []),
            findImplementations: jest.fn(async () => []),
        });
        const dbQuery = (ctx.vectorDatabase.query as jest.Mock);
        dbQuery.mockImplementation(async (_col: string, filter: string) => {
            if (/symbol_name == "Bytes"/.test(filter)) return [{ id: 'cb', relativePath: 'std/Bytes.hx' }];
            if (filter.startsWith('id in')) return [{ id: 'cb', relativePath: 'std/Bytes.hx', metadata: '{}' }];
            return [];
        });
        const scope = `fileExtension in ['.hx']`;
        await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col', scope);
        const hydration = dbQuery.mock.calls.map((c: any[]) => c[1] as string).filter((f) => f.startsWith('id in'));
        expect(hydration).toEqual([`id in ["cb"] and (${scope})`]);
    });

    // local-rag #85 review: the latch must fail the ACTIVATION, not the query.
    // `symbolRefsPoolPromise` is the only one of the four pools that enters the
    // caller's `Promise.all` without a `.catch()` of its own — the other three
    // each carry one — so anything that escapes this method fails the whole
    // hybrid search rather than costing it one channel. A latch that traded a
    // leaked transport for a lost answer would be a worse bargain than the leak.
    it('degrades to a no-op rather than failing the query when the engine has been released', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['Bytes', 'toString']));
        await ctx.close();
        const out = await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out).toEqual([]);
        // And it really was the latch that stopped it, not an activation gate:
        // the creator still refuses.
        expect(() => ctx.getOrCreateSymbolRefsLspClient()).toThrow(/closed/i);
    });

    it('returns [] without throwing when runSymbolRefsPool internals reject', async () => {
        process.env.SYMBOL_REFS_POOL = 'true';
        const ctx = makeCtx() as any;
        withVocab(ctx, new Set(['Bytes', 'toString']));
        stubLsp(ctx, {
            findSymbol: jest.fn(async () => { throw new Error('LSP totally down'); }),
            findReferencingSymbols: jest.fn(async () => []),
            findImplementations: jest.fn(async () => []),
        });
        const out = await ctx.runSymbolRefsPoolForSubject('Bytes.toString', { codeSignal: true, docSignal: false }, '/codebase', 'col');
        expect(out).toEqual([]);
    });
});

// local-rag #66: the engine publishes a disposal for the clients it created.
// Before it existed, the only way to close the symbol-refs client was to reach
// into the private field the pool assigns — a name a rebuild can rename with no
// signal to any embedder — and every embedder that did not know the name leaked
// the MCP session and kept a never-settling SSE `GET` holding the event loop.
describe('Context — close (local-rag #66)', () => {
    it('closes the client the symbol-refs pool created, through the engine\'s own creator', async () => {
        const ctx = makeCtx() as any;
        const client = ctx.getOrCreateSymbolRefsLspClient();
        expect(ctx.symbolRefsLspClient).toBe(client);
        const closed = jest.spyOn(client, 'close');
        await ctx.close();
        expect(closed).toHaveBeenCalledTimes(1);
        // The reference is dropped, so nothing can hand a closed client out again.
        expect(ctx.symbolRefsLspClient).toBeNull();
    });

    // local-rag #85: this used to assert the opposite — that a later activation
    // got a fresh client — and that reusability is exactly what made `close()`
    // unsafe as published API. A call in flight when it ran is not abandoned, so
    // it retries; the retry re-creates a client; and the never-settling SSE GET
    // behind the new transport holds the host's event loop with no reference left
    // that could close it. #63, through the method that fixed it.
    it('is idempotent, and latches: nothing re-activates a released engine', async () => {
        const ctx = makeCtx() as any;
        const first = ctx.getOrCreateSymbolRefsLspClient();
        const closed = jest.spyOn(first, 'close');
        await ctx.close();
        await ctx.close();
        expect(closed).toHaveBeenCalledTimes(1);
        expect(() => ctx.getOrCreateSymbolRefsLspClient()).toThrow(/closed/i);
        expect(ctx.symbolRefsLspClient).toBeNull();
    });

    it('latches even when the pool never activated, so a released engine opens nothing', async () => {
        const ctx = makeCtx() as any;
        await ctx.close();
        expect(() => ctx.getOrCreateSymbolRefsLspClient()).toThrow(/closed/i);
        expect(ctx.symbolRefsLspClient).toBeNull();
    });

    it('is safe when the pool never activated, and leaves the caller\'s handles alone', async () => {
        const database = createVectorDatabase();
        const ctx = new Context({ embedding: new TestEmbedding(), vectorDatabase: database }) as any;
        await expect(ctx.close()).resolves.toBeUndefined();
        expect(ctx.symbolRefsLspClient).toBeNull();
        // The vector database and the embedder were handed in by the caller and
        // may be shared; disposal of the engine must not touch them.
        for (const method of Object.values(database)) expect(method).not.toHaveBeenCalled();
    });
});
