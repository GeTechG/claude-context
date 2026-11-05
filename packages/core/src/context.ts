import { classDocXmlToMarkdownWithLines, XmlLineSpan } from './enrichment/class-doc-xml';
import {
    Splitter,
    CodeChunk,
    AstCodeSplitter,
    enforceChunkByteLimit,
    MILVUS_CONTENT_MAX_BYTES
} from './splitter';
import {
    Embedding,
    EmbeddingVector,
    OpenAIEmbedding
} from './embedding';
import {
    VectorDatabase,
    VectorDocument,
    VectorSearchResult,
    HybridSearchRequest,
    HybridSearchResult,
    RerankStrategy,
    InsertResult
} from './vectordb';
import { SemanticSearchResult } from './types';
import { envManager } from './utils/env-manager';
import {
    ChunkContextHeaderMode,
    ChunkContextFile,
    INDEX_TEXT_MAX_BYTES,
    resolveChunkContextHeaderMode,
    describeWithHeaderMode,
    headerModeFromDescription,
    buildChunkContextHeader,
    withChunkContextHeader,
    truncateUtf8,
    loadChunkContextFile,
    assertChunkContextCoverage,
    resolveChunkContextFilePath,
} from './utils/chunk-context-header';
import { classifyQuery, weightsForIntent } from './search/query-classifier';
import { routeQuery, ChannelWeights, QueryShape } from './search/query-router';
import { ProseGraphIndex, collectProseGraphCandidateIds } from './search/prose-graph-expansion';
import { applyRewriting, RewriteFlags, RewriteResult } from './search/query-rewrite';
import { demoteProseOutsideNamedFamilies, NamedFamilyResolver, NamedFamilyDemotion } from './search/named-family-demotion';
import { isRelationalQuery } from './search/relational-query';
import { Reranker } from './reranker';
import * as fs from 'fs';
import * as path from 'path';
import * as crypto from 'crypto';
import { FileSynchronizer } from './sync/synchronizer';

/**
 * #19: an insert now reports the rows the vector database refused instead of
 * throwing the whole batch away. Alternative VectorDatabase implementations
 * (and the test doubles) still return void — nothing reported is nothing lost.
 */
function droppedCount(result: InsertResult | void): number {
    return result && Array.isArray(result.dropped) ? result.dropped.length : 0;
}

function parseHeadingPath(raw: string | undefined): string[] | undefined {
    if (!raw) return undefined;
    try {
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed.map(String) : undefined;
    } catch {
        return undefined;
    }
}

// rag-graph-layer Phase 1.3: stored array fields are JSON-encoded VarChar
// columns; decode on the way out. Returns undefined if missing/malformed.
function parseStringArray(raw: string | undefined): string[] | undefined {
    if (!raw) return undefined;
    try {
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return undefined;
        const cleaned = parsed
            .filter((s): s is string => typeof s === 'string' && s.length > 0);
        return cleaned.length > 0 ? cleaned : undefined;
    } catch {
        return undefined;
    }
}

// remove-code-from-the-index (D2): the only content types the index holds. A code file is
// walked (the snapshot lists it, for the symbol table) but never chunked, and an insert of
// any other type is refused rather than written into the prose collection.
const PROSE_CONTENT_TYPES = new Set(['doc', 'code_example']);
// The languages a file is split for: markdown and reStructuredText, and XML that renders as a
// class reference (any other XML is skipped in `splitFileForIndex`).
const PROSE_LANGUAGES = new Set(['markdown', 'rst', 'xml']);

/**
 * sweep-symbol-refs-pool-weight: one row of the pre-rerank candidate dump
 * (CANDIDATE_LOG_DIR). `pools` says which pool put the chunk into the
 * reranker's input and at what rank inside that pool; `survived` says whether
 * it is still there after the reranker's cut and the post-processing. Both are
 * what separates "the references never entered the input" from "they entered
 * and were cut".
 */
interface PreRerankCandidateRow {
    rank: number;
    chunk_id: string | null;
    relativePath: string;
    startLine: number;
    endLine: number;
    symbol_name: string | null;
    parent_symbol: string | null;
    content_type: string | null;
    score: number;
    pools: { pool: string; rank: number }[];
    survived: boolean;
    finalRank: number | null;
}

// Phase 2 reranker pool sizes. INPUT_K is how many merged candidates we
// hand to the reranker; OUTPUT_K is the cut after reranking. Both are
// overridable through env so eval / tuning runs can sweep without rebuilds.
const DEFAULT_RERANKER_INPUT_K = 50;
const DEFAULT_RERANKER_OUTPUT_K = 15;

// deepen-the-prose-pool-channels: the largest per-channel depth a search may
// ask for. Milvus refuses a search whose topk exceeds its configured limit
// (`quotaAndLimits.limits.topK`, default 16384), and neither the SDK nor the
// server's API exposes the configured value, so the documented default is the
// ceiling. The retrieval stamp mirrors it (infra/lib/retrieval-config-stamp.js).
const MILVUS_TOPK_CEILING = 16384;
// Resolved once per distinct HYBRID_DOC_CHANNEL_K setting, per process.
let docChannelDepth: { raw: string; depth: number; inertLoggedFor: Set<number> } | null = null;
// dense-channel-search-width: HNSW's `ef` ceiling in Milvus; HYBRID_DENSE_EF above it is invalid.
const MILVUS_HNSW_EF_CEILING = 32768;
let denseSearchWidth: { raw: string; ef: number } | null = null;
let learnedSparseDrop: { raw: string; ratio: number } | null = null;
// show-the-reranker-the-file-path: RERANKER_PASSAGE_PATH values already warned
// about as unrecognised (once per process per value).
const warnedRerankerPassagePath = new Set<string>();
export type RerankerPassagePathMode = 'off' | 'on' | 'unless_relational';

// Outer weighted-RRF smoothing constant for the merge of the doc pool with the prose-graph pool.
// Smaller k = more weight on top ranks of each pool. Tunable via RRF_K env.
const DEFAULT_RRF_K = 60;

// Inner Milvus per-channel reranker (across dense / sparse_bm25 / sparse_learned).
// 'rrf' is uniform across channels; switch to 'weighted' if any
// CHANNEL_WEIGHT_* env var is set, with weights aligned to the channel order
// emitted by buildRequests (dense, sparse_bm25, sparse_learned).
const DEFAULT_MILVUS_RRF_K = 100;

// prose-graph-deterministic §4.3: prose-graph-pool weight + seed-K in the
// outer weighted RRF (mirror the GRAPH_* defaults). Active only when
// PROSE_GRAPH_EXPAND=true.
const DEFAULT_PROSE_GRAPH_POOL_WEIGHT = 0.6;
const DEFAULT_PROSE_GRAPH_SEED_K = 50;

// remove-code-from-the-index (D2): the code extensions stay WALKED. The snapshot
// (merkle.json) is the file list the symbol table and the code locator are built from, so a
// code file is recorded there; `splitFileForIndex` then yields no chunk for it.
const DEFAULT_SUPPORTED_EXTENSIONS = [
    // Programming languages
    '.ts', '.tsx', '.js', '.jsx', '.py', '.java', '.cpp', '.c', '.h', '.hpp',
    '.cs', '.go', '.rs', '.php', '.rb', '.swift', '.kt', '.scala', '.m', '.mm',
    '.dart', '.hx', '.hxml', '.ml', '.mli',
    // Text and markup files
    '.md', '.markdown', '.rst', '.ipynb',
    // '.xml' is admitted only for class-reference documents: processFileList
    // rewrites those to Markdown and SKIPS every other XML, so scene/meta files
    // are read once and dropped rather than indexed as markup.
    '.xml',
    // '.txt',  '.json', '.yaml', '.yml', '.html', '.htm',
    // '.css', '.scss', '.less', '.sql', '.sh', '.bash', '.env'
];

const DEFAULT_IGNORE_PATTERNS = [
    // Common build output and dependency directories
    'node_modules/**',
    'dist/**',
    'build/**',
    'out/**',
    'target/**',
    'coverage/**',
    '.nyc_output/**',

    // IDE and editor files
    '.vscode/**',
    '.idea/**',
    '*.swp',
    '*.swo',

    // Version control
    '.git/**',
    '.svn/**',
    '.hg/**',

    // Cache directories
    '.cache/**',
    '__pycache__/**',
    '.pytest_cache/**',

    // Test directories — kept out of the reference index. This MUST stay in
    // sync with the standalone indexers' EXTRA_IGNORES (infra/index-knowledge.js
    // + infra/update-knowledge.js). Previously only those scripts ignored tests,
    // while the MCP index_codebase / sync-watcher paths did not, so the two
    // fought over the same Milvus collections (scripts purging tests, the MCP
    // watcher re-adding them on the next change). Making it a DEFAULT pattern
    // gives both paths one source of truth.
    'tests/**',
    '**/tests/**',

    // Logs and temporary files
    'logs/**',
    'tmp/**',
    'temp/**',
    '*.log',

    // Environment and config files
    '.env',
    '.env.*',
    '*.local',

    // Minified and bundled files
    '*.min.js',
    '*.min.css',
    '*.min.map',
    '*.bundle.js',
    '*.bundle.css',
    '*.chunk.js',
    '*.vendor.js',
    '*.polyfills.js',
    '*.runtime.js',
    '*.map', // source map files
    'node_modules', '.git', '.svn', '.hg', 'build', 'dist', 'out',
    'target', '.vscode', '.idea', '__pycache__', '.pytest_cache',
    'coverage', '.nyc_output', 'logs', 'tmp', 'temp'
];

export interface ContextConfig {
    embedding?: Embedding;
    // remove-code-from-the-index (D3): the index has one embedder, `embedding` — the prose
    // dense model. A second (prose) embedder is refused at construction, so a caller written
    // for the two-collection index fails loudly instead of embedding with the wrong model.
    proseEmbedding?: never;
    vectorDatabase?: VectorDatabase;
    codeSplitter?: Splitter;
    supportedExtensions?: string[];
    ignorePatterns?: string[];
    customExtensions?: string[]; // New: custom extensions from MCP
    customIgnorePatterns?: string[]; // New: custom ignore patterns from MCP
    collectionNameOverride?: string; // Optional: custom collection name suffix
    reranker?: Reranker; // Phase 2: cross-encoder reranker run after weighted RRF merge
}

export class Context {
    private static readonly MAX_COLLECTION_NAME_LENGTH = 255;

    private embedding: Embedding;
    private vectorDatabase: VectorDatabase;
    private codeSplitter: Splitter;
    private supportedExtensions: string[];
    private baseIgnorePatterns: string[];
    private ignorePatterns: string[];
    private collectionNameOverride?: string;
    private warnedOverrideSanitization = new Set<string>();
    private synchronizers = new Map<string, FileSynchronizer>();
    private reranker?: Reranker;
    // sweep-symbol-refs-pool-weight: provenance for the pre-rerank candidate
    // dump. weightedRrfMerge keeps only id -> summed score, so a dumped
    // candidate cannot otherwise say which pool put it into the reranker's
    // input. Collected ONLY while CANDIDATE_LOG_DIR is set (the eval harness;
    // the MCP server never sets it), which also means this instance state
    // assumes one search at a time in that process — the harness runs its
    // queries serially. Null = the branch is dormant, not merely silent.
    private candidateProvenance: Map<string, { pool: string; rank: number }[]> | null = null;
    // prefer-the-named-engine-family: the host's name-to-family resolution
    // (this engine knows no corpus) and what the step did on the last search.
    // Same one-search-at-a-time assumption as the dump state above for the
    // diagnostic; the resolver itself is stateless per call.
    private namedFamilyResolver: NamedFamilyResolver | null = null;
    private lastNamedFamilyDemotion: NamedFamilyDemotion | null = null;
    private pendingCandidateDump: { query: string; rows: PreRerankCandidateRow[] } | null = null;
    // measure-and-floor-the-code-pool-at-the-merge: each domain pool as it was
    // BEFORE the merge cut it, so a row the merge dropped is still visible.
    // Armed and reset with candidateProvenance.
    private candidateDomainPools: Record<string, { subject: string; chunk_id: string | null; relativePath: string; startLine: number; endLine: number; rank: number }[]> | null = null;

    // prose-graph-deterministic §4: lazy cached load of `.prose-graph.json`
    // (one per codebase), its stale-chunk warning throttle, and a one-shot
    // startup banner set. Populated only when PROSE_GRAPH_EXPAND=true → at the
    // default-OFF state none of these are ever touched.
    private proseGraphIndexCache = new Map<string, ProseGraphIndex | null>();
    private staleProseGraphChunkWarnedAt = 0;
    private proseGraphStartupBannerLogged = new Set<string>();
    // pilot-chunk-context-headers: the context file of a `generated` build,
    // loaded once; the header counters of the current indexing run; and the
    // header mode each searched collection records, for the retrieval stamp.
    private chunkContextFile: ChunkContextFile | null = null;
    private chunkContextReport: { missing_contexts: number; missing_by_file: Record<string, number>; header_truncated_embedding: number; header_truncated_index_text: number } = { missing_contexts: 0, missing_by_file: {}, header_truncated_embedding: 0, header_truncated_index_text: 0 };
    private searchedHeaderModes = new Map<string, string>();

    constructor(config: ContextConfig = {}) {
        // Initialize services
        this.embedding = config.embedding || new OpenAIEmbedding({
            apiKey: envManager.get('OPENAI_API_KEY') || 'your-openai-api-key',
            model: 'text-embedding-3-small',
            ...(envManager.get('OPENAI_BASE_URL') && { baseURL: envManager.get('OPENAI_BASE_URL') })
        });

        // remove-code-from-the-index (D3): one embedder. A separate prose embedder belongs to the
        // two-collection index; accepting it silently would embed with a model nobody chose.
        if ((config as { proseEmbedding?: unknown }).proseEmbedding !== undefined) {
            throw new Error('[Context] proseEmbedding is not accepted: the index is prose only and `embedding` is its one embedder (the prose dense model)');
        }

        if (!config.vectorDatabase) {
            throw new Error('VectorDatabase is required. Please provide a vectorDatabase instance in the config.');
        }
        this.vectorDatabase = config.vectorDatabase;

        this.codeSplitter = config.codeSplitter || new AstCodeSplitter(2500, 300);

        // Load custom extensions from environment variables
        const envCustomExtensions = this.getCustomExtensionsFromEnv();

        // Combine default extensions with config extensions and env extensions
        const allSupportedExtensions = [
            ...DEFAULT_SUPPORTED_EXTENSIONS,
            ...(config.supportedExtensions || []),
            ...(config.customExtensions || []),
            ...envCustomExtensions
        ];
        // Remove duplicates
        this.supportedExtensions = [...new Set(allSupportedExtensions)];

        // Load custom ignore patterns from environment variables  
        const envCustomIgnorePatterns = this.getCustomIgnorePatternsFromEnv();

        // Start with default ignore patterns and persistent config/env patterns.
        const allIgnorePatterns = [
            ...DEFAULT_IGNORE_PATTERNS,
            ...(config.ignorePatterns || []),
            ...(config.customIgnorePatterns || []),
            ...envCustomIgnorePatterns
        ];
        this.baseIgnorePatterns = this.dedupePatterns(allIgnorePatterns);
        this.ignorePatterns = [...this.baseIgnorePatterns];
        this.collectionNameOverride = config.collectionNameOverride;
        this.reranker = config.reranker;

        console.log(`[Context] 🔧 Initialized with ${this.supportedExtensions.length} supported extensions and ${this.ignorePatterns.length} ignore patterns`);
        if (this.reranker) {
            console.log(`[Context] 🎯 Reranker enabled: provider=${this.reranker.getProvider()} input_k=${this.getRerankerInputK()} output_k=${this.getRerankerOutputK()}`);
        }
        if (envCustomExtensions.length > 0) {
            console.log(`[Context] 📎 Loaded ${envCustomExtensions.length} custom extensions from environment: ${envCustomExtensions.join(', ')}`);
        }
        if (envCustomIgnorePatterns.length > 0) {
            console.log(`[Context] 🚫 Loaded ${envCustomIgnorePatterns.length} custom ignore patterns from environment: ${envCustomIgnorePatterns.join(', ')}`);
        }
    }

    /**
     * Release every client this Context created. Since remove-code-from-the-index it creates
     * none — the references pool and its language-server client are gone — so this is a no-op
     * kept for the embedders that call it after their last query.
     *
     * Deliberately not closed here: the vector database and the embedding, which the caller
     * owns (or, for a default `OpenAIEmbedding`, hold no session).
     */
    async close(): Promise<void> {
        // nothing to release
    }

    /**
     * Get embedding instance
     */
    getEmbedding(): Embedding {
        return this.embedding;
    }

    /** pilot-chunk-context-headers: CHUNK_CONTEXT_HEADER, refused when unreadable. */
    private getChunkContextHeaderMode(): ChunkContextHeaderMode {
        return resolveChunkContextHeaderMode(envManager.get('CHUNK_CONTEXT_HEADER'));
    }

    /**
     * The context file a write indexes with. `fresh` (the start of every write: the full-build
     * check and the write guard) loads it from disk and pins it; every header of that write
     * then reads the pinned copy, so a served file rewritten mid-write cannot change what the
     * checked write inserts (serve-generated-chunk-contexts review).
     */
    private getChunkContexts(codebasePath: string, fresh = false): ChunkContextFile {
        if (fresh || !this.chunkContextFile) {
            this.chunkContextFile = loadChunkContextFile(resolveChunkContextFilePath(envManager.get('CHUNK_CONTEXT_FILE'), envManager.get('LOCAL_RAG_KNOWLEDGE_ROOT'), codebasePath));
        }
        return this.chunkContextFile;
    }

    /**
     * serve-generated-chunk-contexts: the chunks the indexer would write for a corpus tree
     * (every indexable file) or for a list of its files — the same discovery, split and
     * chunk ids as `indexCodebase` / `processFileList`. A file that cannot be read or is
     * skipped yields nothing, as in the indexing loop.
     */
    async splitForChunkContexts(
        codebasePath: string,
        options: { files?: string[]; additionalIgnorePatterns?: string[]; additionalSupportedExtensions?: string[]; splitter?: Splitter } = {}
    ): Promise<{ id: string; relativePath: string; startLine: number; endLine: number; content: string }[]> {
        const splitter = options.splitter || this.codeSplitter;
        const files = options.files
            ? options.files.map((f) => (path.isAbsolute(f) ? f : path.join(codebasePath, f)))
            : await this.getCodeFiles(codebasePath, await this.loadIgnorePatterns(codebasePath, options.additionalIgnorePatterns || []), this.getEffectiveSupportedExtensions(options.additionalSupportedExtensions || []));
        const maxBytes = Math.max(1, parseInt(envManager.get('CHUNK_MAX_BYTES') || String(MILVUS_CONTENT_MAX_BYTES), 10));
        const rows: { id: string; relativePath: string; startLine: number; endLine: number; content: string }[] = [];
        for (const filePath of files) {
            let split: { chunks: CodeChunk[] } | null;
            try {
                split = await this.splitFileForIndex(filePath, splitter, maxBytes, false);
            } catch {
                continue; // the indexing loop skips an unreadable file the same way
            }
            if (!split) continue;
            const relativePath = path.relative(codebasePath, filePath);
            for (const chunk of split.chunks) {
                const startLine = chunk.metadata.startLine || 0;
                const endLine = chunk.metadata.endLine || 0;
                rows.push({ id: this.generateId(relativePath, startLine, endLine, chunk.content, chunk.metadata.part), relativePath, startLine, endLine, content: chunk.content });
            }
        }
        return rows;
    }

    /** serve-generated-chunk-contexts: the header counters of the last write. */
    getChunkContextReport(): { missing_contexts: number; missing_by_file: Record<string, number>; header_truncated_embedding: number; header_truncated_index_text: number } {
        return { ...this.chunkContextReport, missing_by_file: { ...this.chunkContextReport.missing_by_file } };
    }

    /**
     * serve-generated-chunk-contexts: every write into collections must pass this before it
     * deletes or inserts a row. It refuses a collection built under another header mode;
     * in `generated` mode it refuses a context file generated over another chunk set than
     * the corpus this write leaves, and — unless CHUNK_CONTEXT_ACCEPT_MISSING=true says the
     * operator accepts metadata headers — a write that would insert a chunk without a
     * context. It resets the header counters for the write.
     */
    async assertWriteReady(
        codebasePath: string,
        targets: string[],
        filesToIndex: string[],
        options: { additionalIgnorePatterns?: string[]; additionalSupportedExtensions?: string[]; splitter?: Splitter } = {}
    ): Promise<{ mode: ChunkContextHeaderMode; inserted: number; missing: number }> {
        const mode = this.getChunkContextHeaderMode();
        for (const target of targets) {
            if (await this.vectorDatabase.hasCollection(target)) await this.assertCollectionHeaderMode(target, mode);
        }
        this.chunkContextReport = { missing_contexts: 0, missing_by_file: {}, header_truncated_embedding: 0, header_truncated_index_text: 0 };
        if (mode !== 'generated') return { mode, inserted: 0, missing: 0 };
        const contexts = this.getChunkContexts(codebasePath, true);
        const whole = await this.splitForChunkContexts(codebasePath, options);
        const { covered, total } = assertChunkContextCoverage(contexts, new Set(whole.map((r) => r.id)), 'CHUNK_CONTEXT_FILE', 0);
        const inserted = filesToIndex.length ? await this.splitForChunkContexts(codebasePath, { ...options, files: filesToIndex }) : [];
        const lacking = inserted.filter((r) => !contexts.contexts.has(r.id));
        console.log(`[Context] 🏷️  CHUNK_CONTEXT_FILE matches the corpus (${covered} of ${total} chunk ids covered); this write inserts ${inserted.length} chunk(s), ${lacking.length} without a context`);
        if (lacking.length && envManager.get('CHUNK_CONTEXT_ACCEPT_MISSING') !== 'true') {
            const files = [...new Set(lacking.map((r) => r.relativePath))];
            throw new Error(`[Context] ${lacking.length} chunk(s) this write inserts have no generated context (${files.slice(0, 5).join(', ')}${files.length > 5 ? `, … ${files.length} files` : ''}); run \`node infra/chunk-context-store.js prepare\` first, or set CHUNK_CONTEXT_ACCEPT_MISSING=true to index them with the metadata header`);
        }
        return { mode, inserted: inserted.length, missing: lacking.length };
    }

    /**
     * Refuse to write into a collection built under another header mode: its
     * rows would mix two indexed texts (and the BM25 input field would be
     * missing on one side).
     */
    private async assertCollectionHeaderMode(collectionName: string, mode: ChunkContextHeaderMode): Promise<void> {
        const recorded = headerModeFromDescription(await this.vectorDatabase.getCollectionDescription(collectionName));
        if (recorded !== mode) {
            throw new Error(`[Context] collection ${collectionName} was built with CHUNK_CONTEXT_HEADER=${recorded}; this run indexes with ${mode}`);
        }
    }

    /**
     * The header mode recorded on each collection a search read, keyed by
     * collection name. Read from the collections, never from the environment,
     * so an artifact states what its index was built with.
     */
    getChunkContextHeaderModes(): Record<string, string> {
        return Object.fromEntries([...this.searchedHeaderModes.entries()].sort(([a], [b]) => a.localeCompare(b)));
    }

    private async noteSearchedHeaderModes(codebasePath: string): Promise<void> {
        for (const name of this.collectionsOf(codebasePath)) {
            if (this.searchedHeaderModes.has(name)) continue;
            try {
                this.searchedHeaderModes.set(name, headerModeFromDescription(await this.vectorDatabase.getCollectionDescription(name)));
            } catch (error) {
                console.warn(`[Context] ⚠️ could not read the header mode of ${name}: ${error}`);
            }
        }
    }

    /**
     * Get vector database instance
     */
    getVectorDatabase(): VectorDatabase {
        return this.vectorDatabase;
    }

    /**
     * Get code splitter instance
     */
    getCodeSplitter(): Splitter {
        return this.codeSplitter;
    }

    /**
     * Get supported extensions
     */
    getSupportedExtensions(): string[] {
        return [...this.supportedExtensions];
    }

    /**
     * Get supported extensions for the current operation without mutating
     * the Context's persistent extension list.
     */
    getEffectiveSupportedExtensions(additionalExtensions: string[] = []): string[] {
        const normalizedExtensions = this.normalizeExtensions(additionalExtensions);
        return [...new Set([...this.supportedExtensions, ...normalizedExtensions])];
    }

    /**
     * Get ignore patterns
     */
    getIgnorePatterns(): string[] {
        return [...this.ignorePatterns];
    }

    /**
     * Get synchronizers map
     */
    getSynchronizers(): Map<string, FileSynchronizer> {
        return new Map(this.synchronizers);
    }

    /**
     * Set synchronizer for a collection
     */
    setSynchronizer(collectionName: string, synchronizer: FileSynchronizer): void {
        this.synchronizers.set(collectionName, synchronizer);
    }

    /**
     * Public wrapper for loadIgnorePatterns private method
     */
    async getLoadedIgnorePatterns(codebasePath: string): Promise<void> {
        await this.loadIgnorePatterns(codebasePath);
    }

    /**
     * Get the effective ignore patterns for a codebase without relying on
     * codebase-specific patterns already stored on this Context instance.
     */
    async getEffectiveIgnorePatterns(codebasePath: string, additionalIgnorePatterns: string[] = []): Promise<string[]> {
        return this.loadIgnorePatterns(codebasePath, additionalIgnorePatterns);
    }

    /**
     * Public wrapper for prepareCollection private method
     */
    async getPreparedCollection(codebasePath: string): Promise<void> {
        return this.prepareCollection(codebasePath);
    }

    /**
     * Get isHybrid setting from environment variable with default true
     */
    private getIsHybrid(): boolean {
        const isHybridEnv = envManager.get('HYBRID_MODE');
        if (isHybridEnv === undefined || isHybridEnv === null) {
            return true; // Default to true
        }
        return isHybridEnv.toLowerCase() === 'true';
    }

    /**
     * Phase 0+: per-domain multi-query controlled by MULTI_QUERY env. Defaults
     * to true so installs that opt into hybrid mode get domain coverage out
     * of the box. Set MULTI_QUERY=false to fall back to single-pool hybrid.
     */
    private getMultiQuery(): boolean {
        const env = envManager.get('MULTI_QUERY');
        if (env === undefined || env === null) {
            return true;
        }
        return env.toLowerCase() === 'true';
    }

    /**
     * rag-query-static-rewrite: per-feature env flags for the deterministic
     * query rewriters. All default to `false` until the per-feature bake-off
     * gates pass. Flags read lazily per call so .mcp.json edits propagate on
     * the next semanticSearch() invocation without process restart.
     */
    private getRewriteFlags(): RewriteFlags {
        const flag = (name: string): boolean => {
            const v = envManager.get(name);
            return typeof v === 'string' && v.toLowerCase() === 'true';
        };
        return {
            split: flag('QUERY_REWRITE_COMPARISON_SPLIT'),
            case: flag('QUERY_REWRITE_CASE_EXPANSION'),
            abbrev: flag('QUERY_REWRITE_ABBREV_EXPANSION'),
        };
    }

    /**
     * ablate-learned-sparse-channel: whether this query's learned-sparse vector
     * enters the hybrid request. `HYBRID_LEARNED_SPARSE=off` drops the
     * `sparse_learned` channel for every pool (query-side only — indexing never
     * reads it); unset/`on` keeps the channel whenever the vector is present.
     */
    private queriesLearnedSparse(queryEmbedding: EmbeddingVector): boolean {
        const mode = (envManager.get('HYBRID_LEARNED_SPARSE') || 'on').trim().toLowerCase();
        if (mode !== 'on' && mode !== 'off') {
            throw new Error(`HYBRID_LEARNED_SPARSE must be on or off, got ${JSON.stringify(mode)}`);
        }
        return mode === 'on' && !!(queryEmbedding.sparse && queryEmbedding.sparse.indices.length > 0);
    }

    /**
     * Build the per-channel hybrid-search requests for a single subject.
     * Dense and learned-sparse channels use the original `query` (rewriters
     * never touch them — see design D3); the BM25 sparse channel receives
     * `query` plus any whitelist/case extras appended as whitespace-joined
     * tokens.
     */
    private buildHybridRequests(
        queryEmbedding: EmbeddingVector,
        subject: string,
        sparseExtra: string[],
        limit: number,
    ): HybridSearchRequest[] {
        const sparseData = sparseExtra && sparseExtra.length > 0
            ? `${subject} ${sparseExtra.join(' ')}`
            : subject;
        const reqs: HybridSearchRequest[] = [
            { data: queryEmbedding.vector, anns_field: 'vector', param: this.getDenseSearchParams(limit), limit },
            { data: sparseData, anns_field: 'sparse_vector', param: {}, limit },
        ];
        if (queryEmbedding.sparse && this.queriesLearnedSparse(queryEmbedding)) {
            const sparseDict: Record<string, number> = {};
            const { indices, values } = queryEmbedding.sparse;
            const len = Math.min(indices.length, values.length);
            for (let i = 0; i < len; i++) {
                sparseDict[String(indices[i])] = values[i];
            }
            reqs.push({
                data: sparseDict,
                anns_field: 'sparse_learned',
                param: this.getLearnedSparseSearchParams(),
                limit,
            });
        }
        return reqs;
    }

    /**
     * rag-query-static-rewrite (task 3.3): run the hybrid pipeline for a single
     * subject string. Used once per call in the non-split path and twice in the
     * comparison-split path. Returns the pre-graph merged result and the pool so
     * the caller can apply the prose-graph expansion.
     *
     * remove-code-from-the-index: the index is one prose collection, so the doc
     * pool (dense, BM25 and learned sparse, fused inside the store) is the only
     * pool. Its weight in the outer RRF still comes from the subject's intent, so
     * its balance against the prose-graph pool is the one it had beside the code
     * pool.
     */
    private async runSubjectHybridPipeline(
        subject: string,
        sparseExtra: string[],
        collectionName: string,
        filterExpr: string | undefined,
        perPoolK: number,
        mergeLimit: number,
        channelWeights?: ChannelWeights,
    ): Promise<{
        mergedPreGraph: HybridSearchResult[];
        mergePools: { results: HybridSearchResult[]; weight: number; name?: string }[];
        docPool: HybridSearchResult[];
    }> {
        console.log(`[Context] 🔍 Generating embeddings for subject: "${subject}"`);
        const queryEmbedding: EmbeddingVector = await this.embedding.embed(subject);
        console.log(`[Context] ✅ Generated embedding vector with dimension: ${queryEmbedding.vector.length}`);

        const weights = weightsForIntent(classifyQuery(subject));
        // The caller's scope holds for the pool; the collection itself is the content filter.
        const userFilter = filterExpr && filterExpr.trim().length > 0 ? `(${filterExpr})` : undefined;
        const innerRerank = this.buildInnerRerankStrategy(
            this.queriesLearnedSparse(queryEmbedding),
            channelWeights,
        );

        const docPool = await this.vectorDatabase.hybridSearch(
            collectionName,
            // deepen-the-prose-pool-channels: each channel is read to the doc
            // pool's channel depth; the pool still keeps `perPoolK` rows.
            this.buildHybridRequests(queryEmbedding, subject, sparseExtra, this.getDocPoolChannelK(perPoolK)),
            { rerank: innerRerank, limit: perPoolK, filterExpr: userFilter },
        ).catch((err) => {
            console.warn(`[Context] ⚠️ doc-domain hybrid search failed: ${err}`);
            return [] as HybridSearchResult[];
        });

        console.log(`[Context] 🔍 Pool size for "${subject}": doc=${docPool.length}`);
        if (this.candidateDomainPools) {
            (this.candidateDomainPools.doc ??= []).push(...docPool.map((r, i) => ({
                subject,
                chunk_id: r.document.id ?? null,
                relativePath: r.document.relativePath,
                startLine: r.document.startLine,
                endLine: r.document.endLine,
                rank: i + 1,
            })));
        }

        const mergePools: { results: HybridSearchResult[]; weight: number; name?: string }[] = [
            { results: docPool, weight: weights.doc, name: 'doc' },
        ];
        const mergedPreGraph = this.weightedRrfMerge(mergePools, mergeLimit, this.getRrfK());
        return { mergedPreGraph, mergePools, docPool };
    }

    /**
     * rag-query-static-rewrite (task 3.4): single-line log describing what
     * the rewriters fired on this query. No log emitted when no flag is on
     * (no-op preserves the pre-change log surface).
     */
    private logQueryRewrite(query: string, rewrite: RewriteResult, flags: RewriteFlags): void {
        const anyFlagOn = flags.split || flags.case || flags.abbrev;
        if (!anyFlagOn) return;
        const parts: string[] = [];
        if (flags.split) {
            if (rewrite.kind === 'split') {
                parts.push(`split={${rewrite.left}}|{${rewrite.right}}`);
            } else if (rewrite.debug.comparisonMatchedTrigger) {
                parts.push(`split=rejected (trigger="${rewrite.debug.comparisonMatchedTrigger}", subject length guard)`);
            }
        }
        if (flags.case && rewrite.debug.caseExpansions.length > 0) {
            const items = rewrite.debug.caseExpansions
                .map((e) => `${e.from}→${e.to.join('|')}`)
                .join(', ');
            parts.push(`case+={${items}}`);
        }
        if (flags.abbrev && rewrite.debug.abbrevExpansions.length > 0) {
            const items = rewrite.debug.abbrevExpansions
                .map((e) => `${e.from}→${e.to.join('|')}`)
                .join(', ');
            parts.push(`abbrev+={${items}}`);
        }
        if (parts.length === 0) return;
        console.log(`[Context] 🔍 Query rewrite: ${parts.join(' | ')}`);
    }

    /**
     * Phase 2: reranker presence flips guarantee-slots off because the
     * reranker arbitrates the top-N better than fixed floors. Driven by
     * whether a Reranker instance was wired into the constructor (the MCP
     * factory only builds one when `RERANKER_PROVIDER` is set).
     */
    private hasReranker(): boolean {
        return !!this.reranker;
    }

    /**
     * Public accessor (mirrors getEmbedding/getVectorDatabase) so consumers
     * can introspect or replace the reranker without subclassing Context.
     */
    getReranker(): Reranker | undefined {
        return this.reranker;
    }

    private getPositiveIntFromEnv(name: string, fallback: number): number {
        const raw = envManager.get(name);
        if (!raw) return fallback;
        const n = Number(raw);
        if (!Number.isInteger(n) || n <= 0) {
            console.warn(`[Context] ⚠️ Ignoring invalid ${name}=${raw}; expected positive integer, falling back to ${fallback}`);
            return fallback;
        }
        return n;
    }

    /**
     * deepen-the-prose-pool-channels: HYBRID_DOC_CHANNEL_K — an absolute depth
     * to which each channel (dense, BM25, learned sparse) of the doc-domain
     * pool is read before the inner fusion; the pool still returns `perPoolK`
     * rows. Unset or `0` is off. The value is resolved once per distinct
     * setting (so an invalid one warns once): not a positive integer, or above
     * the vector store's topK ceiling, is invalid and treated as off. A valid
     * depth not above this search's `perPoolK` is inert (logged once). First
     * measured in `infra/cross-corpus-runs/deepen-prose-channels-2026-09-28/`.
     */
    private getDocPoolChannelK(perPoolK: number): number {
        const raw = (envManager.get('HYBRID_DOC_CHANNEL_K') ?? '').trim();
        if (!docChannelDepth || docChannelDepth.raw !== raw) {
            let depth = raw === '' || raw === '0' ? 0 : this.getPositiveIntFromEnv('HYBRID_DOC_CHANNEL_K', 0);
            if (depth > MILVUS_TOPK_CEILING) {
                console.warn(`[Context] ⚠️ Ignoring HYBRID_DOC_CHANNEL_K=${raw}: above the vector store's topK ceiling ${MILVUS_TOPK_CEILING}; the doc pool's channels are read ${perPoolK} deep`);
                depth = 0;
            }
            docChannelDepth = { raw, depth, inertLoggedFor: new Set<number>() };
        }
        const { depth, inertLoggedFor } = docChannelDepth;
        if (depth === 0) return perPoolK;
        if (depth <= perPoolK) {
            if (!inertLoggedFor.has(perPoolK)) {
                inertLoggedFor.add(perPoolK);
                console.log(`[Context] HYBRID_DOC_CHANNEL_K=${depth} is inert: this search already reads each doc-pool channel ${perPoolK} deep (PER_POOL_K)`);
            }
            return perPoolK;
        }
        return depth;
    }

    /**
     * dense-channel-search-width: HYBRID_DENSE_EF — the dense channel's HNSW
     * search width, `max(knob, limit)` (HNSW refuses `ef < topk`). Unset, `0`
     * or invalid (not a positive integer, above the ef ceiling; warned once)
     * sends no parameter: the server's default `ef = limit`, the request every
     * search sent before (the `nprobe`/`drop_ratio_search` the engine used to
     * set went under a key the SDK drops). Measured in
     * `infra/cross-corpus-runs/dense-channel-search-width-2026-10-14/`.
     */
    private getDenseSearchParams(limit: number): Record<string, number> {
        const raw = (envManager.get('HYBRID_DENSE_EF') ?? '').trim();
        if (!denseSearchWidth || denseSearchWidth.raw !== raw) {
            let ef = raw === '' || raw === '0' ? 0 : this.getPositiveIntFromEnv('HYBRID_DENSE_EF', 0);
            if (ef > MILVUS_HNSW_EF_CEILING) {
                console.warn(`[Context] ⚠️ Ignoring HYBRID_DENSE_EF=${raw}: above the HNSW ef ceiling ${MILVUS_HNSW_EF_CEILING}; the dense channel searches at the server's default width`);
                ef = 0;
            }
            denseSearchWidth = { raw, ef };
        }
        return denseSearchWidth.ef ? { ef: Math.max(denseSearchWidth.ef, limit) } : {};
    }

    /**
     * learned-sparse-drop-ratio: HYBRID_LEARNED_SPARSE_DROP_RATIO — the share of
     * the learned-sparse query's lowest-weighted dimensions the store ignores
     * (`drop_ratio_search`). Its query is word pieces weighted by IDF, so the
     * weakest are fragments, punctuation and function words; BM25's whole words
     * are not touched. Unset, `0` or invalid (outside (0, 1); warned once) sends
     * no parameter. Measured in
     * `infra/cross-corpus-runs/sparse-drop-ratio-2026-10-14/`.
     */
    private getLearnedSparseSearchParams(): Record<string, number> {
        const raw = (envManager.get('HYBRID_LEARNED_SPARSE_DROP_RATIO') ?? '').trim();
        if (!learnedSparseDrop || learnedSparseDrop.raw !== raw) {
            const n = Number(raw);
            let ratio = 0;
            if (raw !== '' && raw !== '0') {
                if (Number.isFinite(n) && n > 0 && n < 1) ratio = n;
                else console.warn(`[Context] ⚠️ Ignoring HYBRID_LEARNED_SPARSE_DROP_RATIO=${raw}: expected a number between 0 and 1; the learned-sparse channel keeps every query term`);
            }
            learnedSparseDrop = { raw, ratio };
        }
        return learnedSparseDrop.ratio ? { drop_ratio_search: learnedSparseDrop.ratio } : {};
    }

    /**
     * show-the-reranker-the-file-path: RERANKER_PASSAGE_PATH — what text the
     * cross-encoder reads for each candidate. Unset / `off` / unrecognised: the
     * chunk's content (the pre-change passage; an unrecognised value warns
     * once). `on`: `File: <relativePath>`, a blank line, then the content.
     * `unless_relational`: as `on`, except a relational question ("what calls
     * X") keeps the content-only passage. Measured in
     * `infra/cross-corpus-runs/rerank-path-text-2026-09-30/`.
     */
    private getRerankerPassagePathMode(): RerankerPassagePathMode {
        const raw = (envManager.get('RERANKER_PASSAGE_PATH') ?? '').trim();
        const v = raw.toLowerCase();
        if (v === 'on' || v === 'unless_relational') return v;
        if (v !== '' && v !== 'off' && !warnedRerankerPassagePath.has(raw)) {
            warnedRerankerPassagePath.add(raw);
            console.warn(`[Context] ⚠️ Ignoring unrecognised RERANKER_PASSAGE_PATH=${raw}; expected off, on or unless_relational — the reranker reads content only`);
        }
        return 'off';
    }

    /** The passages the reranker scores, one per candidate, in order. */
    private rerankerPassages(query: string, candidates: SemanticSearchResult[]): string[] {
        const mode = this.getRerankerPassagePathMode();
        const withPath = mode === 'on' || (mode === 'unless_relational' && !isRelationalQuery(query));
        return withPath
            ? candidates.map((c) => `File: ${c.relativePath}\n\n${c.content}`)
            : candidates.map((c) => c.content);
    }

    private getRerankerInputK(): number {
        return this.getPositiveIntFromEnv('RERANKER_INPUT_K', DEFAULT_RERANKER_INPUT_K);
    }

    private getRerankerOutputK(): number {
        return this.getPositiveIntFromEnv('RERANKER_OUTPUT_K', DEFAULT_RERANKER_OUTPUT_K);
    }

    private getRrfK(): number {
        return this.getPositiveIntFromEnv('RRF_K', DEFAULT_RRF_K);
    }

    private getMilvusRrfK(): number {
        return this.getPositiveIntFromEnv('MILVUS_RRF_K', DEFAULT_MILVUS_RRF_K);
    }

    // ---- prose-graph-deterministic §4.3: env getters --------------------

    /**
     * prose-graph-deterministic §4: master flag for prose-graph expansion.
     * default `false` → the prose-graph module is never loaded and the
     * pipeline is identical pre-change. Flip requires the deep-reference-eval
     * gate (see spec «Prose-graph acceptance gate за deep-reference-eval»).
     */
    private getProseGraphExpand(): boolean {
        return (envManager.get('PROSE_GRAPH_EXPAND') || 'false').trim().toLowerCase() === 'true';
    }

    private getProseGraphPoolWeight(): number {
        return this.getNonNegativeFloatFromEnv('PROSE_GRAPH_POOL_WEIGHT', DEFAULT_PROSE_GRAPH_POOL_WEIGHT);
    }

    private getProseGraphSeedK(): number {
        return this.getPositiveIntFromEnv('PROSE_GRAPH_SEED_K', DEFAULT_PROSE_GRAPH_SEED_K);
    }

    /**
     * prose-graph-deterministic §4.1 / §4.4: lazy cached load of the
     * per-codebase `.prose-graph.json`. Returns null sentinel on
     * missing/parse-error/version-mismatch so prose-graph expansion is
     * gracefully disabled regardless of PROSE_GRAPH_EXPAND; subsequent calls
     * hit the cache without re-reading disk. A one-shot banner records the
     * reason so operators can grep the MCP log.
     */
    /**
     * serve-expand-context-from-the-served-index: which prose graph this process reads.
     * `PROSE_GRAPH_FILE` names one explicitly — a served version names its own
     * (`<version dir>/prose-graph.json`, through its manifest's serve settings), so the
     * graph describes the index the process serves. Unset resolves to the codebase's own
     * `.prose-graph.json`, unchanged. This overrides ONLY the loader's path.
     */
    public getProseGraphPath(codebasePath: string): string {
        const override = (envManager.get('PROSE_GRAPH_FILE') || '').trim();
        return override ? path.resolve(override) : path.join(codebasePath, '.prose-graph.json');
    }

    private loadProseGraphIndex(codebasePath: string): ProseGraphIndex | null {
        // Keyed by the RESOLVED side path: two codebases that resolve to one file share the parse.
        const sidePath = this.getProseGraphPath(codebasePath);
        if (this.proseGraphIndexCache.has(sidePath)) {
            return this.proseGraphIndexCache.get(sidePath) ?? null;
        }
        const bannerOnce = (msg: string, warn = false): void => {
            if (this.proseGraphStartupBannerLogged.has(sidePath)) return;
            this.proseGraphStartupBannerLogged.add(sidePath);
            if (warn) console.warn(msg); else console.log(msg);
        };
        if (!fs.existsSync(sidePath)) {
            this.proseGraphIndexCache.set(sidePath, null);
            bannerOnce('[Context] 🪢 prose-graph index not loaded: side-file missing; PROSE_GRAPH_EXPAND ignored', true);
            return null;
        }
        const idx = ProseGraphIndex.load(sidePath);
        this.proseGraphIndexCache.set(sidePath, idx);
        if (idx) {
            bannerOnce(`[Context] 🪢 prose-graph expansion: enabled, ${idx.nodeCount} nodes / ${idx.edgeCount} edges (version ${idx.version}) from ${sidePath}`);
        } else {
            bannerOnce('[Context] 🪢 prose-graph index not loaded: malformed or version-mismatch; PROSE_GRAPH_EXPAND ignored', true);
        }
        return idx;
    }

    private getNonNegativeFloatFromEnv(name: string, fallback: number): number {
        const raw = envManager.get(name);
        if (raw === undefined || raw === null || raw === '') return fallback;
        const n = Number(raw);
        if (!Number.isFinite(n) || n < 0) {
            console.warn(`[Context] ⚠️ Ignoring invalid ${name}=${raw}; expected non-negative number, falling back to ${fallback}`);
            return fallback;
        }
        return n;
    }

    /**
     * knowledge-router: QUERY_ROUTER_CHANNEL_WEIGHTS — when true, the inner
     * per-channel ranker weights become a function of the query's
     * lexical_form. Default false → static Phase-4 channel defaults.
     */
    private getQueryRouterChannelWeights(): boolean {
        return (envManager.get('QUERY_ROUTER_CHANNEL_WEIGHTS') || 'false').toLowerCase() === 'true';
    }

    /**
     * knowledge-router: CONCEPT_SPAN_QUOTA — when true, concept-shaped
     * queries get a post-reranker content-type quota. Default false.
     */
    private getConceptSpanQuota(): boolean {
        return (envManager.get('CONCEPT_SPAN_QUOTA') || 'false').toLowerCase() === 'true';
    }

    /**
     * prefer-the-named-engine-family: NAMED_FAMILY_DOC_DEMOTION — when true and
     * a resolver is installed, prose from outside every engine family the query
     * names is stable-moved below the rest of the final list. Default false.
     */
    private getNamedFamilyDocDemotion(): boolean {
        return (envManager.get('NAMED_FAMILY_DOC_DEMOTION') || 'false').toLowerCase() === 'true';
    }

    /**
     * prefer-the-named-engine-family: install the host's name-to-family
     * resolution (the MCP server, the panel and the eval harness build it from
     * the source registry through one shared module). Null uninstalls it.
     */
    setNamedFamilyResolver(resolver: NamedFamilyResolver | null): void {
        this.namedFamilyResolver = resolver;
    }

    /** What the named-family step did on the last search; null when it did not run. */
    getLastNamedFamilyDemotion(): NamedFamilyDemotion | null {
        return this.lastNamedFamilyDemotion;
    }

    /**
     * The step itself: after the reranker and the concept quota, before the
     * candidate dump, so every consumer sees the final order. A no-op (the same
     * array) with the knob off, no resolver, or a query naming no family.
     */
    private applyNamedFamilyDocDemotion(query: string, results: SemanticSearchResult[], codebasePath?: string): SemanticSearchResult[] {
        if (!this.namedFamilyResolver || !this.getNamedFamilyDocDemotion()) return results;
        let match = null;
        try {
            match = this.namedFamilyResolver(query, codebasePath);
        } catch (error) {
            console.warn(`[named-family] resolver failed, list unchanged: ${(error as Error)?.message || error}`);
            return results;
        }
        if (!match || !match.named || match.named.length === 0) return results;
        const { rows, demoted, moved, demotedPaths } = demoteProseOutsideNamedFamilies(results, match.pathPrefixes);
        this.lastNamedFamilyDemotion = { named: match.named.slice(), members: match.members.slice(), demoted, moved, demotedPaths };
        console.log(`[named-family] named=${match.named.join(',')} family=${match.members.join(',')} demoted=${demoted} moved=${moved}`);
        return rows;
    }

    /**
     * Build the Milvus inner-rerank strategy for the per-pool 3-channel
     * hybrid_search. If any CHANNEL_WEIGHT_* env var is set, switches to
     * Milvus 'weighted' ranker with weights aligned to buildRequests order:
     *   [dense, sparse_bm25, sparse_learned]
     * Otherwise stays on 'rrf' with k = MILVUS_RRF_K (default 100).
     *
     * `hasLearnedSparse` reflects whether the third channel is included in
     * this particular request (some queries have no learned-sparse vector).
     *
     * knowledge-router: when `channelWeights` is supplied (router active via
     * QUERY_ROUTER_CHANNEL_WEIGHTS), it overrides the env-static
     * CHANNEL_WEIGHT_* path with a per-query lexical-form triplet.
     */
    private buildInnerRerankStrategy(
        hasLearnedSparse: boolean,
        channelWeights?: ChannelWeights,
    ): RerankStrategy {
        if (channelWeights) {
            // Weights aligned to buildRequests channel order:
            // [dense, sparse_bm25, sparse_learned].
            const weights = hasLearnedSparse
                ? [channelWeights.dense, channelWeights.sparse_bm25, channelWeights.sparse_learned]
                : [channelWeights.dense, channelWeights.sparse_bm25];
            return { strategy: 'weighted', params: { weights } };
        }
        const dense = envManager.get('CHANNEL_WEIGHT_DENSE');
        const bm25 = envManager.get('CHANNEL_WEIGHT_SPARSE_BM25');
        const learned = envManager.get('CHANNEL_WEIGHT_SPARSE_LEARNED');
        const anySet = [dense, bm25, learned].some((v) => v !== undefined && v !== null && v !== '');
        if (!anySet) {
            return { strategy: 'rrf', params: { k: this.getMilvusRrfK() } };
        }
        const wDense = this.getNonNegativeFloatFromEnv('CHANNEL_WEIGHT_DENSE', 1.0);
        const wBm25 = this.getNonNegativeFloatFromEnv('CHANNEL_WEIGHT_SPARSE_BM25', 0.4);
        const wLearned = this.getNonNegativeFloatFromEnv('CHANNEL_WEIGHT_SPARSE_LEARNED', 0.6);
        const weights = hasLearnedSparse ? [wDense, wBm25, wLearned] : [wDense, wBm25];
        return { strategy: 'weighted', params: { weights } };
    }

    /**
     * Schema-version prefix from COLLECTION_VERSION env. Phase 1 introduces
     * `v1` (BGE-M3 dim-1024 dense + BM25). Phase 4 will switch to `v2` to
     * carry the learned-sparse channel without reorganising existing data.
     * Empty/unset → no version segment, preserving Phase 0/0+ collection names.
     */
    private getCollectionVersionSegment(): string {
        const raw = envManager.get('COLLECTION_VERSION');
        if (!raw) {
            return '';
        }
        const sanitized = raw.trim().toLowerCase().replace(/[^a-z0-9]/g, '');
        return sanitized ? `_${sanitized}` : '';
    }

    /**
     * The collection a codebase's index lives in.
     *
     * remove-code-from-the-index (D1): one prose collection per version,
     * `hybrid<seg>_prose_<hash>` — the name the split layout gave its prose side,
     * so a version built before the change (whose manifest also lists a code
     * collection) is served from its prose collection unchanged. The address
     * helper that returned `{prose, code}` is gone, so a caller that still
     * expects two labels fails loudly. Non-hybrid mode keeps the plain
     * `prose<seg>` prefix, mirroring the old `code_chunks<seg>`.
     */
    public getCollectionName(codebasePath: string): string {
        const isHybrid = this.getIsHybrid();
        const versionSegment = this.getCollectionVersionSegment();
        const normalizedPath = path.resolve(codebasePath);
        const pathHash = crypto.createHash('md5').update(normalizedPath).digest('hex').substring(0, 8);
        const prefix = isHybrid === true ? `hybrid${versionSegment}_prose` : `prose${versionSegment}`;

        // The override suffix disambiguates by `<custom>_<pathHash>` appended to the prefix.
        const configOverride = this.getValidOverrideValue(this.collectionNameOverride);
        const envOverride = this.getValidOverrideValue(envManager.get('CODE_CHUNKS_COLLECTION_NAME_OVERRIDE'));
        const overrideSource = configOverride
            ? { value: configOverride, label: 'Context config' }
            : envOverride
                ? { value: envOverride, label: 'CODE_CHUNKS_COLLECTION_NAME_OVERRIDE' }
                : null;
        if (overrideSource) {
            const suffix = this.sanitizeCollectionNameSuffix(overrideSource.value, prefix, pathHash, overrideSource.label);
            return `${prefix}_${suffix}`;
        }
        return `${prefix}_${pathHash}`;
    }

    /**
     * Every collection a codebase's index lives in (#152): index STATE — does
     * this codebase have an index, how big is it, what does clearing it remove —
     * asks this list. Since remove-code-from-the-index it is one collection.
     */
    public collectionsOf(codebasePath: string): string[] {
        return [this.getCollectionName(codebasePath)];
    }

    private getValidOverrideValue(value?: string): string | undefined {
        if (!value) {
            return undefined;
        }
        const trimmed = value.trim();
        return trimmed.length > 0 ? trimmed : undefined;
    }

    private sanitizeCollectionNameSuffix(value: string, prefix: string, pathHash: string, source: string): string {
        const hashSuffix = `_${pathHash}`;
        // Leave room for both the prefix and the trailing `_<pathHash>` disambiguator.
        const maxReadableLength = Context.MAX_COLLECTION_NAME_LENGTH - `${prefix}_`.length - hashSuffix.length;
        const normalized = value.trim();
        let sanitized = normalized.replace(/[^A-Za-z0-9_]/g, '_');
        sanitized = sanitized.slice(0, Math.max(0, maxReadableLength));

        if (sanitized.length === 0) {
            sanitized = 'custom';
        }

        const full = `${sanitized}${hashSuffix}`;

        if (sanitized !== normalized) {
            const warningKey = `${source}:${normalized}:${sanitized}`;
            if (!this.warnedOverrideSanitization.has(warningKey)) {
                console.warn(`[Context] ⚠️ Sanitized collection name override from "${normalized}" to "${sanitized}" (${source}); final suffix "${full}"`);
                this.warnedOverrideSanitization.add(warningKey);
            }
        }

        return full;
    }

    /**
     * Index a codebase for semantic search
     * @param codebasePath Codebase root path
     * @param progressCallback Optional progress callback function
     * @param forceReindex Whether to recreate the collection even if it exists
     * @param additionalIgnorePatterns Request-scoped ignore patterns
     * @param additionalSupportedExtensions Request-scoped file extensions
     * @param requestSplitter Request-scoped splitter for this indexing run
     * @returns Indexing statistics
     */
    async indexCodebase(
        codebasePath: string,
        progressCallback?: (progress: { phase: string; current: number; total: number; percentage: number }) => void,
        forceReindex: boolean = false,
        additionalIgnorePatterns: string[] = [],
        additionalSupportedExtensions: string[] = [],
        requestSplitter?: Splitter
    ): Promise<{ indexedFiles: number; totalChunks: number; droppedChunks: number; status: 'completed' | 'limit_reached'; chunkContextHeader?: { mode: ChunkContextHeaderMode; missing_contexts: number; missing_by_file: Record<string, number>; header_truncated_embedding: number; header_truncated_index_text: number } }> {
        const isHybrid = this.getIsHybrid();
        const searchType = isHybrid === true ? 'hybrid search' : 'semantic search';
        console.log(`[Context] 🚀 Starting to index codebase with ${searchType}: ${codebasePath}`);
        const splitter = requestSplitter || this.codeSplitter;
        // pilot-chunk-context-headers: an unreadable mode is refused before anything runs.
        const headerMode = this.getChunkContextHeaderMode();
        this.chunkContextReport = { missing_contexts: 0, missing_by_file: {}, header_truncated_embedding: 0, header_truncated_index_text: 0 };

        // 1. Compute ignore patterns for this codebase/request without
        // retaining file-based patterns from previous codebases.
        const ignorePatterns = await this.loadIgnorePatterns(codebasePath, additionalIgnorePatterns);

        if (headerMode === 'generated') {
            await this.checkChunkContextFile(codebasePath, await this.getCodeFiles(codebasePath, ignorePatterns, this.getEffectiveSupportedExtensions(additionalSupportedExtensions)), splitter);
        }

        // 2. Check and prepare vector collection
        progressCallback?.({ phase: 'Preparing collection...', current: 0, total: 100, percentage: 0 });
        console.log(`Debug2: Preparing vector collection for codebase${forceReindex ? ' (FORCE REINDEX)' : ''}`);
        await this.prepareCollection(codebasePath, forceReindex);

        // 3. Recursively traverse codebase to get all supported files
        progressCallback?.({ phase: 'Scanning files...', current: 5, total: 100, percentage: 5 });
        const supportedExtensions = this.getEffectiveSupportedExtensions(additionalSupportedExtensions);
        const codeFiles = await this.getCodeFiles(codebasePath, ignorePatterns, supportedExtensions);
        console.log(`[Context] 📁 Found ${codeFiles.length} code files`);

        if (codeFiles.length === 0) {
            progressCallback?.({ phase: 'No files to index', current: 100, total: 100, percentage: 100 });
            return { indexedFiles: 0, totalChunks: 0, droppedChunks: 0, status: 'completed' };
        }

        // 3. Process each file with streaming chunk processing
        // Reserve 10% for preparation, 90% for actual indexing
        const indexingStartPercentage = 10;
        const indexingEndPercentage = 100;
        const indexingRange = indexingEndPercentage - indexingStartPercentage;

        const result = await this.processFileList(
            codeFiles,
            codebasePath,
            (filePath, fileIndex, totalFiles) => {
                // Calculate progress percentage
                const progressPercentage = indexingStartPercentage + (fileIndex / totalFiles) * indexingRange;

                console.log(`[Context] 📊 Processed ${fileIndex}/${totalFiles} files`);
                progressCallback?.({
                    phase: `Processing files (${fileIndex}/${totalFiles})...`,
                    current: fileIndex,
                    total: totalFiles,
                    percentage: Math.round(progressPercentage)
                });
            },
            splitter
        );

        console.log(`[Context] ✅ Codebase indexing completed! Processed ${result.processedFiles} files in total, generated ${result.totalChunks} prose chunks`);
        // #19: never let "completed" stand alone when chunks were lost.
        if (result.droppedChunks > 0) {
            console.error(`[Context] ❌ ${result.droppedChunks} chunk(s) were NOT indexed (rejected by the vector database) — the index is INCOMPLETE`);
        }

        progressCallback?.({
            phase: 'Indexing complete!',
            current: result.processedFiles,
            total: codeFiles.length,
            percentage: 100
        });

        if (headerMode !== 'off') {
            const r = this.chunkContextReport;
            console.log(`[Context] 🏷️  CHUNK_CONTEXT_HEADER=${headerMode}: ${r.missing_contexts} chunk(s) without a context, ${r.header_truncated_embedding} embedding input(s) and ${r.header_truncated_index_text} index_text value(s) truncated because of the header`);
        }

        return {
            ...(headerMode !== 'off' ? { chunkContextHeader: { mode: headerMode, ...this.chunkContextReport } } : {}),
            indexedFiles: result.processedFiles,
            totalChunks: result.totalChunks,
            droppedChunks: result.droppedChunks,
            status: result.status
        };
    }

    async reindexByChange(
        codebasePath: string,
        progressCallback?: (progress: { phase: string; current: number; total: number; percentage: number }) => void,
        additionalIgnorePatterns: string[] = [],
        additionalSupportedExtensions: string[] = [],
        requestSplitter?: Splitter
    ): Promise<{ added: number, removed: number, modified: number, droppedChunks: number, totalChunks: number, status: 'completed' | 'limit_reached', processedFiles: number, chunkContextHeader?: { mode: ChunkContextHeaderMode; missing_contexts: number; missing_by_file: Record<string, number>; header_truncated_embedding: number; header_truncated_index_text: number } }> {
        const collectionName = this.getCollectionName(codebasePath);
        const deletionTargets = [collectionName];
        const synchronizer = this.synchronizers.get(collectionName);
        const splitter = requestSplitter || this.codeSplitter;
        // pilot-chunk-context-headers: before any chunk is deleted, refuse to
        // update a collection built under another header mode.
        const headerMode = this.getChunkContextHeaderMode();
        for (const target of deletionTargets) {
            if (await this.vectorDatabase.hasCollection(target)) await this.assertCollectionHeaderMode(target, headerMode);
        }
        const headerReport = () => (headerMode !== 'off' ? { chunkContextHeader: { mode: headerMode, ...this.chunkContextReport } } : {});
        await this.assertSnapshotBaseline(codebasePath);

        if (!synchronizer) {
            // Recreate the synchronizer with the same request-scoped options that
            // were used for the original indexing task.
            const ignorePatterns = await this.loadIgnorePatterns(codebasePath, additionalIgnorePatterns);
            const supportedExtensions = this.getEffectiveSupportedExtensions(additionalSupportedExtensions);

            // To be safe, let's initialize if it's not there.
            const newSynchronizer = new FileSynchronizer(codebasePath, ignorePatterns, supportedExtensions);
            await newSynchronizer.initialize();
            this.synchronizers.set(collectionName, newSynchronizer);
        }

        const currentSynchronizer = this.synchronizers.get(collectionName)!;

        progressCallback?.({ phase: 'Checking for file changes...', current: 0, total: 100, percentage: 0 });
        // serve-generated-chunk-contexts: preview the change set without saving the snapshot,
        // check the write, and only then commit — a refused write leaves the changes detectable.
        const preview = await currentSynchronizer.previewChanges();
        const { added, removed, modified } = preview;
        const totalChanges = added.length + removed.length + modified.length;

        if (totalChanges === 0) {
            await FileSynchronizer.writeBaseline(codebasePath, deletionTargets);
            await preview.commit();
            progressCallback?.({ phase: 'No changes detected', current: 100, total: 100, percentage: 100 });
            console.log('[Context] ✅ No file changes detected.');
            return { added: 0, removed: 0, modified: 0, droppedChunks: 0, totalChunks: 0, status: 'completed', processedFiles: 0 };
        }

        await this.assertWriteReady(codebasePath, deletionTargets, [...added, ...modified], { additionalIgnorePatterns, additionalSupportedExtensions, splitter });
        // The record first: a commit without it would lose the change set to a failed write.
        await FileSynchronizer.writeBaseline(codebasePath, deletionTargets);
        await preview.commit();

        console.log(`[Context] 🔄 Found changes: ${added.length} added, ${removed.length} removed, ${modified.length} modified.`);

        let processedChanges = 0;
        const updateProgress = (phase: string) => {
            processedChanges++;
            const percentage = Math.round((processedChanges / (removed.length + modified.length + added.length)) * 100);
            progressCallback?.({ phase, current: processedChanges, total: totalChanges, percentage });
        };

        // Handle removed files
        for (const file of removed) {
            await this.deleteFileChunks(deletionTargets, file);
            updateProgress(`Removed ${file}`);
        }

        // Handle modified and added files. #142: an added file may already have rows —
        // a snapshot that predates the collections does not know it — and an insert
        // does not replace rows with the same id.
        await this.deleteFilesChunks(deletionTargets, [...modified, ...added]);
        for (const file of [...modified, ...added]) updateProgress(`Deleted old chunks for ${file}`);

        // Handle added and modified files
        const filesToIndex = [...added, ...modified].map(f => path.join(codebasePath, f));

        let droppedChunks = 0;
        // index-versions: the chunks produced (dropped included), so a version build can
        // reconcile its row count against carried - deleted + inserted.
        let totalChunks = 0;
        let scanStatus: 'completed' | 'limit_reached' = 'completed';
        let processedFiles = 0;
        if (filesToIndex.length > 0) {
            const listResult = await this.processFileList(
                filesToIndex,
                codebasePath,
                (filePath, fileIndex, totalFiles) => {
                    updateProgress(`Indexed ${filePath} (${fileIndex}/${totalFiles})`);
                },
                splitter
            );
            droppedChunks = listResult.droppedChunks;
            totalChunks = listResult.totalChunks;
            scanStatus = listResult.status;
            processedFiles = listResult.processedFiles;
        }

        console.log(`[Context] ✅ Re-indexing complete. Added: ${added.length}, Removed: ${removed.length}, Modified: ${modified.length}`);
        if (headerMode !== 'off') {
            const r = this.chunkContextReport;
            console.log(`[Context] 🏷️  Header ${headerMode}: ${r.missing_contexts} chunk(s) without a generated context, ${r.header_truncated_embedding} embedding input(s) and ${r.header_truncated_index_text} index text(s) truncated by the header`);
        }
        // #138: the detected change set is not the processed set. The chunk
        // scan can stop at CHUNK_LIMIT part-way through it with zero rejected
        // batches — files past the cutoff were never embedded, so the #19 tap
        // sees nothing. Print what was actually processed against what was
        // detected, and hand the status to the caller so the run can fail.
        if (scanStatus === 'limit_reached') {
            console.log(`[Context] ⚠️  Processed: ${processedFiles} of ${filesToIndex.length} detected file(s) — the chunk limit stopped the scan`);
            console.error(`[Context] ❌ The index is INCOMPLETE: the chunk limit was reached before every detected file was processed`);
        }
        // #19: "Re-indexing complete! 100%" used to print even when whole
        // batches had been rejected. Say what was lost, and hand the count to
        // the caller so the run can fail.
        if (droppedChunks > 0) {
            console.error(`[Context] ❌ ${droppedChunks} chunk(s) were NOT indexed (rejected by the vector database) — the index is INCOMPLETE`);
        }
        progressCallback?.({ phase: 'Re-indexing complete!', current: totalChanges, total: totalChanges, percentage: 100 });

        return { added: added.length, removed: removed.length, modified: modified.length, droppedChunks, totalChunks, status: scanStatus, processedFiles, ...headerReport() };
    }

    /**
     * stale-snapshot-safe-updates (#143): refuse a change-set write whose merkle snapshot
     * was taken against other collections (e.g. a promoted side build), before anything
     * is deleted. A snapshot without a record predates it and is accepted.
     */
    async assertSnapshotBaseline(codebasePath: string): Promise<void> {
        const targets = this.collectionsOf(codebasePath).slice().sort();
        const reseed = 'node infra/with-retrieval-env.js node infra/reindex-resume.js --reseed --seed-only';
        let recorded: string[] | null;
        try {
            recorded = await FileSynchronizer.readBaseline(codebasePath);
            if (recorded !== null && !(Array.isArray(recorded) && recorded.every((name) => typeof name === 'string'))) throw new Error('no collection list');
        } catch (error: any) {
            throw new Error(`[Context] The collections record of the merkle snapshot for ${codebasePath} is unreadable (${error.message}); re-seed the snapshot from the served collections: ${reseed}`);
        }
        if (recorded && recorded.join(',') !== targets.join(',')) {
            throw new Error(`[Context] The merkle snapshot for ${codebasePath} was taken against ${recorded.join(', ')}, not ${targets.join(', ')}; re-seed it from the served collections first: ${reseed}`);
        }
    }

    /**
     * Delete chunks for a single file across the given collections.
     */
    /**
     * The rows of many files, one query per collection per 500 paths: a single-path query
     * costs ~400 ms on the served v8h2 collections (2026-09-17), a 500-path one ~270 ms.
     */
    async deleteFilesChunks(collectionNames: string[], relativePaths: string[]): Promise<void> {
        const quote = (p: string) => `"${p.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
        for (let i = 0; i < relativePaths.length; i += 500) {
            const batch = relativePaths.slice(i, i + 500);
            for (const target of collectionNames) {
                const rows = await this.vectorDatabase.query(target, `relativePath in [${batch.map(quote).join(', ')}]`, ['id']);
                const ids = rows.map(r => r.id as string).filter(id => id);
                for (let j = 0; j < ids.length; j += 5000) await this.vectorDatabase.delete(target, ids.slice(j, j + 5000));
                if (ids.length) console.log(`[Context] Deleted ${ids.length} chunks of ${batch.length} file(s) (${target})`);
            }
        }
    }

    private async deleteFileChunks(collectionNames: string | string[], relativePath: string): Promise<void> {
        const targets = Array.isArray(collectionNames) ? collectionNames : [collectionNames];
        const escapedPath = relativePath.replace(/\\/g, '\\\\');
        for (const target of targets) {
            const results = await this.vectorDatabase.query(
                target,
                `relativePath == "${escapedPath}"`,
                ['id']
            );

            if (results.length > 0) {
                const ids = results.map(r => r.id as string).filter(id => id);
                if (ids.length > 0) {
                    await this.vectorDatabase.delete(target, ids);
                    console.log(`[Context] Deleted ${ids.length} chunks for file ${relativePath} (${target})`);
                }
            }
        }
    }

    /**
     * Semantic search with unified implementation
     * @param codebasePath Codebase path to search in
     * @param query Search query
     * @param topK Number of results to return
     * @param threshold Similarity threshold
     */
    /**
     * @param queryShape knowledge-router: optional ground-truth query_shape
     *   hint (the eval harness passes the gold-set label). Production callers
     *   omit it; the concept-span quota then stays a no-op since routeQuery
     *   cannot infer `concept` from the deterministic classifiers.
     */
    async semanticSearch(codebasePath: string, query: string, topK: number = 5, threshold: number = 0.5, filterExpr?: string, queryShape?: string): Promise<SemanticSearchResult[]> {
        const isHybrid = this.getIsHybrid();
        const searchType = isHybrid === true ? 'hybrid search' : 'semantic search';
        console.log(`[Context] 🔍 Executing ${searchType}: "${query}" in ${codebasePath}`);

        // sweep-symbol-refs-pool-weight: arm the pre-rerank candidate dump for
        // this search, or leave both fields null so the merge collects nothing.
        this.candidateProvenance = (process.env.CANDIDATE_LOG_DIR || '').trim() ? new Map() : null;
        this.candidateDomainPools = this.candidateProvenance ? {} : null;
        this.pendingCandidateDump = null;
        this.lastNamedFamilyDemotion = null;

        const collectionName = this.getCollectionName(codebasePath);
        if (!(await this.vectorDatabase.hasCollection(collectionName))) {
            console.log(`[Context] ⚠️  Collection '${collectionName}' of ${codebasePath} does not exist. Please index the codebase first.`);
            return [];
        }
        console.log(`[Context] 🔍 Using collection: ${collectionName}`);
        await this.noteSearchedHeaderModes(codebasePath);

        if (isHybrid === true) {
            try {
                // Check collection stats to see if it has data
                await this.vectorDatabase.query(collectionName, '', ['id'], 1);
                console.log(`[Context] 🔍 Collection '${collectionName}' exists and appears to have data`);
            } catch (error) {
                console.log(`[Context] ⚠️  Collection '${collectionName}' exists but may be empty or not properly indexed:`, error);
            }

            // rag-query-static-rewrite: apply env-gated query rewriters before
            // the retrieval fan-out. `applyRewriting` is a pure function: when
            // all flags are off it returns kind='single' with empty extras
            // (no-op, behavior identical to pre-change baseline).
            const rewriteFlags = this.getRewriteFlags();
            const rewrite = applyRewriting(query, rewriteFlags);
            this.logQueryRewrite(query, rewrite, rewriteFlags);

            // knowledge-router: aggregate every per-query routing decision in
            // one place so it is visible in diagnostics and the eval dump.
            const channelWeightsEnabled = this.getQueryRouterChannelWeights();
            const conceptQuotaEnabled = this.getConceptSpanQuota();
            const route = routeQuery(query, {
                shapeHint: queryShape as QueryShape | undefined,
                channelWeightsEnabled,
                conceptQuotaEnabled,
            });
            // Only thread channel weights into the pipeline when the flag is
            // on; otherwise `undefined` keeps buildInnerRerankStrategy on the
            // env-static path (byte-identical pre-change behaviour).
            const routedChannelWeights = channelWeightsEnabled ? route.channelWeights : undefined;
            const cw = route.channelWeights;
            console.log(
                `[query-router] lexical_form=${route.lexical_form} query_shape=${route.query_shape} ` +
                `channelWeights=${channelWeightsEnabled ? `${cw.dense}/${cw.sparse_learned}/${cw.sparse_bm25}` : 'static-default'} ` +
                `conceptQuota=${route.conceptQuota}`,
            );

            const multiQuery = this.getMultiQuery();
            const rerankerInputK = this.hasReranker() ? this.getRerankerInputK() : 0;
            const PER_POOL_K = Math.max(topK * 5, 25, rerankerInputK);
            const mergeLimit = this.hasReranker()
                ? Math.max(rerankerInputK, topK * 3, 30)
                : Math.max(topK * 3, 30);

            let mergedResults: SemanticSearchResult[];

            if (multiQuery) {
                console.log(`[Context] 🔍 MULTI_QUERY=true → running the doc-pool hybrid search (PER_POOL_K=${PER_POOL_K})`);

                let mergedPreGraph: HybridSearchResult[];
                // Used by the prose-graph re-merge below.
                let mergePools: { results: HybridSearchResult[]; weight: number; name?: string }[] = [];
                let docPool: HybridSearchResult[] = [];

                if (rewrite.kind === 'split' && rewrite.left && rewrite.right) {
                    // Comparison-split fan-out: run the per-subject pipeline
                    // twice, outer-RRF the two pre-graph merges with weights
                    // 0.5/0.5. The prose-graph expansion (if enabled) runs once
                    // on the outer-merged result with a single-pool re-merge.
                    console.log(`[Context] 🔀 split fan-out: left="${rewrite.left}" right="${rewrite.right}"`);
                    const [leftRun, rightRun] = await Promise.all([
                        this.runSubjectHybridPipeline(
                            rewrite.left,
                            rewrite.sparseExtra,
                            collectionName,
                            filterExpr,
                            PER_POOL_K,
                            mergeLimit,
                            routedChannelWeights,
                        ),
                        this.runSubjectHybridPipeline(
                            rewrite.right,
                            rewrite.sparseExtra,
                            collectionName,
                            filterExpr,
                            PER_POOL_K,
                            mergeLimit,
                            routedChannelWeights,
                        ),
                    ]);
                    mergedPreGraph = this.weightedRrfMerge(
                        [
                            { results: leftRun.mergedPreGraph, weight: 0.5, name: 'splitLeft' },
                            { results: rightRun.mergedPreGraph, weight: 0.5, name: 'splitRight' },
                        ],
                        mergeLimit,
                        this.getRrfK(),
                    );
                    mergePools = [{ results: mergedPreGraph, weight: 1.0 }];
                    docPool = [...leftRun.docPool, ...rightRun.docPool];
                } else {
                    const single = await this.runSubjectHybridPipeline(
                        query,
                        rewrite.sparseExtra,
                        collectionName,
                        filterExpr,
                        PER_POOL_K,
                        mergeLimit,
                        routedChannelWeights,
                    );
                    mergedPreGraph = single.mergedPreGraph;
                    mergePools = single.mergePools;
                    docPool = single.docPool;
                }

                let semanticMerged: SemanticSearchResult[] = mergedPreGraph.map((r) => this.toSemanticResult(r));

                // prose-graph-deterministic §4: optional prose-graph
                // expansion. Seeds come from the doc-pool top-K; their 1-hop
                // neighbours form a separate `prose_graph_pool` merged into
                // the outer weighted RRF with a reduced weight, before the
                // reranker. Default-OFF → the index is never loaded and this
                // block is a full no-op.
                if (this.getProseGraphExpand()) {
                    const proseGraphIndex = this.loadProseGraphIndex(codebasePath);
                    if (proseGraphIndex) {
                        // Prefer doc-pool hits as seeds; fall back to the
                        // merged top-K when the doc pool is empty.
                        const proseSeedK = this.getProseGraphSeedK();
                        const proseSeeds = (docPool.length > 0
                            ? docPool.map((r) => this.toSemanticResult(r))
                            : semanticMerged).slice(0, proseSeedK);
                        const cap = this.hasReranker() ? this.getRerankerInputK() : DEFAULT_RERANKER_INPUT_K;
                        const neighbourIds = collectProseGraphCandidateIds(proseSeeds, proseGraphIndex, cap).slice(0, cap);
                        if (neighbourIds.length > 0) {
                            const fetched = (await this.fetchChunksByIds(codebasePath, neighbourIds, filterExpr)).slice(0, cap);
                            if (fetched.length > 0) {
                                const proseGraphMerge = [
                                    ...mergePools,
                                    { results: fetched, weight: this.getProseGraphPoolWeight(), name: 'proseGraph' },
                                ];
                                const reMerged = this.weightedRrfMerge(
                                    proseGraphMerge,
                                    mergeLimit,
                                    this.getRrfK(),
                                );
                                const proseGraphIds = new Set(fetched.map((c) => c.document.id));
                                semanticMerged = reMerged.map((r) => {
                                    const s = this.toSemanticResult(r);
                                    if (s.chunk_id && proseGraphIds.has(s.chunk_id)) s.pool = 'proseGraph';
                                    return s;
                                });
                                console.log(`[Context] 🪢 prose-graph expansion: ${neighbourIds.length} candidates, ${fetched.length} fetched, weight=${this.getProseGraphPoolWeight()}`);
                            } else if (!filterExpr?.trim() && Date.now() - this.staleProseGraphChunkWarnedAt > 60_000) {
                                this.staleProseGraphChunkWarnedAt = Date.now();
                                console.warn(`[Context] ⚠️ prose-graph points to ${neighbourIds.length} chunk_id(s) not present in the prose collection; consider rebuild`);
                            }
                        }
                    }
                }

                mergedResults = semanticMerged;
            } else {
                console.log(`[Context] 🔍 MULTI_QUERY=false → single-pool hybrid search`);
                // When reranker is active, pull a wider pool for it to
                // arbitrate over; otherwise topK is enough.
                const singleLimit = this.hasReranker()
                    ? Math.max(this.getRerankerInputK(), topK)
                    : topK;
                console.log(`[Context] 🔍 Generating embeddings for query: "${query}"`);
                const queryEmbedding: EmbeddingVector = await this.embedding.embed(query);
                console.log(`[Context] ✅ Generated embedding vector with dimension: ${queryEmbedding.vector.length}`);
                const innerRerank = this.buildInnerRerankStrategy(
                    this.queriesLearnedSparse(queryEmbedding),
                    routedChannelWeights,
                );
                const searchResults: HybridSearchResult[] = await this.vectorDatabase.hybridSearch(
                    collectionName,
                    this.buildHybridRequests(queryEmbedding, query, rewrite.sparseExtra, singleLimit),
                    {
                        rerank: innerRerank,
                        limit: singleLimit,
                        filterExpr,
                    }
                );
                mergedResults = searchResults.map((r) => this.toSemanticResult(r));
            }

            console.log(`[Context] 🔍 Raw merged results count: ${mergedResults.length}`);
            const dedupedResults = this.deduplicateResults(mergedResults);
            console.log(`[Context] ✅ Found ${mergedResults.length} results, ${dedupedResults.length} after dedup`);

            this.maybeStagePreRerankCandidates(query, dedupedResults);

            // Every query goes through the reranker when one is attached (the
            // qualified-name bypass was tuned for code rows and left with them).
            const finalResults = await this.applyReranker(query, dedupedResults, topK);

            // knowledge-router: concept-span content-type quota. Runs AFTER
            // the reranker (unlike applyGuaranteeSlots, which is off when a
            // reranker is active) and only for query_shape=concept. No-op
            // when the quota is disabled or the route is not concept-shaped.
            const conceptResults = route.conceptQuota
                ? this.applyConceptSpanQuota(finalResults, dedupedResults, topK)
                : finalResults;
            // prefer-the-named-engine-family: prose from outside every engine
            // family the query names moves below the rest; nothing is dropped.
            // No-op unless NAMED_FAMILY_DOC_DEMOTION=true.
            const quotaResults = this.applyNamedFamilyDocDemotion(query, conceptResults, codebasePath);

            if (quotaResults.length > 0) {
                console.log(`[Context] 🔍 Top result score: ${quotaResults[0].score}, path: ${quotaResults[0].relativePath}`);
            }
            this.flushPreRerankCandidateDump(quotaResults, { topK, multiQuery });
            return quotaResults;
        } else {
            // Regular semantic search
            // 1. Generate query vector
            const queryEmbedding: EmbeddingVector = await this.embedding.embed(query);

            // 2. Search in vector database
            const searchResults: VectorSearchResult[] = await this.vectorDatabase.search(
                collectionName,
                queryEmbedding.vector,
                { topK, threshold, filterExpr }
            );

            // 3. Convert to semantic search result format
            const results: SemanticSearchResult[] = searchResults.map(result => ({
                content: result.document.content,
                relativePath: result.document.relativePath,
                startLine: result.document.startLine,
                endLine: result.document.endLine,
                language: result.document.metadata.language || 'unknown',
                score: result.score,
                content_type: result.document.content_type,
                symbol_name: result.document.symbol_name,
                symbol_kind: result.document.symbol_kind,
                parent_symbol: result.document.parent_symbol,
                heading_path: parseHeadingPath(result.document.heading_path),
                chunk_id: result.document.id,
                imports: parseStringArray(result.document.imports),
                extends: result.document.extends,
                implements: parseStringArray(result.document.implements),
                mentioned_symbols: parseStringArray(result.document.mentioned_symbols),
                ...(result.document.metadata?.skeleton === true ? { skeleton: true } : {}),
            }));

            const dedupedResults = this.deduplicateResults(results);
            console.log(`[Context] ✅ Found ${results.length} results, ${dedupedResults.length} after dedup`);
            // prefer-the-named-engine-family: the same final step as the hybrid path.
            return this.applyNamedFamilyDocDemotion(query, dedupedResults, codebasePath);
        }
    }

    /**
     * Batch-fetch chunks of the prose collection by Milvus primary key. Returns
     * HybridSearchResult[] with score=1 (ranking within the prose-graph pool
     * comes from the weighted RRF over its insertion order). Missing ids are
     * silently dropped.
     */
    private async fetchChunksByIds(
        codebasePath: string,
        ids: string[],
        scopeFilter?: string,
    ): Promise<HybridSearchResult[]> {
        if (ids.length === 0) return [];
        // Sanitize ids to a Milvus filter expression. id is VarChar PK;
        // we wrap each id in double-quotes and rely on the chunk_id format
        // (`chunk_<hex16>`) being filter-safe by construction.
        const safeIds = ids
            .filter((id) => typeof id === 'string' && /^[A-Za-z0-9_-]+$/.test(id))
            .map((id) => `"${id}"`);
        if (safeIds.length === 0) return [];
        // An id outside the caller's scope does not come back, like a stale id.
        const scope = scopeFilter?.trim();
        const filter = scope ? `id in [${safeIds.join(',')}] and (${scope})` : `id in [${safeIds.join(',')}]`;
        const outputFields = [
            'id', 'content', 'relativePath', 'startLine', 'endLine', 'fileExtension', 'metadata',
            'content_type', 'symbol_kind', 'symbol_name', 'parent_symbol', 'heading_path',
            'imports', 'extends', 'implements', 'mentioned_symbols',
        ];

        const targets: string[] = [this.getCollectionName(codebasePath)];

        const byId = new Map<string, Record<string, any>>();
        for (const target of targets) {
            if (byId.size >= ids.length) break; // every id resolved already
            let rows: Record<string, any>[] = [];
            try {
                rows = await this.vectorDatabase.query(target, filter, outputFields, ids.length);
            } catch (err) {
                console.warn(`[Context] ⚠️ fetchChunksByIds query failed on ${target}: ${err}`);
                continue;
            }
            for (const row of rows) {
                const id = row?.id;
                if (typeof id === 'string' && !byId.has(id)) byId.set(id, row);
            }
        }
        // Preserve the input ordering so the weighted RRF reflects the
        // graph traversal order rather than Milvus's storage order.
        const out: HybridSearchResult[] = [];
        for (const id of ids) {
            const row = byId.get(id);
            if (!row) continue;
            let metadata: Record<string, any> = {};
            try {
                metadata = JSON.parse(row.metadata || '{}');
            } catch {
                /* malformed json — leave empty */
            }
            out.push({
                document: {
                    id,
                    vector: [],
                    content: row.content || '',
                    relativePath: row.relativePath || '',
                    startLine: row.startLine || 0,
                    endLine: row.endLine || 0,
                    fileExtension: row.fileExtension || '',
                    metadata,
                    content_type: row.content_type ?? undefined,
                    symbol_kind: row.symbol_kind ?? undefined,
                    symbol_name: row.symbol_name ?? undefined,
                    parent_symbol: row.parent_symbol ?? undefined,
                    heading_path: row.heading_path ?? undefined,
                    imports: row.imports ?? undefined,
                    extends: row.extends ?? undefined,
                    implements: row.implements ?? undefined,
                    mentioned_symbols: row.mentioned_symbols ?? undefined,
                },
                score: 1,
            });
        }
        return out;
    }

    /**
     * Project a HybridSearchResult onto the SemanticSearchResult shape that
     * external callers consume.
     */
    private toSemanticResult(result: HybridSearchResult): SemanticSearchResult {
        return {
            content: result.document.content,
            relativePath: result.document.relativePath,
            startLine: result.document.startLine,
            endLine: result.document.endLine,
            language: result.document.metadata?.language || 'unknown',
            score: result.score,
            content_type: result.document.content_type,
            symbol_name: result.document.symbol_name,
            symbol_kind: result.document.symbol_kind,
            parent_symbol: result.document.parent_symbol,
            heading_path: parseHeadingPath(result.document.heading_path),
            // rag-graph-layer Phase 1.3: surface graph-edge fields and the
            // chunk_id so search-side graph-expansion can hop without an
            // extra Milvus fetch per neighbour.
            chunk_id: result.document.id,
            imports: parseStringArray(result.document.imports),
            extends: result.document.extends,
            implements: parseStringArray(result.document.implements),
            mentioned_symbols: parseStringArray(result.document.mentioned_symbols),
            ...(result.document.metadata?.skeleton === true ? { skeleton: true } : {}),
        };
    }

    /**
     * prose-graph-mcp-tool: public accessor for the lazily-cached per-codebase
     * prose-graph side-index, used by the agent-callable `expand_context` MCP
     * tool. Reuses the same in-process cache as the (archived, default-off)
     * silent-pool path, so repeat calls within one process do not re-read disk
     * (spec «Index loaded once and cached»). Returns null on
     * missing/unparseable/version-mismatch (spec «Side-index missing or
     * unparseable» → graceful-off); the caller renders the unavailable message.
     */
    public getProseGraphIndex(codebasePath: string): ProseGraphIndex | null {
        return this.loadProseGraphIndex(codebasePath);
    }

    /**
     * prose-graph-mcp-tool: batch-fetch prose-collection chunks by chunk_id
     * for `expand_context`, projected onto the external SemanticSearchResult
     * shape, from the prose collection. Stale ids absent from Milvus are
     * silently dropped (spec «Stale neighbour chunk_id skipped without
     * error»), so the returned array may be shorter than `ids`; input order
     * is preserved for the surviving ids.
     */
    public async fetchProseChunksByIds(
        codebasePath: string,
        ids: string[],
    ): Promise<SemanticSearchResult[]> {
        const fetched = await this.fetchChunksByIds(codebasePath, ids);
        return fetched.map((r) => this.toSemanticResult(r));
    }

    /**
     * Weighted Reciprocal Rank Fusion across pools that already came back
     * from per-domain hybrid_search calls.
     *
     *   score(d) = Σ_pools weight_pool * 1 / (k_rrf + rank_in_pool(d))
     *
     * Documents that appear in multiple pools accumulate score, so a strong
     * cross-domain hit naturally rises. The pool weights come from the
     * intent classifier, so a code-shaped query nudges code-domain hits up
     * without ever excluding doc-domain hits.
     */
    private weightedRrfMerge(
        pools: { results: HybridSearchResult[]; weight: number; name?: string }[],
        k: number,
        kRrf: number = 60
    ): HybridSearchResult[] {
        const scoreById = new Map<string, number>();
        const docById = new Map<string, HybridSearchResult>();

        for (const pool of pools) {
            const { results, weight } = pool;
            for (let rank = 0; rank < results.length; rank++) {
                const r = results[rank];
                const id = r.document.id;
                if (!id) continue;
                const contribution = weight / (kRrf + rank + 1);
                scoreById.set(id, (scoreById.get(id) || 0) + contribution);
                if (this.candidateProvenance && pool.name) {
                    this.noteCandidatePool(id, pool.name, rank + 1);
                }
                if (!docById.has(id)) {
                    docById.set(id, r);
                }
            }
        }

        return Array.from(scoreById.entries())
            .map(([id, score]) => {
                const r = docById.get(id)!;
                return { document: r.document, score } as HybridSearchResult;
            })
            .sort((a, b) => b.score - a.score)
            .slice(0, k);
    }

    /**
     * Phase 2: cross-encoder rerank over the merged candidate pool.
     *
     * Takes the top RERANKER_INPUT_K from `candidates` (already deduped),
     * sends them to the reranker together with the query, sorts by the
     * returned scores, then keeps the top RERANKER_OUTPUT_K (or `topK`,
     * whichever is larger) before slicing to `topK` for the caller.
     *
     * On reranker error we fall back to RRF order — search must not fail
     * because the sidecar hiccupped.
     */
    private async applyReranker(
        query: string,
        candidates: SemanticSearchResult[],
        topK: number,
    ): Promise<SemanticSearchResult[]> {
        if (!this.reranker || candidates.length === 0) {
            return candidates.slice(0, topK);
        }

        const inputK = Math.min(this.getRerankerInputK(), candidates.length);
        const outputK = Math.max(this.getRerankerOutputK(), topK);
        const slice = candidates.slice(0, inputK);
        const docs = this.rerankerPassages(query, slice);

        let rerankResults;
        try {
            const t0 = Date.now();
            rerankResults = await this.reranker.rerank(query, docs);
            console.log(`[Context] 🎯 reranker (${this.reranker.getProvider()}) ranked ${docs.length} candidates in ${Date.now() - t0}ms`);
        } catch (err) {
            console.warn(`[Context] ⚠️ reranker failed, falling back to RRF order: ${err}`);
            return candidates.slice(0, topK);
        }

        rerankResults.sort((a, b) => b.score - a.score);
        const reranked: SemanticSearchResult[] = [];
        for (const r of rerankResults) {
            const src = slice[r.index];
            if (!src) continue;
            reranked.push({ ...src, score: r.score });
            if (reranked.length >= outputK) break;
        }

        return reranked.slice(0, topK);
    }

    /**
     * knowledge-router: concept-span content-type quota. For
     * query_shape=concept, guarantee the post-reranker top-N spans >=2
     * distinct content_types from {doc, code, code_example}.
     *
     * This runs AFTER the reranker and perturbs its order minimally: it promotes
     * exactly ONE chunk of a missing content_type — the highest-RRF-ranked
     * such candidate — evicting the lowest-ranked chunk of the
     * over-represented type. No-op when the top-N already spans >=2 types or
     * no candidate of a missing type exists anywhere in the pool.
     *
     * `candidatePool` is the pre-rerank merged+deduped pool, in weighted-RRF
     * order — the best available rank for candidates that did not survive
     * into the reranked top-N.
     */
    private applyConceptSpanQuota(
        finalResults: SemanticSearchResult[],
        candidatePool: SemanticSearchResult[],
        topK: number,
    ): SemanticSearchResult[] {
        const SPAN_TYPES = new Set(['doc', 'code', 'code_example']);
        const top = finalResults.slice(0, topK);

        const present = new Set<string>();
        for (const r of top) {
            const ct = r.content_type || '';
            if (SPAN_TYPES.has(ct)) present.add(ct);
        }
        if (present.size >= 2) {
            return finalResults;
        }

        const dedupKey = (r: SemanticSearchResult) => `${r.relativePath}#${r.startLine}-${r.endLine}`;
        const inTop = new Set(top.map(dedupKey));

        // Highest-RRF-ranked candidate of a span-type not yet represented.
        const promote = candidatePool.find((r) => {
            const ct = r.content_type || '';
            return SPAN_TYPES.has(ct) && !present.has(ct) && !inTop.has(dedupKey(r));
        });
        if (!promote) {
            console.log('[concept-quota] no candidate of a missing content_type — top-N unchanged');
            return finalResults;
        }

        // Evict the lowest-ranked chunk of the over-represented span-type;
        // fall back to the last slot when the top-N has no span-type chunk
        // (e.g. all `docstring`) so the promoted type still enters top-N.
        let evictIdx = -1;
        for (let i = top.length - 1; i >= 0; i--) {
            const ct = top[i].content_type || '';
            if (SPAN_TYPES.has(ct) && present.has(ct)) { evictIdx = i; break; }
        }
        if (evictIdx === -1) {
            evictIdx = top.length - 1;
        }
        if (evictIdx < 0) {
            return finalResults;
        }

        const result = [...top];
        const evicted = result[evictIdx];
        result[evictIdx] = promote;
        console.log(
            `[concept-quota] promoted ${promote.content_type} chunk ${dedupKey(promote)} ` +
            `→ slot ${evictIdx + 1}, evicted ${evicted.content_type} ${dedupKey(evicted)}`,
        );
        return result;
    }

    /**
     * sweep-symbol-refs-pool-weight: record which pool contributed a chunk to
     * the merge, and at what rank inside that pool. Only called while the
     * candidate dump is on. A chunk found by two pools keeps one entry per
     * pool, at its best (lowest) rank, so a subject fanned out twice does not
     * read as two different findings.
     */
    private noteCandidatePool(id: string, pool: string, rank: number): void {
        if (!this.candidateProvenance) return;
        const entries = this.candidateProvenance.get(id);
        if (!entries) {
            this.candidateProvenance.set(id, [{ pool, rank }]);
            return;
        }
        const existing = entries.find((e) => e.pool === pool);
        if (!existing) entries.push({ pool, rank });
        else if (rank < existing.rank) existing.rank = rank;
    }

    /**
     * Key a result the way the provenance map is keyed. `chunk_id` is the
     * Milvus primary key and is present on every hybrid path; the line-range
     * fallback only matters for results that never went through a merge.
     */
    private candidateKey(r: SemanticSearchResult): string {
        return r.chunk_id || `${r.relativePath}:${r.startLine}-${r.endLine}`;
    }

    /**
     * Diagnostic dump of the post-merge / pre-rerank candidate pool.
     * Triggered only when env CANDIDATE_LOG_DIR is set; one JSON file per
     * query, named by env CANDIDATE_LOG_QID (or a sha1 prefix of the query
     * if QID is not provided).
     *
     * Staged here rather than written here: `survived` is only knowable once
     * the reranker has cut the pool and the post-processing has run, so the
     * rows wait for flushPreRerankCandidateDump().
     */
    private maybeStagePreRerankCandidates(query: string, candidates: SemanticSearchResult[]): void {
        if (!this.candidateProvenance) return;
        // The whole reranker input (50 at the served bound, as before); without a reranker the
        // old top-50. measure-and-floor-the-code-pool-at-the-merge reads a wider bound whole.
        const limit = this.hasReranker() ? this.getRerankerInputK() : 50;
        const rows: PreRerankCandidateRow[] = candidates.slice(0, limit).map((r, i) => ({
            rank: i + 1,
            chunk_id: r.chunk_id ?? null,
            relativePath: r.relativePath,
            startLine: r.startLine,
            endLine: r.endLine,
            symbol_name: r.symbol_name ?? null,
            parent_symbol: r.parent_symbol ?? null,
            content_type: r.content_type ?? null,
            score: typeof r.score === 'number' ? Number(r.score.toFixed(6)) : r.score,
            pools: (this.candidateProvenance!.get(this.candidateKey(r)) || [])
                .map((e) => ({ ...e }))
                .sort((a, b) => a.rank - b.rank),
            survived: false,
            finalRank: null,
        }));
        this.pendingCandidateDump = { query, rows };
    }

    /**
     * Write the staged dump, marking which candidates are still in the results
     * the caller receives. No-op when the dump is off or nothing was staged
     * (an error between the merge and the return leaves no file, the same way
     * an errored query leaves no metrics).
     */
    private flushPreRerankCandidateDump(
        finalResults: SemanticSearchResult[],
        meta: {
            topK: number;
            multiQuery: boolean;
        },
    ): void {
        const staged = this.pendingCandidateDump;
        this.pendingCandidateDump = null;
        if (!staged) return;
        const dir = (process.env.CANDIDATE_LOG_DIR || '').trim();
        if (!dir) return;
        try {
            fs.mkdirSync(dir, { recursive: true });
            const qidRaw = (process.env.CANDIDATE_LOG_QID || '').trim();
            const safeQid = qidRaw
                ? qidRaw.replace(/[^A-Za-z0-9_.-]/g, '_')
                : crypto.createHash('sha1').update(staged.query).digest('hex').slice(0, 12);
            const finalRankByKey = new Map<string, number>();
            finalResults.forEach((r, i) => {
                const key = this.candidateKey(r);
                if (!finalRankByKey.has(key)) finalRankByKey.set(key, i + 1);
            });
            for (const row of staged.rows) {
                const key = row.chunk_id || `${row.relativePath}:${row.startLine}-${row.endLine}`;
                const finalRank = finalRankByKey.get(key);
                row.finalRank = finalRank ?? null;
                row.survived = finalRank !== undefined;
            }
            const payload = {
                qid: qidRaw || null,
                query: staged.query,
                generatedAt: new Date().toISOString(),
                count: staged.rows.length,
                survived: staged.rows.filter((r) => r.survived).length,
                // `survived` is measured at the list the caller receives —
                // topK — which is the cut every gate metric reads. The
                // reranker's own bounds are stated beside it because they are
                // NOT the same number (topK=10 against RERANKER_OUTPUT_K=15 in
                // the eval harness), and a reader that confuses the two
                // undercounts what lived.
                topK: meta.topK,
                rerankerInputK: this.hasReranker() ? this.getRerankerInputK() : null,
                rerankerOutputK: this.hasReranker() ? this.getRerankerOutputK() : null,
                // MULTI_QUERY=false never reaches weightedRrfMerge, so every
                // row would read `pools: []` — absence of provenance, not
                // absence of the pool.
                multiQuery: meta.multiQuery,
                // The prose-graph re-merge rebuilds from the base pools; with it
                // off (served), `pools` is exact.
                proseGraphExpand: this.getProseGraphExpand(),
                candidates: staged.rows,
                // Each domain pool before the merge, in its own order; a
                // comparison split lists both subjects' rows, told apart by
                // `subject`.
                domain_pools: this.candidateDomainPools ?? {},
            };
            fs.writeFileSync(path.join(dir, `${safeQid}.json`), JSON.stringify(payload, null, 2));
        } catch (err) {
            console.warn(`[Context] ⚠️ candidate dump failed: ${err}`);
        }
    }

    /**
     * Deduplicate search results by file + line range overlap.
     * Keeps higher-scored result when two results from the same file overlap >50%.
     *
     * Phase B (rag-code-intent-recall): when CANONICAL_DEDUP is enabled (default
     * true), follow up with a path-cluster preference pass — within each
     * (symbol_name, basename) cluster of >1 result, demote any path containing a
     * marker from PATH_DEMOTE_MARKERS in favour of canonical paths. This breaks
     * ties from vendored / re-implementation / generated copies of the same
     * symbol, language-agnostically.
     */
    private deduplicateResults(results: SemanticSearchResult[]): SemanticSearchResult[] {
        const kept: SemanticSearchResult[] = [];

        for (const result of results) {
            const overlaps = kept.some((existing) => {
                if (existing.relativePath !== result.relativePath) return false;
                // A skeleton's range spans its members, but its text holds none of their bodies, and
                // a member holds none of the skeleton's fields: neither stands for the other.
                if (existing.skeleton || result.skeleton) return false;
                const overlapStart = Math.max(existing.startLine, result.startLine);
                const overlapEnd = Math.min(existing.endLine, result.endLine);
                if (overlapStart > overlapEnd) return false;
                // Line ranges are inclusive (endLine = startLine + N - 1).
                const overlapSize = overlapEnd - overlapStart + 1;
                const resultSize = result.endLine - result.startLine + 1;
                return resultSize > 0 && overlapSize / resultSize > 0.5;
            });
            if (!overlaps) {
                kept.push(result);
            }
        }

        return this.applyContentDedup(this.applyCanonicalDedup(kept));
    }

    /**
     * identical-results-take-one-slot: rows whose text is the same (line endings and
     * outer whitespace aside) are one piece of evidence. Under CANONICAL_DEDUP_CONTENT=on the
     * earliest (best merged rank) survives and lists the others in `alsoAt`; the
     * reranker reads content only, so the twins would have tied anyway. Runs before
     * the reranker, so the freed slots are filled by the next candidates. Default off.
     */
    private applyContentDedup(results: SemanticSearchResult[]): SemanticSearchResult[] {
        if ((process.env.CANONICAL_DEDUP_CONTENT || '').trim().toLowerCase() !== 'on') return results;
        const byText = new Map<string, SemanticSearchResult>();
        const kept: SemanticSearchResult[] = [];
        for (const r of results) {
            // Exact text, line endings aside: indentation can be meaning, so no whitespace is folded.
            const text = (r.content || '').replace(/\r\n/g, '\n').trim();
            const first = text ? byText.get(text) : undefined;
            if (!first) {
                if (text) byText.set(text, r);
                kept.push(r);
                continue;
            }
            (first.alsoAt ??= []).push(`${r.relativePath}:${r.startLine}-${r.endLine}`);
        }
        if (kept.length < results.length) {
            console.log(`[Context] 🧬 content dedup: ${results.length - kept.length} identical row(s) collapsed`);
        }
        return kept;
    }

    /**
     * Phase B (rag-code-intent-recall): collapse each (symbol_name, basename)
     * cluster down to its canonical path (no demote-marker in path). Among
     * multiple canonicals, keep the shortest path (fewest segments). Among ties,
     * the earliest row. CANONICAL_DEDUP=path keeps every row of the winner's
     * path; the default keeps the winning row only. No-op when the cluster has zero
     * canonicals (all clones) — leaves the cluster untouched so we never
     * accidentally drop the only available match.
     */
    private applyCanonicalDedup(results: SemanticSearchResult[]): SemanticSearchResult[] {
        const mode = (process.env.CANONICAL_DEDUP || 'true').trim().toLowerCase();
        if (mode === 'false') {
            return results;
        }
        const markers = this.getPathDemoteMarkers();
        if (markers.length === 0) return results;

        const basenameOf = (p: string): string => {
            const i = p.lastIndexOf('/');
            return i === -1 ? p : p.slice(i + 1);
        };
        const segmentCount = (p: string): number => p.split('/').length;
        const hasDemoteMarker = (p: string): boolean => {
            const segments = p.split('/');
            return segments.some((seg) => markers.includes(seg));
        };

        type Indexed = { result: SemanticSearchResult; idx: number };
        const clusters = new Map<string, Indexed[]>();
        const order: Indexed[] = results.map((r, idx) => ({ result: r, idx }));
        for (const item of order) {
            const sym = item.result.symbol_name;
            if (!sym) continue;
            const base = basenameOf(item.result.relativePath || '');
            if (!base) continue;
            const key = `${sym} ${base}`;
            const bucket = clusters.get(key) || [];
            bucket.push(item);
            clusters.set(key, bucket);
        }

        const dropIdx = new Set<number>();
        for (const bucket of clusters.values()) {
            if (bucket.length <= 1) continue;
            const canonicals = bucket.filter((b) => !hasDemoteMarker(b.result.relativePath || ''));
            if (canonicals.length === 0) continue; // all clones — leave intact
            // Pick the winning canonical: shortest path, then earliest rank.
            canonicals.sort((a, b) => {
                const segDelta = segmentCount(a.result.relativePath) - segmentCount(b.result.relativePath);
                if (segDelta !== 0) return segDelta;
                return a.idx - b.idx;
            });
            // `path`: rows of one path are never clones of each other (pieces of one
            // class, overloads in one file), so the winning path keeps every row.
            const winner = canonicals[0];
            for (const item of bucket) {
                const keep = mode === 'path'
                    ? item.result.relativePath === winner.result.relativePath
                    : item.idx === winner.idx;
                if (!keep) dropIdx.add(item.idx);
            }
        }

        if (dropIdx.size === 0) return results;
        return order.filter((item) => !dropIdx.has(item.idx)).map((item) => item.result);
    }

    private static DEFAULT_PATH_DEMOTE_MARKERS = [
        '_std', 'vendor', 'node_modules', 'dist', 'build', 'generated',
        '__pycache__', 'target', 'out', '.venv', 'venv', 'site-packages',
    ];

    private getPathDemoteMarkers(): string[] {
        const raw = (process.env.PATH_DEMOTE_MARKERS || '').trim();
        if (!raw) return Context.DEFAULT_PATH_DEMOTE_MARKERS;
        return raw.split(',').map((s) => s.trim()).filter((s) => s.length > 0);
    }

    /**
     * Check if index exists for codebase
     *
     * Asks every collection of the address (#152): `collectionsOf`.
     *
     * @param codebasePath Codebase path to check
     * @returns Whether index exists
     */
    async hasIndex(codebasePath: string): Promise<boolean> {
        for (const name of this.collectionsOf(codebasePath)) {
            if (await this.vectorDatabase.hasCollection(name)) return true;
        }
        return false;
    }

    /**
     * Clear index
     * @param codebasePath Codebase path to clear index for
     * @param progressCallback Optional progress callback function
     */
    async clearIndex(
        codebasePath: string,
        progressCallback?: (progress: { phase: string; current: number; total: number; percentage: number }) => void
    ): Promise<void> {
        console.log(`[Context] 🧹 Cleaning index data for ${codebasePath}...`);

        progressCallback?.({ phase: 'Checking existing index...', current: 0, total: 100, percentage: 0 });

        // Clearing removes the WHOLE address (#152), so a cleared codebase cannot
        // resurrect itself from surviving rows.
        const names = this.collectionsOf(codebasePath);

        progressCallback?.({ phase: 'Removing index data...', current: 50, total: 100, percentage: 50 });

        for (const name of names) {
            if (await this.vectorDatabase.hasCollection(name)) {
                await this.vectorDatabase.dropCollection(name);
            }
        }

        // Delete snapshot file
        await FileSynchronizer.deleteSnapshot(codebasePath);

        progressCallback?.({ phase: 'Index cleared', current: 100, total: 100, percentage: 100 });
        console.log('[Context] ✅ Index data cleaned');
    }

    /**
     * Update ignore patterns (merges with default patterns and existing patterns)
     * @param ignorePatterns Array of ignore patterns to add to defaults
     */
    updateIgnorePatterns(ignorePatterns: string[]): void {
        // Merge with default patterns and any existing custom patterns, avoiding duplicates
        const mergedPatterns = [...DEFAULT_IGNORE_PATTERNS, ...ignorePatterns];
        this.baseIgnorePatterns = this.dedupePatterns(mergedPatterns);
        this.ignorePatterns = [...this.baseIgnorePatterns];
        console.log(`[Context] 🚫 Updated ignore patterns: ${ignorePatterns.length} new + ${DEFAULT_IGNORE_PATTERNS.length} default = ${this.ignorePatterns.length} total patterns`);
    }

    /**
     * Add custom ignore patterns (from MCP or other sources) without replacing existing ones
     * @param customPatterns Array of custom ignore patterns to add
     */
    addCustomIgnorePatterns(customPatterns: string[]): void {
        if (customPatterns.length === 0) return;

        // Merge persistent base patterns with new custom patterns, avoiding duplicates.
        const mergedPatterns = [...this.baseIgnorePatterns, ...customPatterns];
        this.baseIgnorePatterns = this.dedupePatterns(mergedPatterns);
        this.ignorePatterns = [...this.baseIgnorePatterns];
        console.log(`[Context] 🚫 Added ${customPatterns.length} custom ignore patterns. Total: ${this.ignorePatterns.length} patterns`);
    }

    /**
     * Reset ignore patterns to defaults only
     */
    resetIgnorePatternsToDefaults(): void {
        this.baseIgnorePatterns = [...DEFAULT_IGNORE_PATTERNS];
        this.ignorePatterns = [...this.baseIgnorePatterns];
        console.log(`[Context] 🔄 Reset ignore patterns to defaults: ${this.ignorePatterns.length} patterns`);
    }

    /**
     * Update embedding instance
     * @param embedding New embedding instance
     */
    updateEmbedding(embedding: Embedding): void {
        this.embedding = embedding;
        console.log(`[Context] 🔄 Updated embedding provider: ${embedding.getProvider()}`);
    }

    /**
     * Update vector database instance
     * @param vectorDatabase New vector database instance
     */
    updateVectorDatabase(vectorDatabase: VectorDatabase): void {
        this.vectorDatabase = vectorDatabase;
        console.log(`[Context] 🔄 Updated vector database`);
    }

    /**
     * Update splitter instance
     * @param splitter New splitter instance
     */
    updateSplitter(splitter: Splitter): void {
        this.codeSplitter = splitter;
        console.log(`[Context] 🔄 Updated splitter instance`);
    }

    /**
     * Prepare vector collection
     */
    private async prepareCollection(codebasePath: string, forceReindex: boolean = false): Promise<void> {
        const isHybrid = this.getIsHybrid();
        const collectionType = isHybrid === true ? 'hybrid vector' : 'vector';
        console.log(`[Context] 🔧 Preparing ${collectionType} collection for codebase: ${codebasePath}${forceReindex ? ' (FORCE REINDEX)' : ''}`);
        const collectionName = this.getCollectionName(codebasePath);
        const headerMode = this.getChunkContextHeaderMode();
        const collectionExists = await this.vectorDatabase.hasCollection(collectionName);

        if (collectionExists && !forceReindex) {
            await this.assertCollectionHeaderMode(collectionName, headerMode);
            console.log(`📋 Collection ${collectionName} already exists, skipping creation`);
            return;
        }

        if (collectionExists && forceReindex) {
            console.log(`[Context] 🗑️  Dropping existing collection ${collectionName} for force reindex...`);
            await this.vectorDatabase.dropCollection(collectionName);
            console.log(`[Context] ✅ Collection ${collectionName} dropped successfully`);
        }

        console.log(`[Context] 🔍 Detecting embedding dimension for ${this.embedding.getProvider()} provider...`);
        const dimension = await this.embedding.detectDimension();
        console.log(`[Context] 📏 Detected dimension: ${dimension} for ${this.embedding.getProvider()}`);

        // The dense model and its dimension are recorded on the collection (as the
        // split layout's prose collection recorded them), so a version states what
        // it was embedded with. pilot-chunk-context-headers: the header mode is
        // appended only when it is not `off`.
        const denseModelLabel = (this.embedding as any).getModel?.() ?? this.embedding.getProvider();
        const description = describeWithHeaderMode(`codebasePath:${codebasePath};dense_model:${denseModelLabel};dense_dim:${dimension}`, headerMode);

        if (isHybrid === true) {
            const enableLearnedSparse = this.embedding.hasSparse();
            await this.vectorDatabase.createHybridCollection(
                collectionName,
                dimension,
                description,
                headerMode === 'off' ? { enableLearnedSparse } : { enableLearnedSparse, indexText: true },
            );
        } else {
            await this.vectorDatabase.createCollection(collectionName, dimension, description);
        }

        console.log(`[Context] ✅ Collection ${collectionName} created successfully (dimension: ${dimension})`);
    }

    /**
     * Recursively get all code files in the codebase
     */
    private async getCodeFiles(
        codebasePath: string,
        ignorePatterns: string[] = this.ignorePatterns,
        supportedExtensions: string[] = this.supportedExtensions
    ): Promise<string[]> {
        const files: string[] = [];

        const traverseDirectory = async (currentPath: string) => {
            const entries = await fs.promises.readdir(currentPath, { withFileTypes: true });

            for (const entry of entries) {
                const fullPath = path.join(currentPath, entry.name);

                // Check if path matches ignore patterns
                if (this.matchesIgnorePattern(fullPath, codebasePath, ignorePatterns)) {
                    continue;
                }

                if (entry.isDirectory()) {
                    await traverseDirectory(fullPath);
                } else if (entry.isFile()) {
                    const ext = path.extname(entry.name);
                    if (supportedExtensions.includes(ext)) {
                        files.push(fullPath);
                    }
                }
            }
        };

        await traverseDirectory(codebasePath);
        return files;
    }

    /**
 * Process a list of files with streaming chunk processing
 * @param filePaths Array of file paths to process
 * @param codebasePath Base path for the codebase
 * @param onFileProcessed Callback called when each file is processed
 * @returns Object with processed file count and total chunk count
 */
    private async processFileList(
        filePaths: string[],
        codebasePath: string,
        onFileProcessed?: (filePath: string, fileIndex: number, totalFiles: number) => void,
        splitter: Splitter = this.codeSplitter
    ): Promise<{ processedFiles: number; totalChunks: number; droppedChunks: number; status: 'completed' | 'limit_reached' }> {
        const isHybrid = this.getIsHybrid();
        const EMBEDDING_BATCH_SIZE = Math.max(1, parseInt(envManager.get('EMBEDDING_BATCH_SIZE') || '100', 10));
        // #19: the Milvus `content` column is VarChar(65535 BYTES) on every
        // collection this engine creates, and no splitter guarantees that — a
        // minified bundle (three.js's 520 KB single-line draco_decoder.js) comes
        // back as one chunk and takes its whole insert batch down with it.
        // Enforced here rather than in each splitter so it holds for every
        // language, every splitter and every collection. Env-overridable only
        // for tests / a differently-declared schema.
        const CHUNK_MAX_BYTES = Math.max(1, parseInt(envManager.get('CHUNK_MAX_BYTES') || String(MILVUS_CONTENT_MAX_BYTES), 10));
        // Env-overridable so a candidate reindex of a corpus larger than the
        // default guard can run without editing code. The default is unchanged:
        // it is a runaway-indexing brake, not a corpus size statement.
        const CHUNK_LIMIT = Math.max(1, parseInt(envManager.get('CHUNK_LIMIT') || '450000', 10));
        console.log(`[Context] 🔧 Using EMBEDDING_BATCH_SIZE: ${EMBEDDING_BATCH_SIZE}`);

        let chunkBuffer: Array<{ chunk: CodeChunk; codebasePath: string }> = [];
        let processedFiles = 0;
        let totalChunks = 0;
        let droppedChunks = 0;
        let limitReached = false;

        for (let i = 0; i < filePaths.length; i++) {
            const filePath = filePaths[i];

            // #138: the limit is file-atomic and checked BEFORE a file's chunks
            // are computed, so a file is either fully indexed or not started. A
            // prefix of a file's chunks in the vector database is the worst
            // state the limit could leave: the reseed path derives a file's
            // visibility from its Milvus rows, so a partially-inserted file
            // would read as current and never be re-indexed. The total may
            // overshoot CHUNK_LIMIT by at most the last file's chunk count —
            // the honest alternative to a half-written file.
            if (totalChunks >= CHUNK_LIMIT) {
                console.warn(`[Context] ⚠️  Chunk limit of ${CHUNK_LIMIT} reached. Stopping indexing before ${filePath}.`);
                limitReached = true;
                break;
            }

            try {
                const split = await this.splitFileForIndex(filePath, splitter, CHUNK_MAX_BYTES, true);
                if (split === null) {
                    processedFiles++;
                    onFileProcessed?.(filePath, i + 1, filePaths.length);
                    continue;
                }
                const { content, chunks } = split;

                // Log files with many chunks or large content
                if (chunks.length > 50) {
                    console.warn(`[Context] ⚠️  File ${filePath} generated ${chunks.length} chunks (${Math.round(content.length / 1024)}KB)`);
                } else if (content.length > 100000) {
                    console.log(`📄 Large file ${filePath}: ${Math.round(content.length / 1024)}KB -> ${chunks.length} chunks`);
                }

                // Add chunks to buffer
                for (const chunk of chunks) {
                    chunkBuffer.push({ chunk, codebasePath });
                    totalChunks++;

                    // Process batch when buffer reaches EMBEDDING_BATCH_SIZE
                    if (chunkBuffer.length >= EMBEDDING_BATCH_SIZE) {
                        const batchSize = chunkBuffer.length;
                        try {
                            droppedChunks += await this.processChunkBuffer(chunkBuffer);
                        } catch (error) {
                            // #19: an escaping error means the whole batch is
                            // gone (insertRowsWithRecovery only re-throws when
                            // no row could be written at all). Count it, and
                            // state the size in the "N/M rows rejected" form
                            // infra/lib/index-state.js parses.
                            droppedChunks += batchSize;
                            const searchType = isHybrid === true ? 'hybrid' : 'regular';
                            console.error(`[Context] ❌ Failed to process chunk batch for ${searchType}: ${batchSize}/${batchSize} rows rejected:`, error);
                            if (error instanceof Error) {
                                console.error('[Context] Stack trace:', error.stack);
                            }
                        } finally {
                            chunkBuffer = []; // Always clear buffer, even on failure
                        }
                    }
                }

                processedFiles++;
                onFileProcessed?.(filePath, i + 1, filePaths.length);

            } catch (error) {
                console.warn(`[Context] ⚠️  Skipping file ${filePath}: ${error}`);
            }
        }

        // Process any remaining chunks in the buffer
        if (chunkBuffer.length > 0) {
            const searchType = isHybrid === true ? 'hybrid' : 'regular';
            const batchSize = chunkBuffer.length;
            console.log(`📝 Processing final batch of ${batchSize} chunks for ${searchType}`);
            try {
                droppedChunks += await this.processChunkBuffer(chunkBuffer);
            } catch (error) {
                droppedChunks += batchSize;
                console.error(`[Context] ❌ Failed to process final chunk batch for ${searchType}: ${batchSize}/${batchSize} rows rejected:`, error);
                if (error instanceof Error) {
                    console.error('[Context] Stack trace:', error.stack);
                }
            }
        }

        return {
            processedFiles,
            totalChunks,
            droppedChunks,
            status: limitReached ? 'limit_reached' : 'completed'
        };
    }

    /**
     * The chunks one file is indexed as, or null for a file that is skipped
     * (a code file, a notebook, non-class-reference XML). Shared by the indexing loop and the
     * `generated` build's chunk-set check, so both see the same chunks.
     */
    private async splitFileForIndex(filePath: string, splitter: Splitter, maxBytes: number, logOversized: boolean): Promise<{ content: string; chunks: CodeChunk[] } | null> {
        let language = this.getLanguageFromExtension(path.extname(filePath));
        // remove-code-from-the-index (D2): only prose is chunked. A code file (or a notebook,
        // or any other walked extension) is in the snapshot, for the symbol table, and yields
        // no chunk; it is not even read.
        if (!PROSE_LANGUAGES.has(language)) return null;
        let content = await fs.promises.readFile(filePath, 'utf-8');

        // Class-reference XML (Godot's `doc/classes/*.xml`) carries the
        // API prose and the GDScript/C# examples that exist nowhere in
        // the C++ sources. Rewrite it to Markdown so it lands in the
        // prose pool with a heading path; any other XML is metadata and
        // is skipped rather than indexed as markup.
        let xmlLineSpans: XmlLineSpan[] | null = null;
        if (language === 'xml') {
            const rendered = classDocXmlToMarkdownWithLines(content);
            if (rendered === null) return null;
            content = rendered.markdown;
            xmlLineSpans = rendered.lineSpans;
            language = 'markdown';
        }

        const rawChunks = await splitter.split(content, language, filePath);
        const chunks = enforceChunkByteLimit(rawChunks, {
            maxBytes,
            onOversized: logOversized ? (info) => {
                console.warn(
                    `[Context] ✂️  Oversized chunk in ${info.filePath || filePath} at line ${info.startLine}: ` +
                    `${info.bytes}B > ${maxBytes}B → split into ${info.parts} part(s)` +
                    (info.truncatedBytes > 0 ? `, ${info.truncatedBytes}B truncated` : ''),
                );
            } : undefined,
        });
        // cite-class-reference-xml-by-its-own-lines: a chunk of the rendering is cited by
        // the XML lines its Markdown lines came from, so its range names the file on disk.
        if (xmlLineSpans) {
            const spans = xmlLineSpans;
            for (const chunk of chunks) {
                const from = Math.max(1, chunk.metadata.startLine || 1);
                // A chunk past the rendering would keep Markdown lines silently: refuse instead.
                if (from > spans.length) throw new Error(`class-reference chunk at Markdown line ${from} is past the ${spans.length}-line rendering of ${filePath}`);
                const to = Math.min(spans.length, Math.max(from, chunk.metadata.endLine || from));
                let start = Infinity, end = 0;
                for (let i = from; i <= to; i++) { start = Math.min(start, spans[i - 1][0]); end = Math.max(end, spans[i - 1][1]); }
                chunk.metadata.startLine = start;
                chunk.metadata.endLine = end;
            }
            // Two identical pieces of one element's rendering (a repeated "Output:" line) now
            // share a range and so an id; the file keeps one, as for any identical pair.
            const seen = new Set<string>();
            const unique = chunks.filter((chunk) => {
                const key = `${chunk.metadata.startLine}:${chunk.metadata.endLine}:${chunk.metadata.part ?? ''}:${chunk.content}`;
                if (seen.has(key)) return false;
                seen.add(key);
                return true;
            });
            return { content, chunks: unique };
        }
        return { content, chunks };
    }

    /**
     * pilot-chunk-context-headers: a `generated` build refuses, before any
     * collection is touched, a context file generated over another chunk set
     * or covering too few of the chunks this build will index.
     */
    private async checkChunkContextFile(codebasePath: string, codeFiles: string[], splitter: Splitter): Promise<void> {
        const ids = new Set((await this.splitForChunkContexts(codebasePath, { files: codeFiles, splitter })).map((r) => r.id));
        const { covered, total } = assertChunkContextCoverage(this.getChunkContexts(codebasePath, true), ids);
        console.log(`[Context] 🏷️  CHUNK_CONTEXT_FILE covers ${covered} of ${total} chunk ids`);
    }

    /**
     * pilot-chunk-context-headers: the text the dense, learned-sparse and BM25
     * channels read for one chunk under a header mode. `maxChars` is the
     * embedder's truncation point, for counting chunks the header pushed past it.
     */
    private indexTextFor(chunk: CodeChunk, codebasePath: string, mode: ChunkContextHeaderMode, maxChars: number): { embed: string; indexText: string } {
        const meta = chunk.metadata as any;
        const relativePath = path.relative(codebasePath, meta.filePath || '');
        let context: string | undefined;
        if (mode === 'generated') {
            const id = this.generateId(relativePath, meta.startLine || 0, meta.endLine || 0, chunk.content, meta.part);
            context = this.getChunkContexts(codebasePath).contexts.get(id);
            if (!context) {
                this.chunkContextReport.missing_contexts++;
                this.chunkContextReport.missing_by_file[relativePath] = (this.chunkContextReport.missing_by_file[relativePath] || 0) + 1;
            }
        }
        const header = buildChunkContextHeader({
            relativePath,
            heading_path: meta.heading_path,
            symbol_name: meta.symbol_name,
            parent_symbol: meta.parent_symbol,
            symbol_kind: meta.symbol_kind,
        }, context);
        const embed = withChunkContextHeader(header, chunk.content);
        if (embed.length > maxChars && chunk.content.length <= maxChars) this.chunkContextReport.header_truncated_embedding++;
        const indexText = truncateUtf8(embed, INDEX_TEXT_MAX_BYTES);
        if (indexText !== embed && Buffer.byteLength(chunk.content, 'utf8') <= INDEX_TEXT_MAX_BYTES) this.chunkContextReport.header_truncated_index_text++;
        return { embed, indexText };
    }

    /**
 * Process accumulated chunk buffer
 */
    private async processChunkBuffer(chunkBuffer: Array<{ chunk: CodeChunk; codebasePath: string }>): Promise<number> {
        if (chunkBuffer.length === 0) return 0;

        // Extract chunks and ensure they all have the same codebasePath
        const chunks = chunkBuffer.map(item => item.chunk);
        const codebasePath = chunkBuffer[0].codebasePath;

        // Estimate tokens (rough estimation: 1 token ≈ 4 characters)
        const estimatedTokens = chunks.reduce((sum, chunk) => sum + Math.ceil(chunk.content.length / 4), 0);

        const isHybrid = this.getIsHybrid();
        const searchType = isHybrid === true ? 'hybrid' : 'regular';
        console.log(`[Context] 🔄 Processing batch of ${chunks.length} chunks (~${estimatedTokens} tokens) for ${searchType}`);
        // #19: the number of chunks the vector database refused, so the caller
        // can report the loss instead of reporting success.
        return this.processChunkBatch(chunks, codebasePath);
    }

    /**
     * Process a batch of chunks
     */
    private async processChunkBatch(chunks: CodeChunk[], codebasePath: string): Promise<number> {
        const isHybrid = this.getIsHybrid();

        // remove-code-from-the-index (D2): the collection holds prose only. A chunk of any
        // other type reaching the insert is refused, not written beside the prose.
        for (const chunk of chunks) {
            const ct = (chunk.metadata as any).content_type as string | undefined;
            if (!ct || !PROSE_CONTENT_TYPES.has(ct)) {
                throw new Error(`[Context] refusing to insert a ${ct ?? 'untyped'} chunk of ${chunk.metadata.filePath}: the index holds prose only (doc, code_example)`);
            }
        }

        // pilot-chunk-context-headers: with a header mode the channels embed
        // header + content; `off` embeds exactly the chunk text, as before.
        const headerMode = this.getChunkContextHeaderMode();
        const maxTokens = (this.embedding as any).maxTokens;
        const headerTexts = headerMode === 'off' ? null : chunks.map((chunk) =>
            this.indexTextFor(chunk, codebasePath, headerMode, typeof maxTokens === 'number' ? maxTokens * 4 : Infinity));
        const chunkContents = headerTexts ? headerTexts.map((t) => t.embed) : chunks.map(chunk => chunk.content);
        const embeddings: EmbeddingVector[] = await this.embedding.embedBatch(chunkContents);

        const collectionName = this.getCollectionName(codebasePath);

        if (isHybrid === true) {
            // Create hybrid vector documents
            const documents: VectorDocument[] = chunks.map((chunk, index) => {
                if (!chunk.metadata.filePath) {
                    throw new Error(`Missing filePath in chunk metadata at index ${index}`);
                }

                const relativePath = path.relative(codebasePath, chunk.metadata.filePath);
                const fileExtension = path.extname(chunk.metadata.filePath);
                const {
                    // eslint-disable-next-line @typescript-eslint/no-unused-vars -- destructured only to keep these three out of `...restMetadata`, which is spread into the document below; deleting them adds three columns to every row
                    filePath, startLine, endLine,
                    content_type, symbol_kind, symbol_name, parent_symbol, heading_path,
                    imports, extends: extendsName, implements: implementsList, mentioned_symbols,
                    ...restMetadata
                } = chunk.metadata;

                return {
                    id: this.generateId(relativePath, chunk.metadata.startLine || 0, chunk.metadata.endLine || 0, chunk.content, chunk.metadata.part),
                    content: chunk.content, // Full text content for BM25 and storage
                    vector: embeddings[index].vector, // Dense vector
                    relativePath,
                    startLine: chunk.metadata.startLine || 0,
                    endLine: chunk.metadata.endLine || 0,
                    fileExtension,
                    metadata: {
                        ...restMetadata,
                        codebasePath,
                        language: chunk.metadata.language || 'unknown',
                        chunkIndex: index
                    },
                    content_type,
                    symbol_kind,
                    symbol_name,
                    parent_symbol,
                    heading_path: heading_path ? JSON.stringify(heading_path) : undefined,
                    // rag-graph-layer Phase 1.3: encode array fields as JSON
                    // strings so the v3 Milvus VarChar columns can hold them.
                    imports: imports && imports.length > 0 ? JSON.stringify(imports) : undefined,
                    extends: extendsName || undefined,
                    implements: implementsList && implementsList.length > 0 ? JSON.stringify(implementsList) : undefined,
                    mentioned_symbols: mentioned_symbols && mentioned_symbols.length > 0 ? JSON.stringify(mentioned_symbols) : undefined,
                    // Phase 4: BGE-M3 learned sparse from the sparse sidecar.
                    // Falsy when the embedding provider doesn't expose sparse;
                    // insertHybrid only attaches it when present and non-empty.
                    sparse_learned: embeddings[index].sparse,
                    ...(headerTexts ? { index_text: headerTexts[index].indexText } : {}),
                };
            });

            return droppedCount(await this.vectorDatabase.insertHybrid(collectionName, documents));
        } else {
            // Create regular vector documents
            const documents: VectorDocument[] = chunks.map((chunk, index) => {
                if (!chunk.metadata.filePath) {
                    throw new Error(`Missing filePath in chunk metadata at index ${index}`);
                }

                const relativePath = path.relative(codebasePath, chunk.metadata.filePath);
                const fileExtension = path.extname(chunk.metadata.filePath);
                const {
                    // eslint-disable-next-line @typescript-eslint/no-unused-vars -- destructured only to keep these three out of `...restMetadata`, which is spread into the document below; deleting them adds three columns to every row
                    filePath, startLine, endLine,
                    content_type, symbol_kind, symbol_name, parent_symbol, heading_path,
                    imports, extends: extendsName, implements: implementsList, mentioned_symbols,
                    ...restMetadata
                } = chunk.metadata;

                return {
                    id: this.generateId(relativePath, chunk.metadata.startLine || 0, chunk.metadata.endLine || 0, chunk.content, chunk.metadata.part),
                    vector: embeddings[index].vector,
                    content: chunk.content,
                    relativePath,
                    startLine: chunk.metadata.startLine || 0,
                    endLine: chunk.metadata.endLine || 0,
                    fileExtension,
                    metadata: {
                        ...restMetadata,
                        codebasePath,
                        language: chunk.metadata.language || 'unknown',
                        chunkIndex: index
                    },
                    content_type,
                    symbol_kind,
                    symbol_name,
                    parent_symbol,
                    heading_path: heading_path ? JSON.stringify(heading_path) : undefined,
                    imports: imports && imports.length > 0 ? JSON.stringify(imports) : undefined,
                    extends: extendsName || undefined,
                    implements: implementsList && implementsList.length > 0 ? JSON.stringify(implementsList) : undefined,
                    mentioned_symbols: mentioned_symbols && mentioned_symbols.length > 0 ? JSON.stringify(mentioned_symbols) : undefined,
                };
            });

            return droppedCount(await this.vectorDatabase.insert(collectionName, documents));
        }
    }

    /**
     * Get programming language based on file extension
     */
    private getLanguageFromExtension(ext: string): string {
        const languageMap: Record<string, string> = {
            '.ts': 'typescript',
            '.tsx': 'typescript',
            '.js': 'javascript',
            '.jsx': 'javascript',
            '.py': 'python',
            '.java': 'java',
            '.cpp': 'cpp',
            '.c': 'c',
            '.h': 'c',
            '.hpp': 'cpp',
            '.cs': 'csharp',
            '.go': 'go',
            '.rs': 'rust',
            '.php': 'php',
            '.rb': 'ruby',
            '.swift': 'swift',
            '.kt': 'kotlin',
            '.scala': 'scala',
            '.m': 'objective-c',
            '.mm': 'objective-c',
            '.dart': 'dart',
            '.hx': 'haxe',
            '.hxml': 'hxml',
            '.ml': 'ocaml',
            '.mli': 'ocaml_interface',
            '.ipynb': 'jupyter',
            '.xml': 'xml',
            '.md': 'markdown',
            '.markdown': 'markdown',
            '.rst': 'rst'
        };
        return languageMap[ext] || 'text';
    }

    /**
     * Generate unique ID based on chunk content and location
     * @param relativePath Relative path to the file
     * @param startLine Start line number
     * @param endLine End line number
     * @param content Chunk content
     * @returns Hash-based unique ID
     */
    private generateId(relativePath: string, startLine: number, endLine: number, content: string, part?: string): string {
        // #19: the parts of an oversized chunk that was cut mid-line all carry
        // the same line range, so `part` ("2/8") is what separates them. Absent
        // for every chunk that was not split, which keeps ids byte-identical to
        // what earlier collections were built with.
        const combinedString = `${relativePath}:${startLine}:${endLine}:${part ? `${part}:` : ''}${content}`;
        const hash = crypto.createHash('sha256').update(combinedString, 'utf-8').digest('hex');
        return `chunk_${hash.substring(0, 16)}`;
    }

    /**
     * Read ignore patterns from file (e.g., .gitignore)
     * @param filePath Path to the ignore file
     * @returns Array of ignore patterns
     */
    static async getIgnorePatternsFromFile(filePath: string): Promise<string[]> {
        try {
            const content = await fs.promises.readFile(filePath, 'utf-8');
            return content
                .split('\n')
                .map(line => line.trim())
                .filter(line => line && !line.startsWith('#')); // Filter out empty lines and comments
        } catch (error) {
            console.warn(`[Context] ⚠️  Could not read ignore file ${filePath}: ${error}`);
            return [];
        }
    }

    /**
     * Load ignore patterns from various ignore files in the codebase.
     * Returns the effective patterns for the current codebase/request without
     * allowing file-based patterns from previous codebases to leak forward.
     * @param codebasePath Path to the codebase
     * @param additionalIgnorePatterns Ignore patterns for the current request
     */
    private async loadIgnorePatterns(codebasePath: string, additionalIgnorePatterns: string[] = []): Promise<string[]> {
        try {
            const fileBasedPatterns: string[] = [];

            // Load all .xxxignore files in codebase directory
            const ignoreFiles = await this.findIgnoreFiles(codebasePath);
            for (const ignoreFile of ignoreFiles) {
                const patterns = await this.loadIgnoreFile(ignoreFile, path.basename(ignoreFile));
                fileBasedPatterns.push(...patterns);
            }

            // Load global ~/.context/.contextignore
            const globalIgnorePatterns = await this.loadGlobalIgnoreFile();
            fileBasedPatterns.push(...globalIgnorePatterns);

            const effectiveIgnorePatterns = this.dedupePatterns([
                ...this.baseIgnorePatterns,
                ...additionalIgnorePatterns,
                ...fileBasedPatterns
            ]);
            // Preserve the previous observable getIgnorePatterns() behavior for
            // sequential callers, while all indexing paths use the local return
            // value to avoid shared-state leakage between background tasks.
            this.ignorePatterns = effectiveIgnorePatterns;

            if (fileBasedPatterns.length > 0 || additionalIgnorePatterns.length > 0) {
                console.log(`[Context] 🚫 Loaded total ${fileBasedPatterns.length} ignore patterns from all ignore files and ${additionalIgnorePatterns.length} request ignore patterns`);
            } else {
                console.log('📄 No ignore files found, using base ignore patterns');
            }
            return effectiveIgnorePatterns;
        } catch (error) {
            console.warn(`[Context] ⚠️ Failed to load ignore patterns: ${error}`);
            // Continue with base/request patterns on error - don't reuse
            // previously loaded codebase-specific patterns.
            const fallbackPatterns = this.dedupePatterns([
                ...this.baseIgnorePatterns,
                ...additionalIgnorePatterns
            ]);
            this.ignorePatterns = fallbackPatterns;
            return fallbackPatterns;
        }
    }

    /**
     * Find all .xxxignore files in the codebase directory
     * @param codebasePath Path to the codebase
     * @returns Array of ignore file paths
     */
    private async findIgnoreFiles(codebasePath: string): Promise<string[]> {
        try {
            const entries = await fs.promises.readdir(codebasePath, { withFileTypes: true });
            const ignoreFiles: string[] = [];

            for (const entry of entries) {
                if (entry.isFile() &&
                    entry.name.startsWith('.') &&
                    entry.name.endsWith('ignore')) {
                    ignoreFiles.push(path.join(codebasePath, entry.name));
                }
            }

            if (ignoreFiles.length > 0) {
                console.log(`📄 Found ignore files: ${ignoreFiles.map(f => path.basename(f)).join(', ')}`);
            }

            return ignoreFiles;
        } catch (error) {
            console.warn(`[Context] ⚠️ Failed to scan for ignore files: ${error}`);
            return [];
        }
    }

    /**
     * Load global ignore file from ~/.context/.contextignore
     * @returns Array of ignore patterns
     */
    private async loadGlobalIgnoreFile(): Promise<string[]> {
        try {
            // Stays a `require`, for the same reason as the lazy load in
            // AstCodeSplitter's constructor: as `import * as os` at the top of the
            // file, resolution and namespace capture move from this call to module
            // evaluation. In production that is invisible — `os` is a side-effect-free
            // builtin — but a registry substitution installed after `Context` is
            // imported and before ignore patterns load (jest.doMock('os'),
            // Module._load) is honoured by this form and not by the hoisted one, and
            // would resolve a different ~/.context/.contextignore. #129, cross-model
            // review.
            // eslint-disable-next-line @typescript-eslint/no-require-imports
            const homeDir = require('os').homedir();
            const globalIgnorePath = path.join(homeDir, '.context', '.contextignore');
            return await this.loadIgnoreFile(globalIgnorePath, 'global .contextignore');
        } catch {
            // Global ignore file is optional, don't log warnings
            return [];
        }
    }

    /**
     * Load ignore patterns from a specific ignore file
     * @param filePath Path to the ignore file
     * @param fileName Display name for logging
     * @returns Array of ignore patterns
     */
    private async loadIgnoreFile(filePath: string, fileName: string): Promise<string[]> {
        try {
            await fs.promises.access(filePath);
            console.log(`📄 Found ${fileName} file at: ${filePath}`);

            const ignorePatterns = await Context.getIgnorePatternsFromFile(filePath);

            if (ignorePatterns.length > 0) {
                console.log(`[Context] 🚫 Loaded ${ignorePatterns.length} ignore patterns from ${fileName}`);
                return ignorePatterns;
            } else {
                console.log(`📄 ${fileName} file found but no valid patterns detected`);
                return [];
            }
        } catch {
            if (fileName.includes('global')) {
                console.log(`📄 No ${fileName} file found`);
            }
            return [];
        }
    }

    /**
     * Check if a path matches any ignore pattern
     * @param filePath Path to check
     * @param basePath Base path for relative pattern matching
     * @returns True if path should be ignored
     */
    private matchesIgnorePattern(filePath: string, basePath: string, ignorePatterns: string[] = this.ignorePatterns): boolean {
        const relativePath = path.relative(basePath, filePath);

        // Always ignore dotfiles/dotdirs to stay aligned with
        // FileSynchronizer.shouldIgnore. If these traversals diverge, files
        // indexed here are never hashed by the synchronizer and their stale
        // chunks linger in Milvus forever.
        if (relativePath.split(path.sep).some(part => part.startsWith('.'))) {
            return true;
        }

        if (ignorePatterns.length === 0) {
            return false;
        }

        const normalizedPath = relativePath.replace(/\\/g, '/'); // Normalize path separators

        for (const pattern of ignorePatterns) {
            if (this.isPatternMatch(normalizedPath, pattern)) {
                return true;
            }
        }

        return false;
    }

    /**
     * Simple glob pattern matching
     * @param filePath File path to test
     * @param pattern Glob pattern
     * @returns True if pattern matches
     */
    private isPatternMatch(filePath: string, pattern: string): boolean {
        const cleanPath = filePath.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
        const normalizedPattern = pattern.replace(/\\/g, '/');
        const cleanPattern = normalizedPattern.replace(/^\/+|\/+$/g, '');
        const isRootAnchored = normalizedPattern.startsWith('/');
        const isDirectoryPattern = normalizedPattern.endsWith('/');

        if (!cleanPath || !cleanPattern) {
            return false;
        }

        // Handle directory patterns (ending with /)
        if (isDirectoryPattern) {
            if (isRootAnchored) {
                return this.simpleGlobMatch(cleanPath, cleanPattern) ||
                    cleanPath.startsWith(`${cleanPattern}/`);
            }

            return this.matchesDirectoryPattern(cleanPath, cleanPattern);
        }

        if (isRootAnchored) {
            return this.simpleGlobMatch(cleanPath, cleanPattern);
        }

        // Handle file patterns
        if (cleanPattern.includes('/')) {
            // Pattern with path separator - match exact path
            return this.simpleGlobMatch(cleanPath, cleanPattern);
        } else {
            // Pattern without path separator - match filename in any directory
            const fileName = path.basename(cleanPath);
            return this.simpleGlobMatch(fileName, cleanPattern);
        }
    }

    private matchesDirectoryPattern(filePath: string, dirPattern: string): boolean {
        const pathParts = filePath.split('/');
        const dirPartCount = dirPattern.split('/').length;

        for (let i = 0; i <= pathParts.length - dirPartCount; i++) {
            const candidate = pathParts.slice(i, i + dirPartCount).join('/');
            if (this.simpleGlobMatch(candidate, dirPattern)) {
                return true;
            }
        }

        return false;
    }

    /**
     * Simple glob matching supporting * wildcard
     * @param text Text to test
     * @param pattern Pattern with * wildcards
     * @returns True if pattern matches
     */
    private simpleGlobMatch(text: string, pattern: string): boolean {
        // Convert glob pattern to regex
        const regexPattern = pattern
            .replace(/[.+^${}()|[\]\\]/g, '\\$&') // Escape regex special chars except *
            .replace(/\*/g, '.*'); // Convert * to .*

        const regex = new RegExp(`^${regexPattern}$`);
        return regex.test(text);
    }

    private dedupePatterns(patterns: string[]): string[] {
        return [...new Set(patterns)];
    }

    /**
     * Get custom extensions from environment variables
     * Supports CUSTOM_EXTENSIONS as comma-separated list
     * @returns Array of custom extensions
     */
    private getCustomExtensionsFromEnv(): string[] {
        const envExtensions = envManager.get('CUSTOM_EXTENSIONS');
        if (!envExtensions) {
            return [];
        }

        try {
            const extensions = envExtensions
                .split(',')
                .map(ext => ext.trim())
                .filter(ext => ext.length > 0)
                .map(ext => ext.startsWith('.') ? ext : `.${ext}`); // Ensure extensions start with dot

            return extensions;
        } catch (error) {
            console.warn(`[Context] ⚠️  Failed to parse CUSTOM_EXTENSIONS: ${error}`);
            return [];
        }
    }

    /**
     * Get custom ignore patterns from environment variables  
     * Supports CUSTOM_IGNORE_PATTERNS as comma-separated list
     * @returns Array of custom ignore patterns
     */
    private getCustomIgnorePatternsFromEnv(): string[] {
        const envIgnorePatterns = envManager.get('CUSTOM_IGNORE_PATTERNS');
        if (!envIgnorePatterns) {
            return [];
        }

        try {
            const patterns = envIgnorePatterns
                .split(',')
                .map(pattern => pattern.trim())
                .filter(pattern => pattern.length > 0);

            return patterns;
        } catch (error) {
            console.warn(`[Context] ⚠️  Failed to parse CUSTOM_IGNORE_PATTERNS: ${error}`);
            return [];
        }
    }

    private normalizeExtensions(extensions: string[]): string[] {
        return extensions
            .map(ext => ext.trim())
            .filter(ext => ext.length > 0)
            .map(ext => ext.startsWith('.') ? ext : `.${ext}`);
    }

    /**
     * Add custom extensions (from MCP or other sources) without replacing existing ones
     * @param customExtensions Array of custom extensions to add
     */
    addCustomExtensions(customExtensions: string[]): void {
        if (customExtensions.length === 0) return;

        const normalizedExtensions = this.normalizeExtensions(customExtensions);

        // Merge current extensions with new custom extensions, avoiding duplicates
        const mergedExtensions = [...this.supportedExtensions, ...normalizedExtensions];
        const uniqueExtensions: string[] = [...new Set(mergedExtensions)];
        this.supportedExtensions = uniqueExtensions;
        console.log(`[Context] 📎 Added ${customExtensions.length} custom extensions. Total: ${this.supportedExtensions.length} extensions`);
    }

    /**
     * Get current splitter information
     */
    getSplitterInfo(): { type: string; hasBuiltinFallback: boolean; supportedLanguages?: string[] } {
        const splitterName = this.codeSplitter.constructor.name;

        if (splitterName === 'AstCodeSplitter') {
            // Typed import: #130 — this call went through `require` (untyped
            // `any`), which is how a call to a method that did not exist hid a
            // runtime `TypeError` from the compiler. The static exists now, and
            // the binding is typed, so the checker holds the seam.
            return {
                type: 'ast',
                hasBuiltinFallback: true,
                supportedLanguages: AstCodeSplitter.getSupportedLanguages()
            };
        } else {
            return {
                type: 'langchain',
                hasBuiltinFallback: false
            };
        }
    }

    /**
     * Check if current splitter supports a specific language
     * @param language Programming language
     */
    isLanguageSupported(language: string): boolean {
        const splitterName = this.codeSplitter.constructor.name;

        if (splitterName === 'AstCodeSplitter') {
            return AstCodeSplitter.isLanguageSupported(language);
        }

        // LangChain splitter supports most languages
        return true;
    }

    /**
     * Get which strategy would be used for a specific language
     * @param language Programming language
     */
    getSplitterStrategyForLanguage(language: string): { strategy: 'ast' | 'langchain'; reason: string } {
        const splitterName = this.codeSplitter.constructor.name;

        if (splitterName === 'AstCodeSplitter') {
            const isSupported = AstCodeSplitter.isLanguageSupported(language);

            return {
                strategy: isSupported ? 'ast' : 'langchain',
                reason: isSupported
                    ? 'Language supported by AST parser'
                    : 'Language not supported by AST, will fallback to LangChain'
            };
        } else {
            return {
                strategy: 'langchain',
                reason: 'Using LangChain splitter directly'
            };
        }
    }
}
