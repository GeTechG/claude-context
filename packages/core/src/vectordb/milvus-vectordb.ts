import { MilvusClient, DataType, MetricType, FunctionType, LoadState } from '@zilliz/milvus2-sdk-node';
import {
    VectorDocument,
    SearchOptions,
    VectorSearchResult,
    VectorDatabase,
    HybridSearchRequest,
    HybridSearchOptions,
    HybridSearchResult,
    HybridCollectionOptions,
    InsertResult,
} from './types';
import { ClusterManager } from './zilliz-utils';
import { insertRowsWithRecovery, statusFailed } from './insert-recovery';

export interface MilvusConfig {
    address?: string;
    token?: string;
    username?: string;
    password?: string;
    ssl?: boolean;
}

/**
 * Phase 4: convert {indices, values} to the Milvus SPARSE_FLOAT_VECTOR
 * dict form `{ "<index>": value }`. The SDK accepts either dict or pair-array
 * representations; dict is the documented default and round-trips cleanly
 * through the gRPC envelope.
 */
function sparseToDict(sparse: { indices: number[]; values: number[] }): Record<string, number> {
    const out: Record<string, number> = {};
    const len = Math.min(sparse.indices.length, sparse.values.length);
    for (let i = 0; i < len; i++) {
        out[String(sparse.indices[i])] = sparse.values[i];
    }
    return out;
}

// Defensive varchar clamping. The collection schema declares per-field
// max_length limits (see createCollection / createHybridCollection below). A
// SINGLE chunk whose metadata overflows its field aborts the WHOLE insert
// batch in Milvus (IllegalArgument 1100), silently dropping every other valid
// chunk in that batch too — observed with godot's vendored apksig where
// `imports` was 2533 > 2048. Clamp every varchar field to its limit before
// insert. JSON-array fields are shrunk by dropping trailing elements so the
// result stays valid JSON for graph-expansion's JSON.parse; plain strings are
// byte-truncated. Keep VARCHAR_LIMITS in sync with the schema definitions.
const VARCHAR_LIMITS: Record<string, number> = {
    relativePath: 1024,
    fileExtension: 32,
    content_type: 32,
    symbol_kind: 64,
    symbol_name: 512,
    parent_symbol: 512,
    heading_path: 2048,
    imports: 2048,
    extends: 512,
    implements: 2048,
    mentioned_symbols: 4096,
};
const JSON_ARRAY_VARCHARS = new Set(['imports', 'implements', 'mentioned_symbols', 'heading_path']);

// #19: the two fields that are NOT clamped, because clamping them would corrupt
// what is being indexed rather than a derived attribute: `content` is the chunk
// itself (the splitter's chunk-size guard keeps it inside the limit) and
// `metadata` is the JSON blob search results parse. They are screened here only
// so a row that still overflows can be named and dropped on its own instead of
// taking its batch down with it. Keep in sync with createCollection /
// createHybridCollection.
export const UNCLAMPED_VARCHAR_LIMITS: Record<string, number> = {
    content: 65535,
    metadata: 65535,
    index_text: 65535,
};

function clampVarcharField(field: string, value: any): any {
    const limit = VARCHAR_LIMITS[field];
    if (limit == null || value == null) return value;
    const s = typeof value === 'string' ? value : String(value);
    if (Buffer.byteLength(s, 'utf8') <= limit) return value;
    if (JSON_ARRAY_VARCHARS.has(field)) {
        try {
            const arr = JSON.parse(s);
            if (Array.isArray(arr)) {
                const a = arr.slice();
                while (a.length && Buffer.byteLength(JSON.stringify(a), 'utf8') > limit) a.pop();
                const out = JSON.stringify(a);
                console.warn(`[MilvusDB] clamped varchar '${field}': ${arr.length}→${a.length} items (limit ${limit}B)`);
                return out;
            }
        } catch { /* not JSON — fall through to byte truncation */ }
    }
    let truncated = Buffer.from(s, 'utf8').subarray(0, limit).toString('utf8');
    while (truncated.length && Buffer.byteLength(truncated, 'utf8') > limit) truncated = truncated.slice(0, -1);
    console.warn(`[MilvusDB] clamped varchar '${field}': truncated to ${Buffer.byteLength(truncated, 'utf8')}B (limit ${limit}B)`);
    return truncated;
}

function clampRow(row: Record<string, any>): Record<string, any> {
    for (const field of Object.keys(VARCHAR_LIMITS)) {
        if (field in row) row[field] = clampVarcharField(field, row[field]);
    }
    return row;
}

export class MilvusVectorDatabase implements VectorDatabase {
    protected config: MilvusConfig;
    private client: MilvusClient | null = null;
    protected initializationPromise: Promise<void>;
    private connectFailed = false;

    constructor(config: MilvusConfig) {
        this.config = config;

        // Start initialization asynchronously without waiting
        this.initializationPromise = this.initialize();
    }

    private async initialize(): Promise<void> {
        const resolvedAddress = await this.resolveAddress();
        await this.initializeClient(resolvedAddress);
    }

    private async initializeClient(address: string): Promise<void> {
        const milvusConfig = this.config as MilvusConfig;
        console.log('🔌 Connecting to vector database at: ', address);
        this.client = new MilvusClient({
            address: address,
            username: milvusConfig.username,
            password: milvusConfig.password,
            token: milvusConfig.token,
            ssl: milvusConfig.ssl || false,
        });
        // A MilvusClient built while Milvus is down keeps its rejected
        // connectPromise forever (every call awaits it), and nothing handles
        // the rejection, so the process dies. Mark it and rebuild on next use:
        // a long-running server must outlive a Milvus restart.
        const client = this.client;
        client.connectPromise.catch(() => {
            if (this.client === client) this.connectFailed = true;
        });
    }

    /**
     * Resolve address from config or token
     * Common logic for both gRPC and REST implementations
     */
    protected async resolveAddress(): Promise<string> {
        const finalConfig = { ...this.config };

        // If address is not provided, get it using token
        if (!finalConfig.address && finalConfig.token) {
            finalConfig.address = await ClusterManager.getAddressFromToken(finalConfig.token);
        }

        if (!finalConfig.address) {
            throw new Error('Address is required and could not be resolved from token');
        }

        return finalConfig.address;
    }

    /**
     * Ensure initialization is complete before method execution
     */
    protected async ensureInitialized(): Promise<void> {
        await this.initializationPromise;
        if (this.connectFailed) {
            this.connectFailed = false;
            // Release the failed client's channels: a health probe every 30s
            // through an outage would otherwise leak one per probe.
            this.client?.closeConnection().catch(() => {});
            this.initializationPromise = this.initialize();
            await this.initializationPromise;
        }
        if (!this.client) {
            throw new Error('Client not initialized');
        }
    }

    /**
     * Ensure collection is loaded before search/query operations
     */
    protected async ensureLoaded(collectionName: string): Promise<void> {
        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        try {
            // Check if collection is loaded
            const result = await this.client.getLoadState({
                collection_name: collectionName
            });

            if (result.state !== LoadState.LoadStateLoaded) {
                console.log(`[MilvusDB] 🔄 Loading collection '${collectionName}' to memory...`);
                await this.client.loadCollection({
                    collection_name: collectionName,
                });
            }
        } catch (error) {
            console.error(`[MilvusDB] ❌ Failed to ensure collection '${collectionName}' is loaded:`, error);
            throw error;
        }
    }

    /**
     * Request an index and wait for it. The SDK returns a rejected request as a
     * status, not a throw: an unchecked one goes on to load an unindexed collection.
     */
    private async createIndexAndWait(collectionName: string, params: { field_name: string } & Record<string, any>): Promise<void> {
        const status = await this.client!.createIndex(params as any);
        if (statusFailed(status)) {
            throw new Error(`Failed to create index for field '${params.field_name}' in collection '${collectionName}': ${status.error_code || 'UnknownError'} (${status.code}): ${status.reason || 'no reason given'}`);
        }
        await this.waitForIndexReady(collectionName, params.field_name);
    }

    /**
     * Wait for an index to be ready before proceeding
     * Polls index build progress with exponential backoff up to 60 seconds
     */
    protected async waitForIndexReady(
        collectionName: string,
        fieldName: string,
        maxWaitTime: number = 60000, // 60 seconds
        initialInterval: number = 500, // 500ms
        maxInterval: number = 5000, // 5 seconds
        backoffMultiplier: number = 1.5
    ): Promise<void> {
        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        let interval = initialInterval;
        const startTime = Date.now();

        console.log(`[MilvusDB] ⏳ Waiting for index on field '${fieldName}' in collection '${collectionName}' to be ready...`);

        while (Date.now() - startTime < maxWaitTime) {
            try {
                const indexBuildProgress = await this.client.getIndexBuildProgress({
                    collection_name: collectionName,
                    field_name: fieldName
                });

                // Debug logging to understand the progress
                console.log(`[MilvusDB] 📊 Index build progress for '${fieldName}': indexed_rows=${indexBuildProgress.indexed_rows}, total_rows=${indexBuildProgress.total_rows}`);
                console.log(`[MilvusDB] 📊 Full response:`, JSON.stringify(indexBuildProgress));

                // Status before counts: a missing index answers IndexNotExist with 0/0 rows,
                // which the count check alone reads as ready (upstream PR #432).
                if (statusFailed(indexBuildProgress.status)) {
                    // Handle known issue with older Milvus versions where sparse vector index progress returns incorrect error
                    if (indexBuildProgress.status.reason && indexBuildProgress.status.reason.includes('index duplicates[indexName=]')) {
                        console.log(`[MilvusDB] ⚠️  Index progress check returned known older Milvus issue: ${indexBuildProgress.status.reason}`);
                        console.log(`[MilvusDB] ⚠️  This is a known issue with older Milvus versions - treating as index ready`);
                        return; // Treat as ready since this is a false error
                    }
                    const st = indexBuildProgress.status;
                    throw new Error(`Index creation failed for field '${fieldName}' in collection '${collectionName}': ${st.error_code || 'UnknownError'} (${st.code}): ${st.reason || 'no reason given'}`);
                }

                // Check if index building is complete
                if (indexBuildProgress.indexed_rows === indexBuildProgress.total_rows) {
                    console.log(`[MilvusDB] ✅ Index on field '${fieldName}' is ready! (${indexBuildProgress.indexed_rows}/${indexBuildProgress.total_rows} rows indexed)`);
                    return;
                }

                console.log(`[MilvusDB] 📊 Index building in progress: ${indexBuildProgress.indexed_rows}/${indexBuildProgress.total_rows} rows indexed`);

                // Wait with exponential backoff
                await new Promise(resolve => setTimeout(resolve, interval));
                interval = Math.min(interval * backoffMultiplier, maxInterval);

            } catch (error) {
                console.error(`[MilvusDB] ❌ Error checking index build progress for field '${fieldName}':`, error);
                throw error;
            }
        }

        throw new Error(`Timeout waiting for index on field '${fieldName}' in collection '${collectionName}' to be ready after ${maxWaitTime}ms`);
    }

    /**
     * Load collection with retry logic and exponential backoff
     * Retries up to 5 times with exponential backoff
     */
    protected async loadCollectionWithRetry(
        collectionName: string,
        maxRetries: number = 5,
        initialInterval: number = 1000, // 1 second
        backoffMultiplier: number = 2
    ): Promise<void> {
        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        let attempt = 1;
        let interval = initialInterval;

        while (attempt <= maxRetries) {
            try {
                console.log(`[MilvusDB] 🔄 Loading collection '${collectionName}' to memory (attempt ${attempt}/${maxRetries})...`);

                await this.client.loadCollection({
                    collection_name: collectionName,
                });

                console.log(`[MilvusDB] ✅ Collection '${collectionName}' loaded successfully!`);
                return;

            } catch (error) {
                console.error(`[MilvusDB] ❌ Failed to load collection '${collectionName}' on attempt ${attempt}:`, error);

                if (attempt === maxRetries) {
                    throw new Error(`Failed to load collection '${collectionName}' after ${maxRetries} attempts: ${error}`);
                }

                // Wait with exponential backoff before retry
                console.log(`[MilvusDB] ⏳ Retrying collection load in ${interval}ms...`);
                await new Promise(resolve => setTimeout(resolve, interval));
                interval *= backoffMultiplier;
                attempt++;
            }
        }
    }

    async createCollection(collectionName: string, dimension: number, description?: string): Promise<void> {
        await this.ensureInitialized();

        console.log('Beginning collection creation:', collectionName);
        console.log('Collection dimension:', dimension);
        const schema = [
            {
                name: 'id',
                description: 'Document ID',
                data_type: DataType.VarChar,
                max_length: 512,
                is_primary_key: true,
            },
            {
                name: 'vector',
                description: 'Embedding vector',
                data_type: DataType.FloatVector,
                dim: dimension,
            },
            {
                name: 'content',
                description: 'Document content',
                data_type: DataType.VarChar,
                max_length: 65535,
            },
            {
                name: 'relativePath',
                description: 'Relative path to the codebase',
                data_type: DataType.VarChar,
                max_length: 1024,
            },
            {
                name: 'startLine',
                description: 'Start line number of the chunk',
                data_type: DataType.Int64,
            },
            {
                name: 'endLine',
                description: 'End line number of the chunk',
                data_type: DataType.Int64,
            },
            {
                name: 'fileExtension',
                description: 'File extension',
                data_type: DataType.VarChar,
                max_length: 32,
            },
            {
                name: 'metadata',
                description: 'Additional document metadata as JSON string',
                data_type: DataType.VarChar,
                max_length: 65535,
            },
            // Phase 0: rich metadata for filtering / per-domain multi-query / symbol enrichment.
            {
                name: 'content_type',
                description: 'code | doc | docstring | code_example',
                data_type: DataType.VarChar,
                max_length: 32,
                nullable: true,
            },
            {
                name: 'symbol_kind',
                description: 'function | class | method | interface | enum | typedef | abstract',
                data_type: DataType.VarChar,
                max_length: 64,
                nullable: true,
            },
            {
                name: 'symbol_name',
                description: 'Symbol name from AST',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'parent_symbol',
                description: 'Parent symbol name for nested code symbols',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'heading_path',
                description: 'Markdown heading path as JSON-encoded string array',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            // rag-graph-layer Phase 1.3: structural fields for graph expansion.
            {
                name: 'imports',
                description: 'JSON-encoded string[] of imported module names (code chunks)',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            {
                name: 'extends',
                description: 'Parent class/abstract name for class-shaped code chunks',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'implements',
                description: 'JSON-encoded string[] of implemented interface names (class chunks)',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            {
                name: 'mentioned_symbols',
                description: 'JSON-encoded string[] of qualified-names mentioned in doc / code_example chunks',
                data_type: DataType.VarChar,
                max_length: 4096,
                nullable: true,
            },
        ];

        const createCollectionParams = {
            collection_name: collectionName,
            description: description || `Claude Context collection: ${collectionName}`,
            fields: schema,
        };

        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        await this.client.createCollection(createCollectionParams);

        // Create index
        const indexParams = {
            collection_name: collectionName,
            field_name: 'vector',
            index_name: 'vector_index',
            index_type: 'AUTOINDEX',
            metric_type: MetricType.COSINE,
        };

        console.log(`[MilvusDB] 🔧 Creating index for field 'vector' in collection '${collectionName}'...`);
        await this.createIndexAndWait(collectionName, indexParams);

        // Load collection to memory with retry logic
        await this.loadCollectionWithRetry(collectionName);

        // Verify collection is created correctly
        await this.client.describeCollection({
            collection_name: collectionName,
        });
    }

    async dropCollection(collectionName: string): Promise<void> {
        await this.ensureInitialized();

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        await this.client.dropCollection({
            collection_name: collectionName,
        });
    }

    async hasCollection(collectionName: string): Promise<boolean> {
        await this.ensureInitialized();

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        const result = await this.client.hasCollection({
            collection_name: collectionName,
        });

        return Boolean(result.value);
    }

    async listCollections(): Promise<string[]> {
        await this.ensureInitialized();

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        const result = await this.client.showCollections();
        // Handle the response format - cast to any to avoid type errors
        const collections = (result as any).collection_names || (result as any).collections || [];
        return Array.isArray(collections) ? collections : [];
    }

    async insert(collectionName: string, documents: VectorDocument[]): Promise<InsertResult> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        console.log('Inserting documents into collection:', collectionName);
        const data = documents.map(doc => clampRow({
            id: doc.id,
            vector: doc.vector,
            content: doc.content,
            relativePath: doc.relativePath,
            startLine: doc.startLine,
            endLine: doc.endLine,
            fileExtension: doc.fileExtension,
            metadata: JSON.stringify(doc.metadata),
            content_type: doc.content_type ?? null,
            symbol_kind: doc.symbol_kind ?? null,
            symbol_name: doc.symbol_name ?? null,
            parent_symbol: doc.parent_symbol ?? null,
            heading_path: doc.heading_path ?? null,
            imports: doc.imports ?? null,
            extends: doc.extends ?? null,
            implements: doc.implements ?? null,
            mentioned_symbols: doc.mentioned_symbols ?? null,
        }));

        // #19: never all-or-nothing. A row the schema refuses is dropped and
        // named; the rest of the batch is written.
        return insertRowsWithRecovery({
            collectionName,
            operation: 'insert',
            rows: data,
            fieldLimits: UNCLAMPED_VARCHAR_LIMITS,
            insert: (rows) => this.client!.insert({ collection_name: collectionName, data: rows }),
        });
    }

    async search(collectionName: string, queryVector: number[], options?: SearchOptions): Promise<VectorSearchResult[]> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        const searchParams: any = {
            collection_name: collectionName,
            data: [queryVector],
            limit: options?.topK || 10,
            output_fields: ['id', 'content', 'relativePath', 'startLine', 'endLine', 'fileExtension', 'metadata', 'content_type', 'symbol_kind', 'symbol_name', 'parent_symbol', 'heading_path', 'imports', 'extends', 'implements', 'mentioned_symbols'],
        };

        // Apply boolean expression filter if provided (e.g., fileExtension in [".ts",".py"])
        if (options?.filterExpr && options.filterExpr.trim().length > 0) {
            searchParams.expr = options.filterExpr;
        }

        const searchResult = await this.client.search(searchParams);

        if (!searchResult.results || searchResult.results.length === 0) {
            return [];
        }

        return searchResult.results.map((result: any) => {
            let metadata = {};
            try {
                metadata = JSON.parse(result.metadata || '{}');
            } catch (error) {
                console.warn(`[MilvusDB] Failed to parse metadata for item ${result.id}:`, error);
            }

            return {
                document: {
                    id: result.id,
                    vector: queryVector,
                    content: result.content,
                    relativePath: result.relativePath,
                    startLine: result.startLine,
                    endLine: result.endLine,
                    fileExtension: result.fileExtension,
                    metadata,
                    content_type: result.content_type ?? undefined,
                    symbol_kind: result.symbol_kind ?? undefined,
                    symbol_name: result.symbol_name ?? undefined,
                    parent_symbol: result.parent_symbol ?? undefined,
                    heading_path: result.heading_path ?? undefined,
                    imports: result.imports ?? undefined,
                    extends: result.extends ?? undefined,
                    implements: result.implements ?? undefined,
                    mentioned_symbols: result.mentioned_symbols ?? undefined,
                },
                score: result.score,
            };
        });
    }

    async delete(collectionName: string, ids: string[]): Promise<void> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        await this.client.delete({
            collection_name: collectionName,
            filter: `id in [${ids.map(id => `"${id}"`).join(', ')}]`,
        });
    }

    async query(collectionName: string, filter: string, outputFields: string[], limit?: number): Promise<Record<string, any>[]> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        try {
            const queryParams: any = {
                collection_name: collectionName,
                output_fields: outputFields,
            };

            // Only include filter if it's a non-empty, non-whitespace string
            // An empty string filter is falsy in JS and causes Milvus SDK to return empty results
            if (filter && filter.trim() !== '') {
                queryParams.filter = filter;
            }

            // Add limit if provided, or default when no filter is specified
            if (limit !== undefined) {
                queryParams.limit = limit;
            } else if (!filter || filter.trim() === '') {
                // Milvus requires limit when no filter expression is provided
                queryParams.limit = 16384; // Default limit for unfiltered queries
            }

            const result = await this.client.query(queryParams);

            if (result.status.error_code !== 'Success') {
                throw new Error(`Failed to query Milvus: ${result.status.reason}`);
            }

            return result.data || [];
        } catch (error) {
            console.error(`[MilvusDB] ❌ Failed to query collection '${collectionName}':`, error);
            throw error;
        }
    }

    async createHybridCollection(collectionName: string, dimension: number, description?: string, options?: HybridCollectionOptions): Promise<void> {
        await this.ensureInitialized();

        const enableLearnedSparse = Boolean(options?.enableLearnedSparse);
        console.log('Beginning hybrid collection creation:', collectionName);
        console.log('Collection dimension:', dimension);
        console.log('Learned-sparse channel:', enableLearnedSparse ? 'enabled' : 'disabled');

        const schema: any[] = [
            {
                name: 'id',
                description: 'Document ID',
                data_type: DataType.VarChar,
                max_length: 512,
                is_primary_key: true,
            },
            {
                name: 'content',
                description: 'Full text content for BM25 and storage',
                data_type: DataType.VarChar,
                max_length: 65535,
                enable_analyzer: true,
            },
            {
                name: 'vector',
                description: 'Dense vector embedding',
                data_type: DataType.FloatVector,
                dim: dimension,
            },
            {
                name: 'sparse_vector',
                description: 'Sparse vector embedding from BM25',
                data_type: DataType.SparseFloatVector,
            },
            {
                name: 'relativePath',
                description: 'Relative path to the codebase',
                data_type: DataType.VarChar,
                max_length: 1024,
            },
            {
                name: 'startLine',
                description: 'Start line number of the chunk',
                data_type: DataType.Int64,
            },
            {
                name: 'endLine',
                description: 'End line number of the chunk',
                data_type: DataType.Int64,
            },
            {
                name: 'fileExtension',
                description: 'File extension',
                data_type: DataType.VarChar,
                max_length: 32,
            },
            {
                name: 'metadata',
                description: 'Additional document metadata as JSON string',
                data_type: DataType.VarChar,
                max_length: 65535,
            },
            // Phase 0: rich metadata for filtering / per-domain multi-query / symbol enrichment.
            {
                name: 'content_type',
                description: 'code | doc | docstring | code_example',
                data_type: DataType.VarChar,
                max_length: 32,
                nullable: true,
            },
            {
                name: 'symbol_kind',
                description: 'function | class | method | interface | enum | typedef | abstract',
                data_type: DataType.VarChar,
                max_length: 64,
                nullable: true,
            },
            {
                name: 'symbol_name',
                description: 'Symbol name from AST',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'parent_symbol',
                description: 'Parent symbol name for nested code symbols',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'heading_path',
                description: 'Markdown heading path as JSON-encoded string array',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            // rag-graph-layer Phase 1.3: structural fields for graph expansion.
            {
                name: 'imports',
                description: 'JSON-encoded string[] of imported module names (code chunks)',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            {
                name: 'extends',
                description: 'Parent class/abstract name for class-shaped code chunks',
                data_type: DataType.VarChar,
                max_length: 512,
                nullable: true,
            },
            {
                name: 'implements',
                description: 'JSON-encoded string[] of implemented interface names (class chunks)',
                data_type: DataType.VarChar,
                max_length: 2048,
                nullable: true,
            },
            {
                name: 'mentioned_symbols',
                description: 'JSON-encoded string[] of qualified-names mentioned in doc / code_example chunks',
                data_type: DataType.VarChar,
                max_length: 4096,
                nullable: true,
            },
        ];

        if (enableLearnedSparse) {
            // Phase 4: third retrieval channel — BGE-M3 learned sparse
            // (lexical_weights). Independent of the BM25 sparse_vector
            // produced by the analyzer; no Milvus function attached, the
            // values come from the embedding provider.
            schema.push({
                name: 'sparse_learned',
                description: 'BGE-M3 learned sparse (lexical_weights)',
                data_type: DataType.SparseFloatVector,
            });
        }

        const indexText = Boolean(options?.indexText);
        if (indexText) {
            // pilot-chunk-context-headers: header + content for BM25. Sized at
            // the VarChar ceiling; the indexer truncates the tail to fit.
            schema.push({
                name: 'index_text',
                description: 'Chunk context header + content, the BM25 input',
                data_type: DataType.VarChar,
                max_length: 65535,
                enable_analyzer: true,
            });
        }

        // Add BM25 function
        const functions = [
            {
                name: "content_bm25_emb",
                description: "content bm25 function",
                type: FunctionType.BM25,
                input_field_names: [indexText ? "index_text" : "content"],
                output_field_names: ["sparse_vector"],
                params: {},
            },
        ];

        const createCollectionParams = {
            collection_name: collectionName,
            description: description || `Hybrid code context collection: ${collectionName}`,
            fields: schema,
            functions: functions,
        };

        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        await this.client.createCollection(createCollectionParams);

        // Create indexes for both vector fields
        // Index for dense vector
        const denseIndexParams = {
            collection_name: collectionName,
            field_name: 'vector',
            index_name: 'vector_index',
            index_type: 'AUTOINDEX',
            metric_type: MetricType.COSINE,
        };
        console.log(`[MilvusDB] 🔧 Creating dense vector index for field 'vector' in collection '${collectionName}'...`);
        await this.createIndexAndWait(collectionName, denseIndexParams);

        // Index for sparse vector
        const sparseIndexParams = {
            collection_name: collectionName,
            field_name: 'sparse_vector',
            index_name: 'sparse_vector_index',
            index_type: 'SPARSE_INVERTED_INDEX',
            metric_type: MetricType.BM25,
        };
        console.log(`[MilvusDB] 🔧 Creating sparse vector index for field 'sparse_vector' in collection '${collectionName}'...`);

        await this.createIndexAndWait(collectionName, sparseIndexParams);

        if (enableLearnedSparse) {
            // BGE-M3 lexical_weights are non-negative; IP (max-inner-product)
            // is the natural metric — same as Milvus's own guidance for
            // learned-sparse fields without an attached function.
            const learnedSparseIndexParams = {
                collection_name: collectionName,
                field_name: 'sparse_learned',
                index_name: 'sparse_learned_index',
                index_type: 'SPARSE_INVERTED_INDEX',
                metric_type: MetricType.IP,
            };
            console.log(`[MilvusDB] 🔧 Creating learned-sparse index for field 'sparse_learned' in collection '${collectionName}'...`);
            await this.createIndexAndWait(collectionName, learnedSparseIndexParams);
        }

        // Load collection to memory with retry logic
        await this.loadCollectionWithRetry(collectionName);

        // Verify collection is created correctly
        await this.client.describeCollection({
            collection_name: collectionName,
        });
    }

    async insertHybrid(collectionName: string, documents: VectorDocument[]): Promise<InsertResult> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        const data = documents.map(doc => {
            const row: Record<string, any> = {
                id: doc.id,
                content: doc.content,
                vector: doc.vector,
                relativePath: doc.relativePath,
                startLine: doc.startLine,
                endLine: doc.endLine,
                fileExtension: doc.fileExtension,
                metadata: JSON.stringify(doc.metadata),
                content_type: doc.content_type ?? null,
                symbol_kind: doc.symbol_kind ?? null,
                symbol_name: doc.symbol_name ?? null,
                parent_symbol: doc.parent_symbol ?? null,
                heading_path: doc.heading_path ?? null,
                // rag-graph-layer Phase 1.3: structural fields used by graph-expansion.
                imports: doc.imports ?? null,
                extends: doc.extends ?? null,
                implements: doc.implements ?? null,
                mentioned_symbols: doc.mentioned_symbols ?? null,
            };
            // Phase 4 / code-collection-split: when the embedding provider
            // exposes learned-sparse, the collection schema declares the
            // non-nullable `sparse_learned` SPARSE_FLOAT_VECTOR field, so we
            // MUST include it on every row — even when BGE-M3 emits zero
            // indices for the chunk's text (typical for short identifier-
            // only code chunks). Sending an empty dict `{}` satisfies
            // Milvus's "got nil" check; pre-split builds happened to use a
            // v3 schema that omitted the field entirely, so the previous
            // "skip when empty" guard never surfaced as an insert failure.
            if (doc.sparse_learned) {
                row.sparse_learned = sparseToDict(doc.sparse_learned);
            }
            // pilot-chunk-context-headers: only rows of a header build carry it,
            // so an `off` row keeps exactly today's fields.
            if (doc.index_text !== undefined) {
                row.index_text = doc.index_text;
            }
            return clampRow(row);
        });

        // code-collection-split: the SDK returns a status object on
        // schema/field validation errors instead of throwing, so a bad batch
        // used to be dropped on the floor with no log at all. #19: that check
        // now lives in insertRowsWithRecovery, which additionally retries the
        // batch without the rows Milvus refuses (an oversized `content` from a
        // minified bundle) and reports each dropped row with its path, instead
        // of throwing the whole batch — including every unrelated file in it —
        // away.
        return insertRowsWithRecovery({
            collectionName,
            operation: 'insertHybrid',
            rows: data,
            fieldLimits: UNCLAMPED_VARCHAR_LIMITS,
            insert: (rows) => this.client!.insert({ collection_name: collectionName, data: rows }),
        });
    }

    async hybridSearch(collectionName: string, searchRequests: HybridSearchRequest[], options?: HybridSearchOptions): Promise<HybridSearchResult[]> {
        await this.ensureInitialized();
        await this.ensureLoaded(collectionName);

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        try {
            console.log(`[MilvusDB] 🔍 Preparing hybrid search for collection: ${collectionName}, channels=${searchRequests.length}`);

            const filterExpr = options?.filterExpr && options.filterExpr.trim().length > 0
                ? options.filterExpr
                : undefined;

            // Build N AnnSearchRequest payloads. Phase 0/1/2 pass 2 requests
            // (dense + BM25 sparse_vector); Phase 4 adds a third for the
            // BGE-M3 learned sparse_learned channel. Wrapping mirrors the
            // pre-Phase-4 behavior verified against milvus2-sdk-node:
            // arrays pass through, scalars (strings, sparse dicts) get
            // wrapped in a single-element array.
            const subRequests: any[] = searchRequests.map((req) => {
                const sub: any = {
                    data: Array.isArray(req.data) ? req.data : [req.data],
                    anns_field: req.anns_field,
                    limit: req.limit,
                };
                // dense-channel-search-width: the SDK reads `params`; a `param` key is
                // dropped without an error. An empty object is sent as no parameter.
                if (req.param && Object.keys(req.param).length > 0) {
                    sub.params = req.param;
                }
                // Phase 0+: push filter into each AnnSearchRequest so each
                // channel restricts candidates separately. Top-level expr is
                // honored by some Milvus versions and ignored by others —
                // per-request expr is the documented contract.
                if (filterExpr) {
                    sub.expr = filterExpr;
                }
                return sub;
            });

            // Set rerank strategy to RRF (100) by default
            const rerank_strategy = options?.rerank ?? {
                strategy: 'rrf',
                params: { k: 100 },
            };

            for (const sub of subRequests) {
                console.log(`[MilvusDB] 🔍 Channel '${sub.anns_field}' params:`, JSON.stringify({
                    params: sub.params,
                    limit: sub.limit,
                    data_summary: typeof sub.data === 'string'
                        ? sub.data.substring(0, 50) + '...'
                        : Array.isArray(sub.data)
                            ? `array(len=${Array.isArray(sub.data[0]) ? sub.data[0].length : 'n/a'})`
                            : typeof sub.data,
                }, null, 2));
            }
            console.log(`[MilvusDB] 🔍 Rerank strategy:`, JSON.stringify(rerank_strategy, null, 2));

            // Execute hybrid search using the correct client.search format
            const searchParams: any = {
                collection_name: collectionName,
                data: subRequests,
                limit: options?.limit || searchRequests[0]?.limit || 10,
                rerank: rerank_strategy,
                output_fields: ['id', 'content', 'relativePath', 'startLine', 'endLine', 'fileExtension', 'metadata', 'content_type', 'symbol_kind', 'symbol_name', 'parent_symbol', 'heading_path', 'imports', 'extends', 'implements', 'mentioned_symbols'],
            };

            console.log(`[MilvusDB] 🔍 Complete search request:`, JSON.stringify({
                collection_name: searchParams.collection_name,
                data_count: searchParams.data.length,
                limit: searchParams.limit,
                rerank: searchParams.rerank,
                output_fields: searchParams.output_fields,
                per_request_expr: filterExpr
            }, null, 2));

            const searchResult = await this.client.search(searchParams);

            console.log(`[MilvusDB] 🔍 Search executed, processing results...`);

            if (!searchResult.results || searchResult.results.length === 0) {
                console.log(`[MilvusDB] ⚠️  No results returned from Milvus search`);
                return [];
            }

            console.log(`[MilvusDB] ✅ Found ${searchResult.results.length} results from hybrid search`);

            // Transform results to HybridSearchResult format
            return searchResult.results.map((result: any) => {
                let metadata = {};
                try {
                    metadata = JSON.parse(result.metadata || '{}');
                } catch (error) {
                    console.warn(`[MilvusDB] Failed to parse metadata for item ${result.id}:`, error);
                }

                return {
                    document: {
                        id: result.id,
                        content: result.content,
                        vector: [],
                        sparse_vector: [],
                        relativePath: result.relativePath,
                        startLine: result.startLine,
                        endLine: result.endLine,
                        fileExtension: result.fileExtension,
                        metadata,
                        content_type: result.content_type ?? undefined,
                        symbol_kind: result.symbol_kind ?? undefined,
                        symbol_name: result.symbol_name ?? undefined,
                        parent_symbol: result.parent_symbol ?? undefined,
                        heading_path: result.heading_path ?? undefined,
                        imports: result.imports ?? undefined,
                        extends: result.extends ?? undefined,
                        implements: result.implements ?? undefined,
                        mentioned_symbols: result.mentioned_symbols ?? undefined,
                    },
                    score: result.score,
                };
            });

        } catch (error) {
            console.error(`[MilvusDB] ❌ Failed to perform hybrid search on collection '${collectionName}':`, error);
            throw error;
        }
    }

    async getCollectionDescription(collectionName: string): Promise<string> {
        await this.ensureInitialized();

        if (!this.client) {
            throw new Error('MilvusClient is not initialized after ensureInitialized().');
        }

        const result = await this.client.describeCollection({
            collection_name: collectionName,
        });

        return (result as any).schema?.description || '';
    }

    /**
     * Wrapper method to handle collection creation with limit detection for gRPC client
     * Returns true if collection can be created, false if limit exceeded
     */
    async checkCollectionLimit(): Promise<boolean> {
        if (!this.client) {
            throw new Error('MilvusClient is not initialized. Call ensureInitialized() first.');
        }

        const parsedTimeoutMs = Number(process.env.MILVUS_COLLECTION_LIMIT_CHECK_TIMEOUT_MS);
        const timeoutMs = Number.isFinite(parsedTimeoutMs) && parsedTimeoutMs > 0 ? parsedTimeoutMs : 15000;
        const collectionName = `dummy_collection_${Date.now()}`;
        const createCollectionParams = {
            collection_name: collectionName,
            description: 'Test collection for limit check',
            fields: [
                {
                    name: 'id',
                    data_type: DataType.VarChar,
                    max_length: 512,
                    is_primary_key: true,
                },
                {
                    name: 'vector',
                    data_type: DataType.FloatVector,
                    dim: 128,
                }
            ]
        };

        let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
        let timedOut = false;
        try {
            const createPromise = this.client.createCollection(createCollectionParams);
            // Best-effort late cleanup ONLY if the timeout fires first. Gated by `timedOut`
            // so we do not race the normal-path drop below on fast successes.
            void createPromise
                .then(async () => {
                    if (!timedOut) return;
                    try {
                        if (!this.client) return;
                        if (await this.client.hasCollection({ collection_name: collectionName })) {
                            await this.client.dropCollection({
                                collection_name: collectionName,
                            });
                        }
                    } catch {
                        // Best effort only: orphan cleanup is not user-visible.
                    }
                })
                .catch(() => {
                    // createCollection failed; nothing to clean up.
                });

            await Promise.race([
                createPromise,
                new Promise<never>((_, reject) => {
                    timeoutHandle = setTimeout(() => {
                        timedOut = true;
                        reject(new Error(`checkCollectionLimit timeout after ${timeoutMs}ms`));
                    }, timeoutMs);
                }),
            ]);
            // Immediately drop the collection after successful creation
            if (await this.client.hasCollection({ collection_name: collectionName })) {
                await this.client.dropCollection({
                    collection_name: collectionName,
                });
            }
            return true;
        } catch (error: any) {
            // Check if the error message contains the collection limit exceeded pattern
            const errorMessage = error.message || error.toString() || '';
            if (/exceeded the limit number of collections/i.test(errorMessage)) {
                // Return false for collection limit exceeded
                return false;
            }
            if (/deadline_exceeded|deadline exceeded|timeout/i.test(errorMessage)) {
                console.warn(
                    `[MilvusDB] checkCollectionLimit timed out after ${timeoutMs}ms; proceeding without limit pre-check. ` +
                    'Set MILVUS_COLLECTION_LIMIT_CHECK_TIMEOUT_MS to increase timeout.'
                );
                return true;
            }
            // Re-throw other errors as-is
            throw error;
        } finally {
            if (timeoutHandle) {
                clearTimeout(timeoutHandle);
            }
        }
    }

    /**
     * Get the number of entities (rows) in a collection.
     * Returns -1 on any failure (collection missing, RPC error, malformed response).
     * -1 means "unknown" — callers must NOT treat it as "empty".
     *
     * Uses count(*) via query() rather than getCollectionStatistics(): stats are
     * computed from sealed segments and lag recent inserts (returning 0 for a
     * freshly-indexed but unflushed collection), while count(*) reads the real
     * current state. A stale 0 would fool recovery into thinking the collection
     * is truly empty and cause Issue #295-style false-negative "not indexed"
     * errors even when data exists.
     */
    async getCollectionRowCount(collectionName: string): Promise<number> {
        await this.ensureInitialized();
        if (!this.client) return -1;
        try {
            const hasCol = await this.client.hasCollection({ collection_name: collectionName });
            if (!hasCol.value) return -1;

            // count(*) requires the collection to be loaded.
            await this.ensureLoaded(collectionName);

            const result = await this.client.query({
                collection_name: collectionName,
                output_fields: ['count(*)'],
                expr: '',
            });
            if (result.status.error_code !== 'Success') {
                console.warn(`[MilvusDB] count(*) query failed for '${collectionName}': ${result.status.reason}`);
                return -1;
            }

            // Shape observed: { data: [{ "count(*)": "<number-as-string>" }] }
            const row = result.data?.[0] as Record<string, any> | undefined;
            if (!row) return -1;
            const raw = row['count(*)'] ?? row['count'];
            if (raw === undefined || raw === null) return -1;
            const n = typeof raw === 'number' ? raw : parseInt(String(raw), 10);
            return Number.isFinite(n) && n >= 0 ? n : -1;
        } catch (error) {
            console.error(`[MilvusDB] Error in count(*) query for '${collectionName}':`, error);
            return -1;
        }
    }
}
