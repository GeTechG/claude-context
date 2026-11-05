import { OpenAIEmbedding, VoyageAIEmbedding, GeminiEmbedding, OllamaEmbedding, InfinityEmbedding } from "@zilliz/claude-context-core";
import { ContextMcpConfig } from "./config.js";

// Helper function to create embedding instance based on provider
export function createEmbeddingInstance(config: ContextMcpConfig): OpenAIEmbedding | VoyageAIEmbedding | GeminiEmbedding | OllamaEmbedding | InfinityEmbedding  {
    console.log(`[EMBEDDING] Creating ${config.embeddingProvider} embedding instance...`);

    switch (config.embeddingProvider) {
        case 'OpenAI': {
            if (!config.openaiApiKey) {
                console.error(`[EMBEDDING] ❌ OpenAI API key is required but not provided`);
                throw new Error('OPENAI_API_KEY is required for OpenAI embedding provider');
            }
            console.log(`[EMBEDDING] 🔧 Configuring OpenAI with model: ${config.embeddingModel}`);
            const openaiEmbedding = new OpenAIEmbedding({
                apiKey: config.openaiApiKey,
                model: config.embeddingModel,
                ...(config.openaiBaseUrl && { baseURL: config.openaiBaseUrl })
            });
            console.log(`[EMBEDDING] ✅ OpenAI embedding instance created successfully`);
            return openaiEmbedding;
        }

        case 'VoyageAI': {
            if (!config.voyageaiApiKey) {
                console.error(`[EMBEDDING] ❌ VoyageAI API key is required but not provided`);
                throw new Error('VOYAGEAI_API_KEY is required for VoyageAI embedding provider');
            }
            console.log(`[EMBEDDING] 🔧 Configuring VoyageAI with model: ${config.embeddingModel}`);
            const voyageEmbedding = new VoyageAIEmbedding({
                apiKey: config.voyageaiApiKey,
                model: config.embeddingModel
            });
            console.log(`[EMBEDDING] ✅ VoyageAI embedding instance created successfully`);
            return voyageEmbedding;
        }

        case 'Gemini': {
            if (!config.geminiApiKey) {
                console.error(`[EMBEDDING] ❌ Gemini API key is required but not provided`);
                throw new Error('GEMINI_API_KEY is required for Gemini embedding provider');
            }
            console.log(`[EMBEDDING] 🔧 Configuring Gemini with model: ${config.embeddingModel}`);
            const geminiEmbedding = new GeminiEmbedding({
                apiKey: config.geminiApiKey,
                model: config.embeddingModel,
                ...(config.geminiBaseUrl && { baseURL: config.geminiBaseUrl })
            });
            console.log(`[EMBEDDING] ✅ Gemini embedding instance created successfully`);
            return geminiEmbedding;
        }

        case 'OpenRouter': {
            if (!config.openrouterApiKey) {
                console.error(`[EMBEDDING] ❌ OpenRouter API key is required but not provided`);
                throw new Error('OPENROUTER_API_KEY is required for OpenRouter embedding provider');
            }
            console.log(`[EMBEDDING] 🔧 Configuring OpenRouter with model: ${config.embeddingModel}`);
            // Reuse OpenAIEmbedding with OpenRouter's OpenAI-compatible endpoint
            const openrouterEmbedding = new OpenAIEmbedding({
                apiKey: config.openrouterApiKey,
                model: config.embeddingModel,
                baseURL: 'https://openrouter.ai/api/v1',
            });
            console.log(`[EMBEDDING] ✅ OpenRouter embedding instance created successfully`);
            return openrouterEmbedding;
        }

        case 'Ollama': {
            const ollamaHost = config.ollamaHost || 'http://127.0.0.1:11434';
            console.log(`[EMBEDDING] 🔧 Configuring Ollama with model: ${config.embeddingModel}, host: ${ollamaHost}${config.ollamaDimension ? `, dimension: ${config.ollamaDimension}` : ''}`);
            const ollamaEmbedding = new OllamaEmbedding({
                model: config.embeddingModel,
                host: ollamaHost,
                ...(config.ollamaDimension && { dimension: config.ollamaDimension })
            });
            console.log(`[EMBEDDING] ✅ Ollama embedding instance created successfully`);
            return ollamaEmbedding;
        }

        case 'Infinity': {
            // remove-code-from-the-index (D3): the index is prose only and its one embedder is
            // the prose dense model. Without PROSE_DENSE_MODEL the server would embed queries
            // with whatever model the code collection used, so it refuses to start instead.
            const model = (config.proseDenseModel || '').trim();
            if (!model) {
                console.error(`[EMBEDDING] ❌ PROSE_DENSE_MODEL is required for the Infinity provider`);
                throw new Error('PROSE_DENSE_MODEL is required: the index is prose only and the prose dense model is its one embedder');
            }
            const denseUrl = config.proseInfinityUrl || config.infinityUrl || 'http://localhost:7997';
            const sparseUrl = config.infinitySparseUrl;
            console.log(`[EMBEDDING] 🔧 Configuring Infinity with prose model: ${model}, url: ${denseUrl}, dim: ${config.proseEmbeddingDim || 'auto'}, variant: ${config.proseEmbeddingModelVariant || '(none)'}, sparse: ${sparseUrl || 'disabled'}`);
            const infinityEmbedding = new InfinityEmbedding({
                model,
                baseURL: denseUrl,
                ...(config.proseEmbeddingDim && { dimension: config.proseEmbeddingDim }),
                ...(sparseUrl && { sparseURL: sparseUrl }),
                ...(config.infinitySparseModel && { sparseModel: config.infinitySparseModel }),
            });
            console.log(`[EMBEDDING] ✅ Infinity embedding instance created successfully`);
            return infinityEmbedding;
        }

        default:
            console.error(`[EMBEDDING] ❌ Unsupported embedding provider: ${config.embeddingProvider}`);
            throw new Error(`Unsupported embedding provider: ${config.embeddingProvider}`);
    }
}

export function logEmbeddingProviderInfo(config: ContextMcpConfig, embedding: OpenAIEmbedding | VoyageAIEmbedding | GeminiEmbedding | OllamaEmbedding | InfinityEmbedding): void {
    console.log(`[EMBEDDING] ✅ Successfully initialized ${config.embeddingProvider} embedding provider`);
    console.log(`[EMBEDDING] Provider details - Model: ${config.embeddingModel}, Dimension: ${embedding.getDimension()}`);

    // Log provider-specific configuration details
    switch (config.embeddingProvider) {
        case 'OpenAI':
            console.log(`[EMBEDDING] OpenAI configuration - API Key: ${config.openaiApiKey ? '✅ Provided' : '❌ Missing'}, Base URL: ${config.openaiBaseUrl || 'Default'}`);
            break;
        case 'VoyageAI':
            console.log(`[EMBEDDING] VoyageAI configuration - API Key: ${config.voyageaiApiKey ? '✅ Provided' : '❌ Missing'}`);
            break;
        case 'Gemini':
            console.log(`[EMBEDDING] Gemini configuration - API Key: ${config.geminiApiKey ? '✅ Provided' : '❌ Missing'}, Base URL: ${config.geminiBaseUrl || 'Default'}`);
            break;
        case 'OpenRouter':
            console.log(`[EMBEDDING] OpenRouter configuration - API Key: ${config.openrouterApiKey ? '✅ Provided' : '❌ Missing'}`);
            break;
        case 'Ollama':
            console.log(`[EMBEDDING] Ollama configuration - Host: ${config.ollamaHost || 'http://127.0.0.1:11434'}, Model: ${config.embeddingModel}${config.ollamaDimension ? `, Dimension: ${config.ollamaDimension}` : ''}`);
            break;
        case 'Infinity':
            console.log(`[EMBEDDING] Infinity configuration - URL: ${config.proseInfinityUrl || config.infinityUrl || 'http://localhost:7997'}, Model: ${config.embeddingModel}`);
            break;
    }
}
