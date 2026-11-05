// code-navigation-by-symbol-table: two read-only tools over the served version's declaration table
// (`<knowledge root>/.versions/<COLLECTION_VERSION>/symbol-table.jsonl`, built by the index apply). The table
// logic is the shared, tested module in infra/lib/symbol-table.js; this file holds the switch, the tool
// declarations and the call, so all three are unit-testable without a Milvus connection.

import { createRequire } from "node:module";
import * as fs from "node:fs";
import * as path from "node:path";
import { isUsageLogEnabled, logRetrieval, newRequestId, resolveKnowledgeRoot } from "./usage-logger.js";

const localRequire = createRequire(import.meta.url);
const symbolTable: any = localRequire("../../../../../infra/lib/symbol-table.js");

/** Off by default: the agent-visible tool surface does not change until the owner flips it. */
export function symbolTableToolsEnabled(env: Record<string, string | undefined> = process.env): boolean {
    const raw = (env.SYMBOL_TABLE_TOOLS || '').trim().toLowerCase();
    return raw === 'true' || raw === '1' || raw === 'on';
}

export const FIND_SYMBOL_TOOL_SPEC = {
    name: "find_symbol",
    description: `Find where a named declaration (class, function, method, field, enum, typedef, ...) is defined in the corpus's code. Returns \`path:start-end\`, kind and the enclosing declaration, one line per declaration. The names come from parsing the source files with tree-sitter: there is no type resolution, so overloads and same-named symbols in different libraries are all listed — narrow with \`kind\` or \`path_prefix\`. Read the lines it returns with your own file tools; to find where a symbol is USED, search the files (grep) for its name.`,
    inputSchema: {
        type: "object",
        properties: {
            name: { type: "string", description: 'The symbol name without qualifiers (e.g. "parseInt", not "Std.parseInt"; a qualifier is dropped).' },
            match: { type: "string", enum: ["exact", "prefix", "substring"], description: "Name match, case-insensitive. Default exact." },
            kind: { type: "string", description: "Optional kind filter, e.g. class, function, method." },
            path_prefix: { type: "string", description: 'Optional knowledge-relative path prefix, e.g. "haxe/std/" or "godot/scene/".' },
            limit: { type: "number", description: `Results to return, default ${symbolTable.DEFAULT_LIMIT}, at most ${symbolTable.MAX_LIMIT}.` },
        },
        required: ["name"],
    },
};

export const FILE_OUTLINE_TOOL_SPEC = {
    name: "file_outline",
    description: "List the declarations of one code file with their line ranges, nested by enclosing declaration. The path is knowledge-relative, as find_symbol returns it.",
    inputSchema: {
        type: "object",
        properties: { path: { type: "string", description: 'Knowledge-relative path, e.g. "heaps/h2d/Tile.hx".' } },
        required: ["path"],
    },
};

/** The tool-list fragment: present only behind the switch. */
export function symbolTableTools(env?: Record<string, string | undefined>): unknown[] {
    return symbolTableToolsEnabled(env) ? [FIND_SYMBOL_TOOL_SPEC, FILE_OUTLINE_TOOL_SPEC] : [];
}

/** The served version's table file, or null when no knowledge root or version is known. */
export function servedTablePath(env: Record<string, string | undefined> = process.env, knowledgeRoot: string | null = resolveKnowledgeRoot()): string | null {
    const version = (env.COLLECTION_VERSION || '').trim();
    if (!knowledgeRoot || !/^[A-Za-z0-9]+$/.test(version)) return null;
    return path.join(knowledgeRoot, '.versions', version, symbolTable.TABLE_FILE);
}

// One table in memory: the served version's. A pointer flip names another file, which is loaded on its first use.
let loaded: { file: string; mtimeMs: number; table: any } | null = null;
function tableAt(file: string): any {
    const mtimeMs = fs.statSync(file).mtimeMs;
    if (!loaded || loaded.file !== file || loaded.mtimeMs !== mtimeMs) loaded = { file, mtimeMs, table: symbolTable.loadTable(file) };
    return loaded.table;
}

export async function handleSymbolTableTool(name: string, args: any, opts: { tablePath?: string | null; knowledgeRoot?: string | null } = {}) {
    const startedAt = Date.now();
    const root = opts.knowledgeRoot !== undefined ? opts.knowledgeRoot : resolveKnowledgeRoot();
    const file = opts.tablePath !== undefined ? opts.tablePath : servedTablePath(process.env, root);
    if (!file || !fs.existsSync(file)) {
        return { content: [{ type: "text", text: `The served index version has no symbol table${file ? ` (${file})` : ''}; it is built by the index apply. Search the files instead.` }], isError: true };
    }
    const table = tableAt(file);
    const result = name === "find_symbol" ? symbolTable.findSymbol(table, args || {}) : symbolTable.fileOutline(table, args || {});
    // The paths are knowledge-relative; the root is named so a caller can read and grep the files themselves.
    let text = root ? `Knowledge root: ${root}\n${result.text}` : result.text;
    if (isUsageLogEnabled()) {
        try {
            const requestId = newRequestId();
            text = `Request-ID: ${requestId}\n${text}`;
            logRetrieval({ request_id: requestId, tool: name, duration_ms: Date.now() - startedAt, arguments: args || {}, result_count: result.total ?? 0 });
        } catch (logErr: any) {
            console.error(`[USAGE-LOG] ${name} capture failed: ${logErr?.message ?? logErr}`);
        }
    }
    return { content: [{ type: "text", text }] };
}
