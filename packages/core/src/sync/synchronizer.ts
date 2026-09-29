import * as fs from 'fs/promises';
import * as path from 'path';
import * as crypto from 'crypto';
import { MerkleDAG } from './merkle';
import * as os from 'os';

export class FileSynchronizer {
    private fileHashes: Map<string, string>;
    private merkleDAG: MerkleDAG;
    private rootDir: string;
    private snapshotPath: string;
    private ignorePatterns: string[];
    private supportedExtensions: string[];
    private ignoreMatchers?: Array<(cleanPath: string) => boolean>;

    constructor(rootDir: string, ignorePatterns: string[] = [], supportedExtensions: string[] = []) {
        this.rootDir = rootDir;
        this.snapshotPath = FileSynchronizer.snapshotPath(rootDir);
        this.fileHashes = new Map();
        this.merkleDAG = new MerkleDAG();
        this.ignorePatterns = ignorePatterns;
        this.supportedExtensions = supportedExtensions;
    }

    /**
     * index-versions: `MERKLE_SNAPSHOT_FILE` names the snapshot of the knowledge root
     * (`LOCAL_RAG_KNOWLEDGE_ROOT`) explicitly, so each index version keeps its own instead
     * of every version sharing the per-path file. Any other codebase — and every path while
     * either is unset — keeps the per-path file under ~/.context/merkle, as before.
     */
    static snapshotPath(codebasePath: string): string {
        const explicit = process.env.MERKLE_SNAPSHOT_FILE;
        const root = process.env.LOCAL_RAG_KNOWLEDGE_ROOT;
        if (explicit && root && path.resolve(codebasePath) === path.resolve(root)) return path.resolve(explicit);
        const hash = crypto.createHash('md5').update(path.resolve(codebasePath)).digest('hex');
        return path.join(os.homedir(), '.context', 'merkle', `${hash}.json`);
    }

    private async hashFile(filePath: string): Promise<string> {
        // Double-check that this is actually a file, not a directory
        const stat = await fs.stat(filePath);
        if (stat.isDirectory()) {
            throw new Error(`Attempted to hash a directory: ${filePath}`);
        }
        const content = await fs.readFile(filePath, 'utf-8');
        return crypto.createHash('sha256').update(content).digest('hex');
    }

    private async generateFileHashes(dir: string): Promise<Map<string, string>> {
        const fileHashes = new Map<string, string>();

        let entries;
        try {
            entries = await fs.readdir(dir, { withFileTypes: true });
        } catch (error: any) {
            console.warn(`[Synchronizer] Cannot read directory ${dir}: ${error.message}`);
            return fileHashes;
        }

        for (const entry of entries) {
            const fullPath = path.join(dir, entry.name);
            const relativePath = path.relative(this.rootDir, fullPath);

            // Check if this path should be ignored BEFORE any file system operations
            if (this.shouldIgnore(relativePath)) {
                continue; // Skip completely - no access at all
            }

            // Double-check with fs.stat to be absolutely sure about file type
            let stat;
            try {
                stat = await fs.stat(fullPath);
            } catch (error: any) {
                console.warn(`[Synchronizer] Cannot stat ${fullPath}: ${error.message}`);
                continue;
            }

            if (stat.isDirectory()) {
                // Verify it's really a directory and not ignored
                if (!this.shouldIgnore(relativePath)) {
                    const subHashes = await this.generateFileHashes(fullPath);
                    const entries = Array.from(subHashes.entries());
                    for (let i = 0; i < entries.length; i++) {
                        const [p, h] = entries[i];
                        fileHashes.set(p, h);
                    }
                }
            } else if (stat.isFile()) {
                // Verify it's really a file and not ignored
                if (!this.shouldIgnore(relativePath)) {
                    const ext = path.extname(entry.name);
                    if (this.supportedExtensions.length > 0 && !this.supportedExtensions.includes(ext)) {
                        continue;
                    }
                    try {
                        const hash = await this.hashFile(fullPath);
                        fileHashes.set(relativePath, hash);
                    } catch (error: any) {
                        console.warn(`[Synchronizer] Cannot hash file ${fullPath}: ${error.message}`);
                        continue;
                    }
                }
            }
            // Skip other types (symlinks, etc.)
        }
        return fileHashes;
    }

    private shouldIgnore(relativePath: string): boolean {
        // Always ignore hidden files and directories (starting with .)
        const pathParts = relativePath.split(path.sep);
        if (pathParts.some(part => part.startsWith('.'))) {
            return true;
        }

        if (this.ignorePatterns.length === 0) {
            return false;
        }

        // Normalize path separators and remove leading/trailing slashes
        const normalizedPath = relativePath.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');

        if (!normalizedPath) {
            return false; // Don't ignore root
        }

        // The patterns, compiled once for this instance; the path is cleaned once per
        // path, not once per pattern.
        const matchers = this.ignoreMatchers ??= this.ignorePatterns.map((p) => FileSynchronizer.compiledPattern(p));
        const matchesAny = (filePath: string) => {
            const cleanPath = filePath.replace(/^\/+|\/+$/g, '');
            return !!cleanPath && matchers.some((m) => m(cleanPath));
        };

        // Check direct pattern matches first
        if (matchesAny(normalizedPath)) {
            return true;
        }

        // Check if any parent directory is ignored
        const normalizedPathParts = normalizedPath.split('/');
        for (let i = 0; i < normalizedPathParts.length; i++) {
            if (matchesAny(normalizedPathParts.slice(0, i + 1).join('/'))) {
                return true;
            }
        }

        return false;
    }

    // A walk asks every pattern about every path and each of its parents: compiling
    // the glob per call cost ~80% of a dry diff over the knowledge root (2026-09-29,
    // 110 patterns, 18k files). Same branches as before, compiled once per pattern.
    private static readonly patternCache = new Map<string, (cleanPath: string) => boolean>();

    private static compiledPattern(pattern: string): (cleanPath: string) => boolean {
        const cached = FileSynchronizer.patternCache.get(pattern);
        if (cached) return cached;
        const normalizedPattern = pattern.replace(/\\/g, '/');
        const cleanPattern = normalizedPattern.replace(/^\/+|\/+$/g, '');
        const isRootAnchored = normalizedPattern.startsWith('/');
        const isDirectoryPattern = normalizedPattern.endsWith('/');
        let matcher: (cleanPath: string) => boolean;
        if (!cleanPattern) {
            matcher = () => false;
        } else {
            const glob = FileSynchronizer.globMatcher(cleanPattern);
            if (isDirectoryPattern) {
                if (isRootAnchored) {
                    matcher = (p) => glob(p) || p.startsWith(`${cleanPattern}/`);
                } else {
                    const dirPartCount = cleanPattern.split('/').length;
                    matcher = (p) => {
                        const pathParts = p.split('/');
                        for (let i = 0; i <= pathParts.length - dirPartCount; i++) {
                            if (glob(pathParts.slice(i, i + dirPartCount).join('/'))) return true;
                        }
                        return false;
                    };
                }
            } else if (isRootAnchored || cleanPattern.includes('/')) {
                // Root-anchored and path patterns (containing /) match the whole path
                matcher = glob;
            } else {
                // Filename patterns (no /) match against the basename
                matcher = (p) => glob(path.basename(p));
            }
        }
        FileSynchronizer.patternCache.set(pattern, matcher);
        return matcher;
    }

    private static globMatcher(pattern: string): (text: string) => boolean {
        // Convert glob pattern to regex
        const regexPattern = pattern
            .replace(/[.+^${}()|[\]\\]/g, '\\$&') // Escape regex special chars except *
            .replace(/\*/g, '.*'); // Convert * to .*
        let regex: RegExp;
        try {
            regex = new RegExp(`^${regexPattern}$`);
        } catch (error) {
            // An inexpressible pattern (`?x`) throws where the per-call matcher threw:
            // when a non-empty text reaches it, not when it is compiled.
            return (text) => { if (!text) return false; throw error; };
        }
        return (text) => !!text && regex.test(text);
    }

    private buildMerkleDAG(fileHashes: Map<string, string>): MerkleDAG {
        const dag = new MerkleDAG();
        const keys = Array.from(fileHashes.keys());
        const sortedPaths = keys.slice().sort(); // Create a sorted copy

        // Create a root node for the entire directory
        let valuesString = "";
        keys.forEach(key => {
            valuesString += fileHashes.get(key);
        });
        const rootNodeData = "root:" + valuesString;
        const rootNodeId = dag.addNode(rootNodeData);

        // Add each file as a child of the root
        for (const path of sortedPaths) {
            const fileData = path + ":" + fileHashes.get(path);
            dag.addNode(fileData, rootNodeId);
        }

        return dag;
    }

    public async initialize() {
        console.log(`Initializing file synchronizer for ${this.rootDir}`);
        await this.loadSnapshot();
        this.merkleDAG = this.buildMerkleDAG(this.fileHashes);
        console.log(`[Synchronizer] File synchronizer initialized. Loaded ${this.fileHashes.size} file hashes.`);
    }

    public async checkForChanges(): Promise<{ added: string[], removed: string[], modified: string[] }> {
        const preview = await this.previewChanges();
        await preview.commit();
        return { added: preview.added, removed: preview.removed, modified: preview.modified };
    }

    /**
     * serve-generated-chunk-contexts: the change set without saving the snapshot, so a
     * caller can refuse (e.g. missing chunk contexts) and the next run still sees the
     * changes. `commit` saves what `checkForChanges` would have saved.
     */
    public async previewChanges(): Promise<{ added: string[], removed: string[], modified: string[], commit: () => Promise<void> }> {
        console.log('[Synchronizer] Checking for file changes...');

        const newFileHashes = await this.generateFileHashes(this.rootDir);
        const newMerkleDAG = this.buildMerkleDAG(newFileHashes);

        // Compare the DAGs
        const changes = MerkleDAG.compare(this.merkleDAG, newMerkleDAG);

        // If there are any changes in the DAG, do a file-level comparison
        if (changes.added.length > 0 || changes.removed.length > 0) {
            console.log('[Synchronizer] Merkle DAG has changed. Comparing file states...');
            const fileChanges = this.compareStates(this.fileHashes, newFileHashes);
            console.log(`[Synchronizer] Found changes: ${fileChanges.added.length} added, ${fileChanges.removed.length} removed, ${fileChanges.modified.length} modified.`);
            return {
                ...fileChanges,
                commit: async () => {
                    this.fileHashes = newFileHashes;
                    this.merkleDAG = newMerkleDAG;
                    await this.saveSnapshot();
                },
            };
        }

        console.log('[Synchronizer] No changes detected based on Merkle DAG comparison.');
        return { added: [], removed: [], modified: [], commit: async () => {} };
    }

    private compareStates(oldHashes: Map<string, string>, newHashes: Map<string, string>): { added: string[], removed: string[], modified: string[] } {
        const added: string[] = [];
        const removed: string[] = [];
        const modified: string[] = [];

        const newEntries = Array.from(newHashes.entries());
        for (let i = 0; i < newEntries.length; i++) {
            const [file, hash] = newEntries[i];
            if (!oldHashes.has(file)) {
                added.push(file);
            } else if (oldHashes.get(file) !== hash) {
                modified.push(file);
            }
        }

        const oldKeys = Array.from(oldHashes.keys());
        for (let i = 0; i < oldKeys.length; i++) {
            const file = oldKeys[i];
            if (!newHashes.has(file)) {
                removed.push(file);
            }
        }

        return { added, removed, modified };
    }

    public getFileHash(filePath: string): string | undefined {
        return this.fileHashes.get(filePath);
    }

    private async saveSnapshot(): Promise<void> {
        const merkleDir = path.dirname(this.snapshotPath);
        await fs.mkdir(merkleDir, { recursive: true });

        // Convert Map to array without using iterator
        const fileHashesArray: [string, string][] = [];
        const keys = Array.from(this.fileHashes.keys());
        keys.forEach(key => {
            fileHashesArray.push([key, this.fileHashes.get(key)!]);
        });

        const data = JSON.stringify({
            fileHashes: fileHashesArray,
            merkleDAG: this.merkleDAG.serialize()
        });
        await fs.writeFile(this.snapshotPath, data, 'utf-8');
        console.log(`Saved snapshot to ${this.snapshotPath}`);
    }

    private async loadSnapshot(): Promise<void> {
        try {
            const data = await fs.readFile(this.snapshotPath, 'utf-8');
            const obj = JSON.parse(data);

            // Reconstruct Map without using constructor with iterator
            this.fileHashes = new Map();
            for (const [key, value] of obj.fileHashes) {
                this.fileHashes.set(key, value);
            }

            if (obj.merkleDAG) {
                this.merkleDAG = MerkleDAG.deserialize(obj.merkleDAG);
            }
            console.log(`Loaded snapshot from ${this.snapshotPath}`);
        } catch (error: any) {
            if (error.code === 'ENOENT') {
                console.log(`Snapshot file not found at ${this.snapshotPath}. Generating new one.`);
                this.fileHashes = await this.generateFileHashes(this.rootDir);
                this.merkleDAG = this.buildMerkleDAG(this.fileHashes);
                await this.saveSnapshot();
            } else {
                throw error;
            }
        }
    }

    /**
     * stale-snapshot-safe-updates (#143): the collections a snapshot was taken against,
     * in a file beside it (the snapshot JSON is rewritten by more than one writer).
     */
    static baselinePath(codebasePath: string): string {
        return FileSynchronizer.snapshotPath(codebasePath).replace(/(\.json)?$/, '.collections.json');
    }

    /** The recorded collections, or null when the snapshot predates the record. */
    static async readBaseline(codebasePath: string): Promise<string[] | null> {
        try {
            return JSON.parse(await fs.readFile(FileSynchronizer.baselinePath(codebasePath), 'utf-8')).collections;
        } catch (error: any) {
            if (error.code === 'ENOENT') return null;
            throw error;
        }
    }

    static async writeBaseline(codebasePath: string, collections: string[]): Promise<void> {
        const file = FileSynchronizer.baselinePath(codebasePath);
        await fs.mkdir(path.dirname(file), { recursive: true });
        await fs.writeFile(file, JSON.stringify({ collections: [...collections].sort() }), 'utf-8');
    }

    /**
     * Delete snapshot file for a given codebase path
     */
    static async deleteSnapshot(codebasePath: string): Promise<void> {
        await fs.rm(FileSynchronizer.baselinePath(codebasePath), { force: true });
        const snapshotPath = FileSynchronizer.snapshotPath(codebasePath);

        try {
            await fs.unlink(snapshotPath);
            console.log(`Deleted snapshot file: ${snapshotPath}`);
        } catch (error: any) {
            if (error.code === 'ENOENT') {
                console.log(`Snapshot file not found (already deleted): ${snapshotPath}`);
            } else {
                console.error(`[Synchronizer] Failed to delete snapshot file ${snapshotPath}:`, error.message);
                throw error; // Re-throw non-ENOENT errors
            }
        }
    }
}
